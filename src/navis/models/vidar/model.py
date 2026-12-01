"""ViDAR: visual point cloud forecasting (port of the ``ViDAR`` / ``BEVFormer`` detectors).

The model is assembled from independent parts, each replaceable as long as it keeps its interface:

==================  ======================================  =========================================
attribute           default                                 paper
==================  ======================================  =========================================
backbone            :class:`ResNet` (101, DCNv2)            History Encoder: image backbone
neck                :class:`FPN`                            History Encoder: FPN
history_encoder     :class:`HistoryEncoder`                 History Encoder: BEVFormer + Latent Rendering
future_predictor    :class:`FuturePredictor` (optional)     Future Decoder
occupancy_head      :class:`OccupancyHead`                  Projection (Eq. 1)
loss                :class:`ViDARLoss`                      Eq. 7 ray CE + dense Chamfer
==================  ======================================  =========================================

Use :func:`navis.models.vidar.build_vidar` to build it from a :class:`ViDARConfig`.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass

import torch
from torch import Tensor, nn

from navis.data.sequence import SurroundViewSequence
from navis.models.vidar.config import TrainConfig
from navis.models.vidar.future_decoder import FuturePredictor, align_bev_queries
from navis.models.vidar.history_encoder import HistoryEncoder
from navis.models.vidar.loss import ViDARLoss
from navis.models.vidar.occupancy_head import OccupancyHead
from navis.models.vidar.ops.geometry import PointCloudRange
from navis.models.vidar.ops.grid_mask import GridMask
from navis.models.vidar.rendering import decode_point_clouds, gather_frame_points


@dataclass
class ViDARPrediction:
    """Inference output. Point clouds are metric, per sample, per frame (0 = current, f = +f)."""

    pred_points: list[list[Tensor]]
    gt_points: list[list[Tensor]]
    occupancy: Tensor  # [B, V, Z, H, W] own-frame logits of the last decoder layer
    bev_features: Tensor  # [V, B, L, C] BEV map of each frame (last decoder layer)


def _rand() -> float:
    return float(torch.rand(()).item())


class ViDAR(nn.Module):
    def __init__(
        self,
        backbone: nn.Module,
        neck: nn.Module,
        history_encoder: HistoryEncoder,
        occupancy_head: OccupancyHead,
        loss: ViDARLoss,
        future_predictor: FuturePredictor | None,
        *,
        pc_range: PointCloudRange,
        train_cfg: TrainConfig | None = None,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.neck = neck
        self.history_encoder = history_encoder
        self.future_predictor = future_predictor
        self.occupancy_head = occupancy_head
        self.loss = loss
        self.pc_range = tuple(pc_range)
        self.cfg = train_cfg or TrainConfig()
        self.grid_mask = GridMask(prob=self.cfg.grid_mask_prob)
        if self.cfg.future_pred_frame_num > 0 and future_predictor is None:
            raise ValueError("future_pred_frame_num > 0 needs a future_predictor")

    @property
    def bev_hw(self) -> tuple[int, int]:
        return self.history_encoder.bev_hw

    # ------------------------------------------------------------------ history encoder
    @contextmanager
    def _frozen(self) -> Iterator[None]:
        """Eval mode + no grad, restoring the previous mode (ViDAR's memory-saving history pass)."""
        was_training = self.training
        self.eval()
        try:
            with torch.no_grad():
                yield
        finally:
            self.train(was_training)

    def extract_img_feats(self, images: Tensor, flipped: Tensor | None = None) -> list[Tensor]:
        """``[B, N, 3, H, W]`` -> per level ``[B, N, C, h, w]`` (features un-flipped if needed)."""
        bs, num_cams = images.shape[:2]
        x = images.flatten(0, 1)
        if self.cfg.grid_mask:
            x = self.grid_mask(x)
        feats = [f.view(bs, num_cams, *f.shape[1:]) for f in self.neck(self.backbone(x))]
        if flipped is not None and bool(flipped.any()):
            mask = flipped.view(bs, 1, 1, 1, 1)
            feats = [torch.where(mask, f.flip(-1), f) for f in feats]
        return feats

    def encode_frame(
        self,
        batch: SurroundViewSequence,
        t: int,
        prev_bev: Tensor | None,
        feats: list[Tensor] | None = None,
        images: Tensor | None = None,
    ) -> Tensor:
        """BEV map of frame ``t`` given the previous BEV. Returns ``[B, L, C]``."""
        if feats is None:
            imgs = batch.images[:, t] if images is None else images
            feats = self.extract_img_feats(imgs, batch.flipped)
        has_prev = None
        if prev_bev is not None:
            has_prev = batch.prev_bev_exists[:, t].bool()
            if not bool(has_prev.any()):
                prev_bev, has_prev = None, None
        return self.history_encoder(
            feats,
            can_bus=batch.can_bus[:, t],
            lidar2global_rotation=batch.lidar2global_rotation[:, t],
            lidar2img=batch.lidar2img[:, t],
            img_hw=batch.image_hw,
            prev_bev=prev_bev,
            has_prev=has_prev,
            cam_ids=batch.cam_ids,
        )

    def encode_history(
        self, batch: SurroundViewSequence, drop_prev_index: int = -1
    ) -> Tensor | None:
        """Run the encoder recurrently over the history frames ``0..T-2``.

        The first frames run without gradients in eval mode; in training the last
        ``backward_prev_frame_num`` frames get encoder gradients (image features still frozen).
        """
        num_hist = batch.images.shape[1] - 1
        backward = min(self.cfg.backward_prev_frame_num, num_hist) if self.training else 0
        frozen_end = num_hist - backward
        prev: Tensor | None = None
        with self._frozen():
            for t in range(frozen_end):
                prev = self.encode_frame(batch, t, prev)
                if t < drop_prev_index:
                    prev = None
        for t in range(frozen_end, num_hist):
            with self._frozen():
                feats = self.extract_img_feats(batch.images[:, t], batch.flipped)
            prev = self.encode_frame(batch, t, prev, feats=feats)
        return prev

    # ------------------------------------------------------------------ future decoder
    def rollout_future(
        self,
        ref_bev: Tensor,
        batch: SurroundViewSequence,
        num_frames: int,
        supervised: set[int] | None = None,
    ) -> dict[int, Tensor]:
        """Auto-regressively predict ``num_frames`` future BEV maps (paper Fig. 5).

        Frames not in ``supervised`` are predicted without gradients. Returns
        ``{frame: [num_layers, B, L, C]}`` for the supervised (or all) frames.
        """
        if num_frames == 0:
            return {}
        if self.future_predictor is None:
            raise RuntimeError("model was built without a future predictor")
        q = batch.queue_length
        prev_input = ref_bev[:, None]
        ref_to_history = batch.ref2cur[:, q][:, None]
        out: dict[int, Tensor] = {}
        for f in range(1, num_frames + 1):
            tgt, aligned = align_bev_queries(
                batch.cur2ref[:, q + f], ref_to_history, self.bev_hw, self.pc_range
            )
            keep = supervised is None or f in supervised
            with nullcontext() if keep else torch.no_grad():
                pred = self.future_predictor(prev_input, batch.future_can_bus[:, f], tgt, aligned)
            if keep:
                out[f] = pred
            prev_input = torch.cat([prev_input, pred[-1][:, None]], 1)[:, 1:]
            ref_to_history = torch.cat([ref_to_history, batch.ref2cur[:, q + f][:, None]], 1)[:, 1:]
        return out

    def _stack_frames(self, ref_bev: Tensor, future: dict[int, Tensor]) -> Tensor:
        """``[frames, layers, B, L, C]``; the current frame is repeated for every layer."""
        num_layers = self.occupancy_head.num_layers
        frames = [ref_bev[None].expand(num_layers, -1, -1, -1)]
        frames += [future[f] for f in sorted(future)]
        return torch.stack(frames)

    # ------------------------------------------------------------------ train / predict
    def forward(self, batch: SurroundViewSequence) -> dict[str, Tensor]:
        """Pre-training losses (``loss`` is their sum). Random augmentations only in train mode."""
        num_frames = batch.images.shape[1]
        cur_images = batch.images[:, -1]
        if self.training and _rand() < self.cfg.random_drop_image_rate:
            cur_images = torch.zeros_like(cur_images)
        drop_prev_index = -1
        if self.training and _rand() < self.cfg.random_drop_prev_rate:
            end = self.cfg.random_drop_prev_end_idx or num_frames
            drop_prev_index = int(torch.randint(self.cfg.random_drop_prev_start_idx, end, ()))

        prev_bev = self.encode_history(batch, drop_prev_index)
        ref_bev = self.encode_frame(batch, num_frames - 1, prev_bev, images=cur_images)

        num_future = self.cfg.future_pred_frame_num
        if num_future and not self.cfg.supervise_all_future:
            chosen = int(torch.randint(1, num_future + 1, ()))
            supervised = {chosen}
        else:
            supervised = set(range(1, num_future + 1))
        future = self.rollout_future(ref_bev, batch, num_future, supervised)
        occupancy = self.occupancy_head(self._stack_frames(ref_bev, future))

        losses = self.loss(
            occupancy,
            batch.points,
            batch.cur2ref,
            batch.ref2cur,
            valid_frames=[0, *sorted(future)],
            full_history=bool(batch.prev_bev_exists[:, 1:].all()),
        )
        losses["loss"] = torch.stack(list(losses.values())).sum()
        return losses

    @torch.no_grad()
    def predict(
        self, batch: SurroundViewSequence, num_future: int | None = None
    ) -> ViDARPrediction:
        """Forecast point clouds for the current frame and ``num_future`` future frames, rendered
        along the ground-truth LiDAR rays of each frame (ViDAR ``forward_test``)."""
        num_future = self.cfg.test_future_frame_num if num_future is None else num_future
        num_frames = batch.images.shape[1]
        with self._frozen():
            prev = None
            for t in range(num_frames):
                prev = self.encode_frame(batch, t, prev)
            assert prev is not None
            future = self.rollout_future(prev, batch, num_future)
            stacked = self._stack_frames(prev, future)
            occupancy = self.occupancy_head(stacked)

        bs = batch.batch_size
        bev_h, bev_w = self.bev_hw
        num_height = self.occupancy_head.num_height
        own = occupancy[:, -1, self.occupancy_head.current_channel]  # V, B, L, Z
        volumes = own.permute(1, 0, 3, 2).reshape(bs, -1, num_height, bev_h, bev_w)
        q = batch.queue_length
        frames = [q + v for v in range(num_future + 1)]
        points, origins = gather_frame_points(
            batch.points, frames, frames, batch.cur2ref, batch.ref2cur
        )
        pred, gt = decode_point_clouds(
            volumes, points, origins, self.pc_range, self.loss.ray_grid_num, self.loss.ray_grid_step
        )
        return ViDARPrediction(pred, gt, volumes, stacked[:, -1])

    def param_groups(self, lr: float, backbone_lr_mult: float = 0.1) -> list[dict[str, object]]:
        """AdamW groups as in ViDAR (``img_backbone`` at ``0.1 x lr``); frozen params excluded."""
        backbone = [p for p in self.backbone.parameters() if p.requires_grad]
        ids = {id(p) for p in self.backbone.parameters()}
        rest = [p for p in self.parameters() if p.requires_grad and id(p) not in ids]
        return [
            {"params": backbone, "lr": lr * backbone_lr_mult},
            {"params": rest, "lr": lr},
        ]
