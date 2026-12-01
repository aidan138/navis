"""ViDAR pre-training loss (ports ``ViDARHeadBase.loss`` + ``ViDARHeadV1.loss``).

For every occupancy channel ``i`` (earlier / own / later frame predicted from each BEV map) the LiDAR
points of the corresponding frame are moved into the BEV map's coordinates and two losses are applied:

* ``ray_ce``: paper Eq. 7: per ground-truth point, cross-entropy over (point, waypoints along its
  ray) with the point as the positive.
* ``dense``: render depths along rays through a coarse voxel grid with a Gumbel-softmax stopping
  point and match the rendered cloud to the ground truth with Chamfer distance.

Only the last decoder layer's prediction is supervised (as in ViDAR). If the history queue crosses a
scene boundary only the own-frame channel is supervised.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from navis.models.vidar.ops.chamfer import chamfer_distance
from navis.models.vidar.ops.geometry import PointCloudRange, bev_grid_3d, metric_to_voxel
from navis.models.vidar.rendering import gather_frame_points, gumbel_softmax_distance, sample_rays


class ViDARLoss(nn.Module):
    """
    Args:
        history_queue_length: frames before the current one (ViDAR ``queue_length``: 4).
        pred_history / pred_future: auxiliary channels of :class:`OccupancyHead`.
        per_frame_loss_weight: weight of each channel (length ``1 + pred_history + pred_future``).
        frame_loss_weight: weight of each rolled-out frame (index 0 = current frame).
        ray_grid_num / ray_grid_step: waypoints per ray and their spacing in voxels.
        dense_sample_interval: voxel stride of the dense-loss ray grid.
    """

    def __init__(
        self,
        bev_hw: tuple[int, int],
        num_height: int,
        pc_range: PointCloudRange,
        history_queue_length: int = 4,
        pred_history: int = 3,
        pred_future: int = 1,
        per_frame_loss_weight: Sequence[float] = (0.2, 0.4, 0.6, 1.0, 1.2),
        frame_loss_weight: Sequence[float] = (1.0,),
        ray_grid_num: int = 512,
        ray_grid_step: float = 1.0,
        use_ce_loss: bool = True,
        use_dense_loss: bool = True,
        dense_loss_weight: float = 1.0,
        dense_sample_interval: int = 4,
    ) -> None:
        super().__init__()
        if len(per_frame_loss_weight) != 1 + pred_history + pred_future:
            raise ValueError("per_frame_loss_weight needs one entry per occupancy channel")
        if not (use_ce_loss or use_dense_loss):
            raise ValueError("enable at least one loss")
        self.bev_hw, self.num_height, self.pc_range = bev_hw, num_height, tuple(pc_range)
        self.queue_length = history_queue_length
        self.pred_history, self.pred_future = pred_history, pred_future
        self.per_frame_loss_weight = tuple(per_frame_loss_weight)
        self.frame_loss_weight = tuple(frame_loss_weight)
        self.ray_grid_num, self.ray_grid_step = ray_grid_num, ray_grid_step
        self.use_ce_loss, self.use_dense_loss = use_ce_loss, use_dense_loss
        self.dense_loss_weight = dense_loss_weight
        self.dense_sample_interval = dense_sample_interval

    @property
    def num_channels(self) -> int:
        return 1 + self.pred_history + self.pred_future

    def _to_voxel(self, xyz: Tensor) -> Tensor:
        return metric_to_voxel(xyz, *self.bev_hw, self.num_height, self.pc_range)

    def forward(
        self,
        occupancy: Tensor,
        points: Sequence[Tensor],
        cur2ref: Tensor,
        ref2cur: Tensor,
        valid_frames: Sequence[int],
        full_history: bool = True,
    ) -> dict[str, Tensor]:
        """
        Args:
            occupancy: ``[V, layers, channels, B, L, Z]`` logits for the frames in ``valid_frames``.
            points: per sample ``[P, D]`` LiDAR points, last column = frame index in the sequence.
            cur2ref / ref2cur: ``[B, T, 4, 4]`` row-vector transforms of every sequence frame.
            valid_frames: rolled-out frame indices (0 = current) matching ``occupancy``'s first dim.
            full_history: all history frames belong to the current scene.
        """
        num_frames, _, num_channels, bs = occupancy.shape[:4]
        assert num_frames == len(valid_frames) and num_channels == self.num_channels
        bev_h, bev_w = self.bev_hw
        own = self.pred_history
        losses: dict[str, Tensor] = {}
        for i in range(num_channels):
            scale = self.per_frame_loss_weight[i]
            if not full_history and i != own:
                scale = 0.0
            src = [v + self.queue_length - own + i for v in valid_frames]
            tgt = [v + self.queue_length for v in valid_frames]
            if i == own:
                weights = [self.frame_loss_weight[v] for v in valid_frames]
                weight_sum = float(sum(self.frame_loss_weight))
            else:  # auxiliary channels: only the current frame's BEV map is supervised.
                weights = [1.0 if v == 0 else 0.0 for v in valid_frames]
                weight_sum = 1.0
            if scale == 0.0:
                weights = [0.0] * len(weights)

            volumes = occupancy[:, -1, i].permute(1, 0, 3, 2)  # B, V, Z, L
            volumes = volumes.reshape(bs, num_frames, self.num_height, bev_h, bev_w)
            frame_points, origins = gather_frame_points(points, src, tgt, cur2ref, ref2cur)
            vox_points = [self._to_voxel(p[:, :3]) for p in frame_points]
            vox_frame = [p[:, 3].round().long() for p in frame_points]
            vox_origins = self._to_voxel(origins)

            if self.use_ce_loss:
                ce = self._ray_ce_loss(volumes, vox_origins, vox_points, vox_frame, weights)
                losses[f"frame.{i}.ray_ce"] = ce * scale
            if self.use_dense_loss:
                dense = self._dense_loss(
                    volumes, vox_origins, vox_points, vox_frame, weights, weight_sum
                )
                losses[f"frame.{i}.dense"] = dense * self.dense_loss_weight * scale
        return losses

    def _ray_ce_loss(
        self,
        volumes: Tensor,
        origins: Tensor,
        points: Sequence[Tensor],
        frame_ids: Sequence[Tensor],
        weights: Sequence[float],
    ) -> Tensor:
        total = volumes.new_zeros(())
        weight_total = 0.0
        for b in range(volumes.shape[0]):
            for v, w in enumerate(weights):
                targets = points[b][frame_ids[b] == v]
                if w == 0.0 or len(targets) == 0:
                    continue
                rays = sample_rays(
                    volumes[b, v],
                    origins[b, v],
                    targets,
                    self.ray_grid_num,
                    self.ray_grid_step,
                    include_target=True,
                    drop_outside_targets=True,
                )
                if rays.logits.shape[0] == 0:
                    continue
                labels = rays.logits.new_zeros(rays.logits.shape[0], dtype=torch.long)
                total = total + F.cross_entropy(rays.logits, labels, reduction="sum") * w
                weight_total += w * rays.logits.shape[0]
        return total / max(weight_total, 1.0)

    def _dense_loss(
        self,
        volumes: Tensor,
        origins: Tensor,
        points: Sequence[Tensor],
        frame_ids: Sequence[Tensor],
        weights: Sequence[float],
        weight_sum: float,
    ) -> Tensor:
        bs, _, depth, height, width = volumes.shape
        n = self.dense_sample_interval
        nz = max(depth // n, 1)
        grid = bev_grid_3d(
            max(height // n, 1),
            max(width // n, 1),
            nz,
            nz,
            bs,
            device=volumes.device,
            dtype=volumes.dtype,
        )
        grid = (grid * grid.new_tensor([width, height, depth])).view(bs, -1, 3)

        total = volumes.new_zeros(())
        for b in range(bs):
            for v, w in enumerate(weights):
                if w == 0.0:
                    continue
                gt = points[b][frame_ids[b] == v]
                gt = gt[
                    (gt[:, 0] > 0)
                    & (gt[:, 0] < width - 1)
                    & (gt[:, 1] > 0)
                    & (gt[:, 1] < height - 1)
                    & (gt[:, 2] > 0)
                    & (gt[:, 2] < depth - 1)
                ]
                if len(gt) == 0:
                    continue
                origin = origins[b, v]
                rays = sample_rays(
                    volumes[b, v],
                    origin,
                    grid[b],
                    self.ray_grid_num,
                    self.ray_grid_step,
                    include_target=True,
                    drop_outside_targets=False,
                )
                dist = gumbel_softmax_distance(rays.logits[:, 1:], rays.lengths[:, 1:])
                dirs = grid[b] - origin
                dirs = dirs / dirs.norm(dim=-1, keepdim=True)
                keep = dist > 0
                pred = dirs[keep] * dist[keep, None]  # relative to the origin
                src, dst = chamfer_distance(pred * 0.1, (gt - origin) * 0.1)
                total = total + (src + dst) / 2 * w
        return total / (weight_sum * bs)
