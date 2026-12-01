"""ViDAR configuration as plain dataclasses (Hydra structured-config friendly).

Presets reproduce the released nuScenes configs:
  * :meth:`ViDARConfig.nuscenes_1future`: ``vidar_pretrain/nusc_1_8_subset/vidar_1_8_nusc_1future.py``
  * :meth:`ViDARConfig.nuscenes_3future`: ``vidar_pretrain/nusc_1_8_subset/vidar_1_8_nusc_3future.py``
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from navis.data.nuscenes import NUSCENES_PC_RANGE


@dataclass
class BackboneConfig:
    depth: int = 101
    base_channels: int = 64
    out_indices: tuple[int, ...] = (1, 2, 3)
    frozen_stages: int = 1
    norm_eval: bool = True
    norm_requires_grad: bool = False
    style: Literal["pytorch", "caffe"] = "caffe"
    dcn_stages: tuple[bool, ...] = (False, False, True, True)


@dataclass
class NeckConfig:
    num_outs: int = 4
    add_extra_convs: Literal["on_input", "on_lateral", "on_output"] | None = "on_output"
    relu_before_extra_convs: bool = True


@dataclass
class LatentRenderConfig:
    pred_height: int = 16
    num_pred_fcs: int = 0
    grid_num: int = 256
    grid_step: float = 1.0
    reduction: int = 16
    act: Literal["sigmoid", "exp"] = "sigmoid"


@dataclass
class EncoderConfig:
    """History Encoder (BEVFormer-base encoder)."""

    num_layers: int = 6
    num_heads: int = 8
    num_points_in_pillar: int = 4
    temporal_num_points: int = 4
    spatial_num_points: int = 8
    ffn_channels: int = 512
    ffn_dropout: float = 0.1
    attn_dropout: float = 0.1
    num_cams: int = 6
    latent_render_layers: tuple[int, ...] = (2,)
    latent_render: LatentRenderConfig = field(default_factory=LatentRenderConfig)
    rotate_prev_bev: bool = True
    use_shift: bool = True
    use_can_bus: bool = True
    can_bus_norm: bool = True
    use_cams_embeds: bool = True


@dataclass
class FutureDecoderConfig:
    num_layers: int = 1
    num_heads: int = 8
    num_points: int = 4
    ffn_channels: int = 512
    ffn_dropout: float = 0.1
    attn_dropout: float = 0.1
    num_prev_frames: int = 1
    can_bus_dims: tuple[int, ...] = (0, 1, 2, 17)
    can_bus_norm: bool = True
    latent_render_layers: tuple[int, ...] = ()
    latent_render: LatentRenderConfig = field(default_factory=LatentRenderConfig)


@dataclass
class HeadConfig:
    """Occupancy projection (``ViDARHeadV1``)."""

    num_height: int = 16
    num_pred_fcs: int = 0
    pred_history: int = 3
    pred_future: int = 1


@dataclass
class LossConfig:
    per_frame_loss_weight: tuple[float, ...] = (0.2, 0.4, 0.6, 1.0, 1.2)
    frame_loss_weight: tuple[float, ...] = (1.0,)
    ray_grid_num: int = 512
    ray_grid_step: float = 1.0
    use_ce_loss: bool = True
    use_dense_loss: bool = True
    dense_loss_weight: float = 1.0
    dense_sample_interval: int = 4


@dataclass
class TrainConfig:
    """Detector-level training behaviour (``ViDAR.__init__`` arguments)."""

    future_pred_frame_num: int = 0
    test_future_frame_num: int = 0
    supervise_all_future: bool = True
    random_drop_image_rate: float = 0.0
    random_drop_prev_rate: float = 0.1
    random_drop_prev_start_idx: int = 1
    random_drop_prev_end_idx: int | None = 3
    backward_prev_frame_num: int = 1
    grid_mask: bool = True
    grid_mask_prob: float = 0.7


@dataclass
class ViDARConfig:
    embed_dims: int = 256
    bev_h: int = 200
    bev_w: int = 200
    pc_range: tuple[float, ...] = NUSCENES_PC_RANGE
    history_queue_length: int = 4
    backbone: BackboneConfig = field(default_factory=BackboneConfig)
    neck: NeckConfig = field(default_factory=NeckConfig)
    encoder: EncoderConfig = field(default_factory=EncoderConfig)
    future: FutureDecoderConfig = field(default_factory=FutureDecoderConfig)
    head: HeadConfig = field(default_factory=HeadConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    def __post_init__(self) -> None:
        channels = 1 + self.head.pred_history + self.head.pred_future
        if len(self.loss.per_frame_loss_weight) != channels:
            raise ValueError(
                f"loss.per_frame_loss_weight has {len(self.loss.per_frame_loss_weight)} entries, "
                f"expected {channels} (1 + head.pred_history + head.pred_future)"
            )
        needed = self.train.future_pred_frame_num + 1
        if len(self.loss.frame_loss_weight) < needed:
            raise ValueError(f"loss.frame_loss_weight needs >= {needed} entries (current + future)")
        if self.head.pred_history > self.history_queue_length:
            raise ValueError("head.pred_history cannot exceed history_queue_length")

    @property
    def bev_hw(self) -> tuple[int, int]:
        return (self.bev_h, self.bev_w)

    @property
    def needs_future_decoder(self) -> bool:
        return max(self.train.future_pred_frame_num, self.train.test_future_frame_num) > 0

    @classmethod
    def nuscenes_1future(cls) -> ViDARConfig:
        """Current-frame rendering + 3 history / 1 future auxiliary channels, no rollout."""
        return cls()

    @classmethod
    def nuscenes_3future(cls) -> ViDARConfig:
        """3-frame auto-regressive rollout in training, 6 at test time."""
        return cls(
            future=FutureDecoderConfig(num_layers=3),
            encoder=EncoderConfig(latent_render=LatentRenderConfig(grid_step=0.5)),
            loss=LossConfig(frame_loss_weight=(1.0, 1.0, 1.0, 1.0)),
            train=TrainConfig(
                future_pred_frame_num=3,
                test_future_frame_num=6,
                random_drop_prev_rate=0.0,
                random_drop_prev_end_idx=None,
                backward_prev_frame_num=0,
            ),
        )
