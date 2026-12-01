"""ViDAR configuration as plain dataclasses, loadable from YAML (``configs/model/vidar*.yaml``).

``ViDARConfig.encoder`` picks the History Encoder; its settings live in ``bevformer`` (+ ``fpn``)
or ``simplebev``. Presets reproduce the released nuScenes configs, with either encoder:
  * :meth:`ViDARConfig.nuscenes_1future`: ``vidar_pretrain/nusc_1_8_subset/vidar_1_8_nusc_1future.py``
  * :meth:`ViDARConfig.nuscenes_3future`: ``vidar_pretrain/nusc_1_8_subset/vidar_1_8_nusc_3future.py``
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from typing import Any, Literal

from navis.data.nuscenes import NUSCENES_PC_RANGE
from navis.utils.dataclass_config import from_dict, to_dict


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


EncoderType = Literal["bevformer", "simplebev"]


@dataclass
class FPNConfig:
    """BEVFormer's multi-scale neck."""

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
class BEVFormerConfig:
    """BEVFormer-base History Encoder (ViDAR default)."""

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
class SimpleBEVConfig:
    """Simple-BEV History Encoder (bilinear lifting). Defaults follow the Simple-BEV paper."""

    image_channels: int = 128  # lifted feature channels C
    neck_channels: int = 512  # width of the upsample-concat image head
    num_z: int = 8  # vertical voxels over pc_range z
    bev_width: int = 64  # BEV ResNet-18 first-stage width (stages: w, 2w, 4w)
    temporal_fusion: bool = True  # warp + fuse the previous BEV (not in Simple-BEV)
    latent_render_position: Literal["pre", "post"] | None = "pre"  # None disables it
    latent_render: LatentRenderConfig = field(default_factory=LatentRenderConfig)
    ffn_channels: int = 512
    ffn_dropout: float = 0.1


def simplebev_backbone() -> BackboneConfig:
    """Simple-BEV's image backbone: torchvision-style ResNet-101, stages 2 + 3 (strides 8, 16)."""
    return BackboneConfig(
        style="pytorch", out_indices=(1, 2), dcn_stages=(False, False, False, False)
    )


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
    encoder: EncoderType = "bevformer"
    backbone: BackboneConfig = field(default_factory=BackboneConfig)
    fpn: FPNConfig = field(default_factory=FPNConfig)
    bevformer: BEVFormerConfig = field(default_factory=BEVFormerConfig)
    simplebev: SimpleBEVConfig = field(default_factory=SimpleBEVConfig)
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
        if self.encoder not in ("bevformer", "simplebev"):
            raise ValueError(f"unknown encoder {self.encoder!r}")

    @property
    def bev_hw(self) -> tuple[int, int]:
        return (self.bev_h, self.bev_w)

    @property
    def needs_future_decoder(self) -> bool:
        return max(self.train.future_pred_frame_num, self.train.test_future_frame_num) > 0

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ViDARConfig:
        """From a (YAML / Hydra) mapping; missing keys keep their defaults, unknown keys raise."""
        return from_dict(cls, data)

    def to_dict(self) -> dict[str, Any]:
        return to_dict(self)

    def with_encoder(self, encoder: EncoderType) -> ViDARConfig:
        """Copy using ``encoder``; switching to Simple-BEV also switches to its image backbone."""
        if encoder == self.encoder:
            return self
        backbone = simplebev_backbone() if encoder == "simplebev" else BackboneConfig()
        return replace(self, encoder=encoder, backbone=backbone)

    @classmethod
    def nuscenes_1future(cls, encoder: EncoderType = "bevformer") -> ViDARConfig:
        """Current-frame rendering + 3 history / 1 future auxiliary channels, no rollout."""
        return cls().with_encoder(encoder)

    @classmethod
    def simplebev_small(cls) -> ViDARConfig:
        """Reduced Simple-BEV ViDAR (1-future) for limited GPU memory: ~1 m voxels, Simple-BEV's
        128-d latent, ResNet-50. See ``configs/model/vidar_simplebev_small.yaml`` for the reasoning.
        """
        latent_render = LatentRenderConfig(pred_height=8, grid_num=80, grid_step=1.0, reduction=16)
        return cls(
            encoder="simplebev",
            embed_dims=128,
            bev_h=100,
            bev_w=100,
            backbone=BackboneConfig(
                depth=50, style="pytorch", out_indices=(1, 2), dcn_stages=(False,) * 4
            ),
            simplebev=SimpleBEVConfig(
                image_channels=64,
                neck_channels=256,
                num_z=8,
                latent_render=latent_render,
                ffn_channels=256,
            ),
            future=FutureDecoderConfig(ffn_channels=256, latent_render=latent_render),
            head=HeadConfig(num_height=8),
            loss=LossConfig(ray_grid_num=128, dense_sample_interval=2),
        )

    @classmethod
    def nuscenes_3future(cls, encoder: EncoderType = "bevformer") -> ViDARConfig:
        """3-frame auto-regressive rollout in training, 6 at test time."""
        latent_render = LatentRenderConfig(grid_step=0.5)
        return cls(
            future=FutureDecoderConfig(num_layers=3),
            bevformer=BEVFormerConfig(latent_render=latent_render),
            simplebev=SimpleBEVConfig(latent_render=latent_render),
            loss=LossConfig(frame_loss_weight=(1.0, 1.0, 1.0, 1.0)),
            train=TrainConfig(
                future_pred_frame_num=3,
                test_future_frame_num=6,
                random_drop_prev_rate=0.0,
                random_drop_prev_end_idx=None,
                backward_prev_frame_num=0,
            ),
        ).with_encoder(encoder)
