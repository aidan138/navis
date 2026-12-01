"""Shared fixtures for the ViDAR port.

Fast tests keep everything about the nuScenes input contract (6 cameras, 4 history + 1 current
frame at 2 Hz, future frames, 18-d CAN bus, row-vector frame transforms, 5-column LiDAR points,
the nuScenes point cloud range) and shrink only image resolution, BEV grid and model width, so they
run on a laptop CPU. ``test_vidar_full_scale.py`` runs the real sizes.
"""

from __future__ import annotations

import pytest
import torch

from navis.data import SurroundViewSequence, synthetic_nuscenes_batch
from navis.models.vidar import ViDARConfig
from navis.models.vidar.config import (
    BackboneConfig,
    EncoderConfig,
    FutureDecoderConfig,
    HeadConfig,
    LatentRenderConfig,
    LossConfig,
    TrainConfig,
)

SMALL_IMAGE_SCALE = 0.16  # 900x1600 -> 144x256 (padded to 160x256)
SMALL_POINTS = 1500


def tiny_config(future: int = 0, **train: object) -> ViDARConfig:
    """nuScenes ViDAR with small widths; ``future`` > 0 enables the auto-regressive rollout."""
    return ViDARConfig(
        embed_dims=32,
        bev_h=32,
        bev_w=32,
        backbone=BackboneConfig(depth=50, base_channels=8),  # caffe style, DCNv2 in stages 3-4
        encoder=EncoderConfig(
            num_layers=3,
            num_heads=4,
            ffn_channels=64,
            latent_render=LatentRenderConfig(pred_height=4, grid_num=24, reduction=4),
        ),
        future=FutureDecoderConfig(num_layers=2, num_heads=4, ffn_channels=64),
        head=HeadConfig(num_height=8),
        loss=LossConfig(ray_grid_num=64, frame_loss_weight=(1.0,) * (future + 1)),
        train=TrainConfig(
            future_pred_frame_num=future,
            test_future_frame_num=future,
            **train,  # type: ignore[arg-type]
        ),
    )


def small_batch(future_length: int = 1, **kwargs: object) -> SurroundViewSequence:
    """Enough future frames for the auxiliary "+1 frame" channel (ViDAR future_length = F + 1)."""
    kwargs.setdefault("image_scale", SMALL_IMAGE_SCALE)
    kwargs.setdefault("points_per_frame", SMALL_POINTS)
    return synthetic_nuscenes_batch(future_length=future_length, **kwargs)  # type: ignore[arg-type]


@pytest.fixture(autouse=True)
def _seed() -> None:
    torch.manual_seed(0)
