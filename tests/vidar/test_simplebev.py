"""Simple-BEV History Encoder: lifting geometry, temporal warping, full-size shapes."""

from __future__ import annotations

import math

import pytest
import torch

from navis.data.nuscenes import NUSCENES_PADDED_HW, NUSCENES_PC_RANGE
from navis.models.vidar import ViDARConfig, build_backbone, build_history_encoder, build_neck
from navis.models.vidar.encoders import FrameGeometry, SimpleBEVHistoryEncoder
from navis.models.vidar.encoders.simplebev import lift_bilinear, warp_bev
from navis.models.vidar.ops.geometry import transform_points

from .conftest import small_batch, tiny_config


def _point_at(yaw_deg: float, dist: float = 20.0) -> torch.Tensor:
    """LiDAR point (x right, y forward) at camera height, ``yaw_deg`` counter-clockwise."""
    yaw = math.radians(yaw_deg)
    return torch.tensor([[-math.sin(yaw) * dist, math.cos(yaw) * dist, -0.3]])


def test_lift_samples_projected_pixel_and_averages_cameras() -> None:
    batch = small_batch()
    lidar2img = batch.lidar2img[:, 4]  # 6 nuScenes cameras
    h, w = 20, 32
    # feature 0 = normalized u coordinate of the pixel center, feature 1 = camera index
    u = ((torch.arange(w) + 0.5) / w).expand(h, w)
    feats = torch.stack([torch.stack([u, torch.full((h, w), float(c))]) for c in range(6)])[
        None
    ]  # 1, 6, 2, h, w

    ahead, overlap, below = _point_at(0.0), _point_at(28.0), torch.tensor([[0.0, 0.0, -30.0]])
    lifted, count = lift_bilinear(
        feats, lidar2img, batch.image_hw, torch.cat([ahead, overlap, below])
    )
    # straight ahead: only CAM_FRONT, at the image center
    assert count[0, 0, 0] == 1
    torch.testing.assert_close(lifted[0, :, 0], torch.tensor([0.5, 0.0]), atol=1e-3, rtol=0)
    # 28 deg left: CAM_FRONT (+-32 deg FOV) and CAM_FRONT_LEFT (55 +- 32 deg) both see it
    assert count[0, 0, 1] == 2
    torch.testing.assert_close(lifted[0, 1, 1], torch.tensor(1.0))  # mean of cameras 0 and 2
    # straight down from the sensor: no camera
    assert count[0, 0, 2] == 0 and lifted[0, :, 2].abs().sum() == 0


def test_warp_bev_follows_ego_motion() -> None:
    bev = torch.randn(1, 3, 16, 16)
    eye = torch.eye(4)[None]
    torch.testing.assert_close(warp_bev(bev, eye, NUSCENES_PC_RANGE), bev)

    cell = (NUSCENES_PC_RANGE[4] - NUSCENES_PC_RANGE[1]) / 16
    cur_to_prev = torch.eye(4)
    cur_to_prev[1, 3] = cell  # the previous frame sees every point one cell further along +y
    warped = warp_bev(bev, cur_to_prev.T[None], NUSCENES_PC_RANGE)
    torch.testing.assert_close(warped[:, :, :-1], bev[:, :, 1:])  # rows are y
    assert warped[:, :, -1].abs().max() < bev.abs().max()  # last row comes from outside


def test_frame_geometry_cur_to_prev_matches_sequence_poses() -> None:
    batch = small_batch()
    frame = FrameGeometry.from_sequence(batch, 3)
    assert (
        frame.cur_to_prev is not None and FrameGeometry.from_sequence(batch, 0).cur_to_prev is None
    )
    origin_prev = transform_points(torch.zeros(1, 3), frame.cur_to_prev[0])
    # ego drives ~2.5 m forward per frame: the current origin is ~2.5 m ahead in the previous frame
    assert 2.3 < origin_prev.norm() < 2.7


def test_full_size_shapes() -> None:
    """Paper setting on the meta device: ResNet-101 stages 2-3 on 928x1600, 200x200x8 voxels."""
    cfg = ViDARConfig.nuscenes_3future(encoder="simplebev")
    with torch.device("meta"):
        backbone = build_backbone(cfg).eval()
        neck = build_neck(cfg, backbone.out_channels)
        encoder = build_history_encoder(cfg)
        with torch.no_grad():
            feats = neck(backbone(torch.empty(6, 3, *NUSCENES_PADDED_HW)))
            frame = FrameGeometry(
                lidar2img=torch.empty(1, 6, 4, 4),
                img_hw=NUSCENES_PADDED_HW,
                can_bus=torch.empty(1, 18),
                lidar2global_rotation=torch.empty(1, 3, 3),
                cur_to_prev=torch.empty(1, 4, 4),
            )
            bev = encoder([feats[0][None]], frame, prev_bev=torch.empty(1, 200 * 200, 256))
    assert isinstance(encoder, SimpleBEVHistoryEncoder)
    assert [tuple(f.shape) for f in feats] == [(6, 128, 116, 200)]
    assert tuple(bev.shape) == (1, 200 * 200, 256)
    assert encoder.voxel_centers.shape == (8 * 200 * 200, 3)


def test_missing_history_is_per_sample() -> None:
    cfg = tiny_config(0, "simplebev")
    encoder = build_history_encoder(cfg).eval()
    batch = small_batch(batch_size=2)
    frame = FrameGeometry.from_sequence(batch, 2)
    feats = [torch.randn(2, 6, cfg.simplebev.image_channels, 20, 32)]
    prev = torch.randn(2, cfg.bev_h * cfg.bev_w, cfg.embed_dims)

    def sample(i: int) -> FrameGeometry:
        assert frame.cur_to_prev is not None
        return FrameGeometry(
            frame.lidar2img[i : i + 1], frame.img_hw, frame.can_bus[i : i + 1],
            frame.lidar2global_rotation[i : i + 1], frame.cur_to_prev[i : i + 1],
        )  # fmt: skip

    with torch.no_grad():
        mixed = encoder(feats, frame, prev_bev=prev, has_prev=torch.tensor([True, False]))
        with_prev = encoder([feats[0][:1]], sample(0), prev_bev=prev[:1])
        alone = encoder([feats[0][1:]], sample(1))
    torch.testing.assert_close(mixed[:1], with_prev, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(mixed[1:], alone, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("position", ["pre", "post", None])
@pytest.mark.parametrize("temporal", [True, False])
def test_encoder_options(position: str | None, temporal: bool) -> None:
    cfg = tiny_config(0, "simplebev")
    cfg.simplebev.latent_render_position = position  # type: ignore[assignment]
    cfg.simplebev.temporal_fusion = temporal
    encoder = build_history_encoder(cfg)
    assert (encoder.latent_render is None) == (position is None)  # type: ignore[union-attr]
    batch = small_batch()
    feats = [torch.randn(1, 6, cfg.simplebev.image_channels, 20, 32)]
    out = encoder(
        feats,
        FrameGeometry.from_sequence(batch, 1),
        prev_bev=torch.randn(1, cfg.bev_h * cfg.bev_w, cfg.embed_dims),
    )
    out.mean().backward()
    assert out.shape == (1, cfg.bev_h * cfg.bev_w, cfg.embed_dims)
    assert all(p.grad is not None for p in encoder.parameters())
