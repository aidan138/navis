"""Individual ViDAR components: interfaces, full nuScenes sizes (on the meta device) and invariants."""

from __future__ import annotations

import pytest
import torch

from navis.data.nuscenes import NUSCENES_PADDED_HW
from navis.models.vidar import (
    ViDARConfig,
    build_backbone,
    build_future_predictor,
    build_history_encoder,
    build_latent_rendering,
    build_neck,
    build_occupancy_head,
)
from navis.models.vidar.attention import TemporalSelfAttention
from navis.models.vidar.config import LatentRenderConfig
from navis.models.vidar.future_decoder import align_bev_queries

from .conftest import small_batch, tiny_config


def test_backbone_and_fpn_full_nuscenes_shapes() -> None:
    """ResNet101-DCN + FPN on 6 x 928 x 1600 (shape-only, meta device)."""
    cfg = ViDARConfig.nuscenes_1future()
    with torch.device("meta"):
        backbone = build_backbone(cfg).eval()
        neck = build_neck(cfg, backbone.out_channels)
        with torch.no_grad():
            feats = neck(backbone(torch.empty(6, 3, *NUSCENES_PADDED_HW)))
    assert backbone.out_channels == [512, 1024, 2048]
    assert [tuple(f.shape) for f in feats] == [
        (6, 256, 116, 200),
        (6, 256, 58, 100),
        (6, 256, 29, 50),
        (6, 256, 15, 25),
    ]


def test_backbone_frozen_parts() -> None:
    backbone = build_backbone(ViDARConfig()).train()
    frozen = [n for n, p in backbone.named_parameters() if not p.requires_grad]
    assert any(n.startswith("conv1") for n in frozen)
    assert any(n.startswith("layer1.") for n in frozen)
    assert all(not m.training for m in backbone.modules() if isinstance(m, torch.nn.BatchNorm2d))
    trainable = [n for n, p in backbone.named_parameters() if p.requires_grad]
    assert "layer3.0.conv2.conv_offset.weight" in trainable  # DCNv2 in stage 3
    assert all("bn" not in n and "downsample.1" not in n for n in trainable)


def test_latent_rendering_full_size_shape() -> None:
    """Paper setting: 200x200 BEV, 256 channels, 16 groups (meta device)."""
    with torch.device("meta"):
        lr = build_latent_rendering(256, LatentRenderConfig())
        out = lr(torch.empty(1, 200, 200, 256))
    assert out.shape == (1, 200, 200, 256)


def test_latent_rendering_values_and_grads() -> None:
    lr = build_latent_rendering(32, LatentRenderConfig(pred_height=4, grid_num=24, reduction=4))
    x = torch.randn(2, 16, 16, 32, requires_grad=True)
    out = lr(x)
    assert out.shape == x.shape and torch.isfinite(out).all()
    out.square().mean().backward()
    assert all(p.grad is not None for p in lr.parameters())


def test_future_predictor_and_head_full_size_shapes() -> None:
    cfg = ViDARConfig.nuscenes_3future()
    with torch.device("meta"):
        predictor = build_future_predictor(cfg)
        head = build_occupancy_head(cfg)
        bs, cells = 1, cfg.bev_h * cfg.bev_w
        pred = predictor(
            torch.empty(bs, 1, cells, 256),
            torch.empty(bs, 18),
            torch.empty(bs, cells, 2),
            torch.empty(bs, cells, 1, 2),
        )
        occ = head(torch.stack([pred, pred]))
    assert pred.shape == (3, bs, cells, 256)  # one output per decoder layer
    assert occ.shape == (2, 3, 5, bs, cells, 16)  # frames, layers, channels, B, L, Z


def test_align_bev_queries_identity_motion() -> None:
    eye = torch.eye(4).expand(2, 4, 4)
    tgt, aligned = align_bev_queries(
        eye, eye[:, None], (8, 8), (-51.2, -51.2, -5.0, 51.2, 51.2, 3.0)
    )
    torch.testing.assert_close(aligned[:, :, 0], tgt)


def test_temporal_attention_without_history_is_per_sample() -> None:
    """A sample without history must match running it alone with ``prev_bev=None``."""
    cfg = tiny_config()
    encoder = build_history_encoder(cfg).eval()
    batch = small_batch()
    feats = [
        torch.randn(2, 6, cfg.embed_dims, h, w) for h, w in ((20, 32), (10, 16), (5, 8), (3, 4))
    ]
    common = dict(
        can_bus=batch.can_bus[:, 2].repeat(2, 1),
        lidar2global_rotation=batch.lidar2global_rotation[:, 2].repeat(2, 1, 1),
        lidar2img=batch.lidar2img[:, 2].repeat(2, 1, 1, 1),
        img_hw=batch.image_hw,
    )
    prev = torch.randn(2, cfg.bev_h * cfg.bev_w, cfg.embed_dims)
    with torch.no_grad():
        mixed = encoder(feats, prev_bev=prev, has_prev=torch.tensor([True, False]), **common)
        alone = encoder(
            [f[1:] for f in feats],
            **{k: v[1:] if torch.is_tensor(v) else v for k, v in common.items()},
        )
        with_prev = encoder(
            [f[:1] for f in feats],
            prev_bev=prev[:1],
            **{k: v[:1] if torch.is_tensor(v) else v for k, v in common.items()},
        )
    torch.testing.assert_close(mixed[1:], alone, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(mixed[:1], with_prev, atol=1e-5, rtol=1e-5)


def test_history_encoder_camera_subset_selects_embeddings() -> None:
    cfg = tiny_config()
    encoder = build_history_encoder(cfg).eval()
    batch = small_batch(cameras=(0, 1, 2))
    feats = [
        torch.randn(1, 3, cfg.embed_dims, h, w) for h, w in ((20, 32), (10, 16), (5, 8), (3, 4))
    ]
    kwargs = dict(
        can_bus=batch.can_bus[:, 4],
        lidar2global_rotation=batch.lidar2global_rotation[:, 4],
        lidar2img=batch.lidar2img[:, 4],
        img_hw=batch.image_hw,
    )
    with torch.no_grad():
        out = encoder(feats, cam_ids=batch.cam_ids, **kwargs)
    assert out.shape == (1, cfg.bev_h * cfg.bev_w, cfg.embed_dims)
    with pytest.raises(ValueError, match="camera embeddings"):
        encoder(feats, **kwargs)  # 3 cameras, 6 embeddings, no cam_ids


def test_occupancy_head_extra_channels_are_residuals() -> None:
    head = build_occupancy_head(tiny_config())
    feats = torch.randn(1, head.num_layers, 1, 10, 32)
    occ = head(feats)
    raw = head.bev_pred_head[0](feats[:, 0]).view(1, 1, 10, 8, 5)
    own = head.current_channel
    torch.testing.assert_close(occ[:, 0, own], raw[..., own])
    torch.testing.assert_close(occ[:, 0, 0], raw[..., 0] + raw[..., own])


def test_temporal_attention_init_matches_deformable_detr() -> None:
    tsa = TemporalSelfAttention(32, num_heads=4, num_levels=1, num_points=4)
    bias = tsa.sampling_offsets.bias.view(4, 2, 4, 2)  # heads, queue, points, xy
    torch.testing.assert_close(bias[:, :, 1], 2 * bias[:, :, 0])
    assert torch.count_nonzero(tsa.attention_weights.weight) == 0
