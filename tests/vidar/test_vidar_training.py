"""End-to-end training of ViDAR (BEVFormer and Simple-BEV History Encoders) on nuScenes-shaped
batches (reduced resolution, CPU)."""

from __future__ import annotations

import itertools

import pytest
import torch

from navis.models import MODELS
from navis.models.vidar import ViDAR, ViDARConfig, build_vidar
from navis.models.vidar.encoders import BEVFormerHistoryEncoder, SimpleBEVHistoryEncoder
from navis.models.vidar.encoders.simplebev import SimpleBEVNeck
from navis.models.vidar.neck import FPN

from .conftest import ENCODERS, small_batch, tiny_config

encoders = pytest.mark.parametrize("encoder", ENCODERS)


def _train_step(model: ViDAR, batch, optim: torch.optim.Optimizer) -> dict[str, torch.Tensor]:  # type: ignore[no-untyped-def]
    optim.zero_grad()
    losses = model(batch)
    losses["loss"].backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 35.0)  # ViDAR grad_clip max_norm=35
    optim.step()
    return losses


def test_registered_in_model_registry() -> None:
    assert "vidar" in MODELS and "vidar_simplebev" in MODELS


def test_registry_builds_both_variants() -> None:
    """Both variants are built from the registry (on the meta device: no memory, no init cost)."""
    with torch.device("meta"):
        vidar = MODELS.build("vidar")
        simplebev = MODELS.build("vidar_simplebev")
    assert isinstance(vidar.history_encoder, BEVFormerHistoryEncoder)
    assert isinstance(vidar.neck, FPN)
    assert isinstance(simplebev.history_encoder, SimpleBEVHistoryEncoder)
    assert isinstance(simplebev.neck, SimpleBEVNeck)
    assert simplebev.backbone.out_channels == [512, 1024]  # ResNet-101 stages 2-3
    # everything after the History Encoder is shared
    assert type(vidar.occupancy_head) is type(simplebev.occupancy_head)
    with pytest.raises(ValueError, match="simplebev"):
        MODELS.build("vidar_simplebev", cfg=ViDARConfig())


def test_batch_matches_nuscenes_contract() -> None:
    batch = small_batch(future_length=4)
    assert batch.images.shape[:3] == (1, 5, 6)  # B, 4 history + current, 6 cameras
    assert batch.images.shape[-2] % 32 == 0 and batch.images.shape[-1] % 32 == 0
    assert batch.lidar2img.shape == (1, 5, 6, 4, 4)
    assert batch.can_bus.shape == (1, 5, 18)
    assert batch.future_can_bus.shape == (1, 5, 18)
    assert batch.cur2ref.shape == (1, 9, 4, 4)
    pts = batch.points[0]
    assert pts.shape[1] == 5 and set(pts[:, -1].long().tolist()) == set(range(9))
    torch.testing.assert_close(batch.cur2ref[0, 4], torch.eye(4))  # current frame = reference


@encoders
@pytest.mark.parametrize("future", [0, 2], ids=["current-frame", "rollout-2"])
def test_one_training_step(future: int, encoder: str) -> None:
    model = build_vidar(tiny_config(future, encoder)).train()  # type: ignore[arg-type]
    batch = small_batch(future_length=future + 1)
    params = {n: p.detach().clone() for n, p in model.named_parameters()}
    optim = torch.optim.AdamW(model.param_groups(2e-4), lr=2e-4, weight_decay=0.01)

    losses = _train_step(model, batch, optim)

    assert torch.isfinite(losses["loss"]) and losses["loss"] > 0
    for i in range(5):  # 3 history + own + 1 future occupancy channel
        assert f"frame.{i}.ray_ce" in losses and f"frame.{i}.dense" in losses
    no_grad = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]
    assert no_grad == []
    for n, p in model.named_parameters():
        if not p.requires_grad:  # frozen stem / stage 1 / BatchNorm
            assert torch.equal(p, params[n]), n
    changed = [n for n, p in model.named_parameters() if not torch.equal(p, params[n])]
    assert any(n.startswith("history_encoder.") for n in changed)
    assert any(n.startswith("occupancy_head.") for n in changed)


@encoders
def test_loss_decreases_when_overfitting_one_batch(encoder: str) -> None:
    cfg = tiny_config(1, encoder, grid_mask=False, random_drop_prev_rate=0.0)  # type: ignore[arg-type]
    model = build_vidar(cfg).train()
    for m in model.modules():  # deterministic objective for the comparison
        if isinstance(m, torch.nn.Dropout):
            m.p = 0.0
    batch = small_batch(future_length=2)
    optim = torch.optim.AdamW(model.param_groups(2e-3, backbone_lr_mult=1.0), lr=2e-3)

    history = [_train_step(model, batch, optim)["loss"].item() for _ in range(30)]
    first, last = sum(history[:3]) / 3, sum(history[-3:]) / 3
    assert last < 0.9 * first, history
    assert sum(b < a for a, b in itertools.pairwise(history)) >= 25, history


@encoders
def test_predict_renders_point_clouds_on_gt_rays(encoder: str) -> None:
    model = build_vidar(tiny_config(2, encoder)).eval()  # type: ignore[arg-type]
    batch = small_batch(future_length=3)
    out = model.predict(batch)
    assert out.occupancy.shape == (1, 3, 8, 32, 32)  # B, current + 2 future, Z, H, W
    assert out.bev_features.shape == (3, 1, 32 * 32, 32)
    assert len(out.pred_points[0]) == 3
    for pred, gt in zip(out.pred_points[0], out.gt_points[0], strict=True):
        assert pred.shape == gt.shape and pred.shape[0] > 0
        # rendered points lie on the ground-truth rays (same direction from the sensor)
        cos = torch.nn.functional.cosine_similarity(pred, gt, dim=-1)
        assert (cos > 0.999).all()


@encoders
def test_camera_subset_rig_trains(encoder: str) -> None:
    """front3 rig. BEVFormer selects its rows of the 6-camera embedding; Simple-BEV's lifting is
    camera-agnostic (BEV cells no camera sees get zero features)."""
    model = build_vidar(tiny_config(0, encoder)).train()  # type: ignore[arg-type]
    batch = small_batch(cameras=(0, 1, 2))
    assert batch.images.shape[2] == 3
    losses = model(batch)
    losses["loss"].backward()
    assert torch.isfinite(losses["loss"])
    if encoder == "bevformer":
        grad = model.history_encoder.cams_embeds.grad
        assert grad is not None and grad[:3].abs().sum() > 0 and grad[3:].abs().sum() == 0


@encoders
def test_batch_size_two_and_scene_boundary(encoder: str) -> None:
    """Second sample's history crosses a scene boundary: only its own-frame channel is supervised."""
    model = build_vidar(tiny_config(0, encoder)).train()  # type: ignore[arg-type]
    batch = small_batch(batch_size=2)
    batch.prev_bev_exists[1, :3] = False
    losses = model(batch)
    assert torch.isfinite(losses["loss"])
    assert losses["frame.0.ray_ce"] == 0 and losses["frame.3.ray_ce"] > 0
    losses["loss"].backward()
