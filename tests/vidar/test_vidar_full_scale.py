"""Full-size ViDAR training steps on exact nuScenes inputs.

6 cameras x 928 x 1600, 4 history frames + current, 34,720 LiDAR points per frame, 200 x 200 BEV,
ResNet101-DCN, released configs. Needs a large GPU (ViDAR reports ~63 GB per GPU for the 3-future
config, ~34 GB for its memory-efficient variant), so these are skipped without CUDA:

    uv run pytest -m slow tests/vidar/test_vidar_full_scale.py
"""

from __future__ import annotations

import pytest
import torch

from navis.data import synthetic_nuscenes_batch
from navis.models.vidar import ViDARConfig, build_vidar

pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="full-size ViDAR needs a CUDA GPU"),
]


@pytest.mark.parametrize("encoder", ["bevformer", "simplebev"])
@pytest.mark.parametrize(
    ("config", "future_length"),
    [(ViDARConfig.nuscenes_1future, 2), (ViDARConfig.nuscenes_3future, 4)],
    ids=["1future", "3future"],
)
def test_full_scale_training_step(config, future_length: int, encoder: str) -> None:  # type: ignore[no-untyped-def]
    torch.manual_seed(0)
    cfg = config(encoder=encoder)
    model = build_vidar(cfg).cuda().train()
    batch = synthetic_nuscenes_batch(future_length=future_length).to("cuda")
    assert batch.images.shape == (1, 5, 6, 3, 928, 1600)
    optim = torch.optim.AdamW(model.param_groups(2e-4), lr=2e-4, weight_decay=0.01)

    for _ in range(2):
        optim.zero_grad()
        losses = model(batch)
        losses["loss"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 35.0)
        optim.step()
        assert torch.isfinite(losses["loss"])
    print({k: round(v.item(), 4) for k, v in losses.items()})
    print(f"peak memory: {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")


def test_small_simplebev_training_step_half_resolution() -> None:
    """vidar_simplebev_small at its recommended 448x800-class input (6 cameras, 5 frames)."""
    torch.manual_seed(0)
    model = build_vidar(ViDARConfig.simplebev_small()).cuda().train()
    batch = synthetic_nuscenes_batch(future_length=2, image_scale=0.5).to("cuda")
    assert batch.images.shape == (1, 5, 6, 3, 480, 800)
    optim = torch.optim.AdamW(model.param_groups(2e-4), lr=2e-4, weight_decay=0.01)
    for _ in range(2):
        optim.zero_grad()
        losses = model(batch)
        losses["loss"].backward()
        optim.step()
        assert torch.isfinite(losses["loss"])
    print(f"peak memory: {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")
