"""Operators that replace mmcv / mmdet3d / chamferdist."""

from __future__ import annotations

import torch

from navis.data.nuscenes import NUSCENES_PC_RANGE
from navis.models.vidar.ops import (
    GridMask,
    chamfer_distance,
    metric_to_signed_grid,
    ms_deform_attn,
    ms_deform_attn_pytorch,
    normalized_to_metric,
    set_ms_deform_attn_kernel,
    transform_points,
)
from navis.models.vidar.ops.geometry import bev_grid_2d


def _bilinear_zero_pad(img: torch.Tensor, x: float, y: float) -> torch.Tensor:
    """Reference sampling at normalized (x, y), align_corners=False, zero padding. img: [D, h, w]."""
    _, h, w = img.shape
    px, py = x * w - 0.5, y * h - 0.5
    x0, y0 = int(torch.floor(torch.tensor(px))), int(torch.floor(torch.tensor(py)))
    out = torch.zeros(img.shape[0])
    for xi, wx in ((x0, x0 + 1 - px), (x0 + 1, px - x0)):
        for yi, wy in ((y0, y0 + 1 - py), (y0 + 1, py - y0)):
            if 0 <= xi < w and 0 <= yi < h:
                out += img[:, yi, xi] * wx * wy
    return out


def test_ms_deform_attn_matches_reference() -> None:
    shapes = [(5, 7), (3, 4)]
    bs, heads, dim, lq, pts = 2, 2, 3, 4, 2
    value = torch.randn(bs, sum(h * w for h, w in shapes), heads, dim)
    loc = torch.rand(bs, lq, heads, len(shapes), pts, 2) * 1.2 - 0.1  # some outside
    weights = torch.rand(bs, lq, heads, len(shapes), pts)
    out = ms_deform_attn_pytorch(value, shapes, loc, weights)

    expected = torch.zeros(bs, lq, heads, dim)
    starts = [0, shapes[0][0] * shapes[0][1]]
    for b in range(bs):
        for q in range(lq):
            for hd in range(heads):
                for lvl, (h, w) in enumerate(shapes):
                    img = value[b, starts[lvl] : starts[lvl] + h * w, hd].T.reshape(dim, h, w)
                    for p in range(pts):
                        x, y = loc[b, q, hd, lvl, p].tolist()
                        expected[b, q, hd] += weights[b, q, hd, lvl, p] * _bilinear_zero_pad(
                            img, x, y
                        )
    torch.testing.assert_close(out, expected.view(bs, lq, heads * dim), atol=1e-5, rtol=1e-5)


def test_ms_deform_attn_kernel_can_be_swapped() -> None:
    calls = []

    def kernel(*args: object) -> torch.Tensor:
        calls.append(1)
        return ms_deform_attn_pytorch(*args)  # type: ignore[arg-type]

    value = torch.randn(1, 6, 1, 4)
    loc, weights = torch.rand(1, 3, 1, 1, 2, 2), torch.rand(1, 3, 1, 1, 2)
    try:
        set_ms_deform_attn_kernel(kernel)
        ms_deform_attn(value, [(2, 3)], loc, weights)
    finally:
        set_ms_deform_attn_kernel(None)
    assert calls == [1]


def test_bev_grid_metric_roundtrip() -> None:
    grid = bev_grid_2d(200, 200, 2)
    metric = normalized_to_metric(grid, NUSCENES_PC_RANGE)
    # cell centers of a 200x200 grid over [-51.2, 51.2] are 0.512 m apart
    assert torch.allclose(metric[0, 1, 0] - metric[0, 0, 0], torch.tensor(0.512), atol=1e-4)
    signed, valid = metric_to_signed_grid(metric, 200, 200, NUSCENES_PC_RANGE)
    torch.testing.assert_close((signed + 1) / 2, grid)
    assert valid[0, 201] and not valid[0, :, 0].all()  # outer ring sits on ViDAR's ignored border


def test_transform_points_uses_row_vector_convention() -> None:
    col = torch.eye(4)
    col[:3, 3] = torch.tensor([1.0, 2.0, 3.0])  # translate by (1, 2, 3)
    pts = torch.zeros(5, 3)
    torch.testing.assert_close(transform_points(pts, col.T), torch.tensor([[1.0, 2.0, 3.0]] * 5))


def test_chamfer_matches_brute_force() -> None:
    a, b = torch.randn(37, 3), torch.randn(53, 3)
    d = ((a[:, None] - b[None]) ** 2).sum(-1)
    src, dst = chamfer_distance(a, b, chunk_size=8)
    torch.testing.assert_close(src, d.min(1).values.mean(), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(dst, d.min(0).values.mean(), atol=1e-5, rtol=1e-5)


def test_grid_mask_only_in_training() -> None:
    mask = GridMask(prob=1.0)
    x = torch.ones(2, 3, 32, 48)
    assert torch.equal(mask.eval()(x), x)
    out = mask.train()(x)
    assert out.shape == x.shape and 0 < out.mean() < 1
