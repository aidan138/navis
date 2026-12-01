"""BEV grid and coordinate helpers (port of ViDAR ``e2e_predictor_utils`` + encoder grid code).

Conventions (same as ViDAR):
  * Normalized BEV grids are (x, y) in [0, 1], x along BEV width, y along BEV height.
  * "Voxel" coordinates are continuous cell units: x in [0, bev_w], y in [0, bev_h], z in [0, Z].
  * 4x4 frame transforms are **row-vector** matrices as produced by the ViDAR dataset:
    ``p_dst = [x, y, z, 1] @ T``.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import Tensor

PointCloudRange = Sequence[float]  # (x_min, y_min, z_min, x_max, y_max, z_max)


def bev_grid_2d(
    h: int,
    w: int,
    bs: int = 1,
    *,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
    offset: float = 0.5,
) -> Tensor:
    """Cell centers of an ``h x w`` BEV grid, normalized to [0, 1]. Returns ``[bs, h*w, 2]`` (x, y)."""
    ys = torch.linspace(offset, h - (1 - offset), h, dtype=dtype, device=device) / h
    xs = torch.linspace(offset, w - (1 - offset), w, dtype=dtype, device=device) / w
    ref_y, ref_x = torch.meshgrid(ys, xs, indexing="ij")
    grid = torch.stack((ref_x.reshape(-1), ref_y.reshape(-1)), -1)
    return grid[None].repeat(bs, 1, 1)


def bev_grid_3d(
    h: int,
    w: int,
    z_extent: float,
    num_z: int,
    bs: int = 1,
    *,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> Tensor:
    """``num_z`` points per BEV pillar, normalized to [0, 1]. Returns ``[bs, num_z, h*w, 3]`` (x, y, z).

    ``z_extent`` is the pillar height in the same units as the sample positions; BEVFormer passes the
    metric height (8 m) with 4 samples, ViDAR's dense loss passes ``Z`` voxels with ``Z`` samples.
    """
    zs = torch.linspace(0.5, z_extent - 0.5, num_z, dtype=dtype, device=device) / z_extent
    xs = torch.linspace(0.5, w - 0.5, w, dtype=dtype, device=device) / w
    ys = torch.linspace(0.5, h - 0.5, h, dtype=dtype, device=device) / h
    grid = torch.stack(
        (
            xs.view(1, 1, w).expand(num_z, h, w),
            ys.view(1, h, 1).expand(num_z, h, w),
            zs.view(num_z, 1, 1).expand(num_z, h, w),
        ),
        -1,
    )
    return grid.flatten(1, 2)[None].repeat(bs, 1, 1, 1)


def normalized_to_metric(grids: Tensor, pc_range: PointCloudRange) -> Tensor:
    """Map normalized (x, y[, z]) in [0, 1] to metric LiDAR coordinates."""
    out = grids.clone()
    for i in range(grids.shape[-1]):
        out[..., i] = grids[..., i] * (pc_range[i + 3] - pc_range[i]) + pc_range[i]
    return out


def metric_to_signed_grid(
    coords: Tensor, bev_h: int, bev_w: int, pc_range: PointCloudRange
) -> tuple[Tensor, Tensor]:
    """Map metric (x, y) to [-1, 1] grid coordinates; also return the "inside, off-border" mask."""
    grids = coords.clone()
    grids[..., 0] = (coords[..., 0] - pc_range[0]) / (pc_range[3] - pc_range[0])
    grids[..., 1] = (coords[..., 1] - pc_range[1]) / (pc_range[4] - pc_range[1])
    grids = grids * 2 - 1.0
    x_min, x_max = 0.5 / bev_w * 2 - 1, (bev_w - 0.5) / bev_w * 2 - 1
    y_min, y_max = 0.5 / bev_h * 2 - 1, (bev_h - 0.5) / bev_h * 2 - 1
    valid = (
        (grids[..., 0:1] > x_min)
        & (grids[..., 0:1] < x_max)
        & (grids[..., 1:2] > y_min)
        & (grids[..., 1:2] < y_max)
    )
    return grids, valid


def metric_to_voxel(
    coords: Tensor, bev_h: int, bev_w: int, num_z: int, pc_range: PointCloudRange
) -> Tensor:
    """Map metric (x, y, z) to continuous voxel units of a ``[num_z, bev_h, bev_w]`` volume."""
    grids = coords.clone()
    grids[..., 0] = (coords[..., 0] - pc_range[0]) / (pc_range[3] - pc_range[0]) * bev_w
    grids[..., 1] = (coords[..., 1] - pc_range[1]) / (pc_range[4] - pc_range[1]) * bev_h
    grids[..., 2] = (coords[..., 2] - pc_range[2]) / (pc_range[5] - pc_range[2]) * num_z
    return grids


def inside_mask(points: Tensor, pc_range: PointCloudRange) -> Tensor:
    """Mask of points (``[..., 3]``) inside the closed point cloud range."""
    return (
        (pc_range[0] <= points[..., 0])
        & (points[..., 0] <= pc_range[3])
        & (pc_range[1] <= points[..., 1])
        & (points[..., 1] <= pc_range[4])
        & (pc_range[2] <= points[..., 2])
        & (points[..., 2] <= pc_range[5])
    )


def transform_points(points: Tensor, transform: Tensor) -> Tensor:
    """Apply a row-vector 4x4 ``transform`` to ``points[..., :3]``. Returns ``[..., 3]``."""
    homo = torch.cat([points[..., :3], torch.ones_like(points[..., :1])], -1)
    return (homo @ transform)[..., :3]
