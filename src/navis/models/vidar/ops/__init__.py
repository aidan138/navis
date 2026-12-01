"""Operators ViDAR got from mmcv / mmdet3d / chamferdist, re-implemented in plain PyTorch."""

from navis.models.vidar.ops.chamfer import chamfer_distance, chamfer_distance_metric
from navis.models.vidar.ops.geometry import (
    bev_grid_2d,
    bev_grid_3d,
    inside_mask,
    metric_to_signed_grid,
    metric_to_voxel,
    normalized_to_metric,
    transform_points,
)
from navis.models.vidar.ops.grid_mask import GridMask
from navis.models.vidar.ops.ms_deform_attn import (
    ms_deform_attn,
    ms_deform_attn_pytorch,
    set_ms_deform_attn_kernel,
)

__all__ = [
    "GridMask",
    "bev_grid_2d",
    "bev_grid_3d",
    "chamfer_distance",
    "chamfer_distance_metric",
    "inside_mask",
    "metric_to_signed_grid",
    "metric_to_voxel",
    "ms_deform_attn",
    "ms_deform_attn_pytorch",
    "normalized_to_metric",
    "set_ms_deform_attn_kernel",
    "transform_points",
]
