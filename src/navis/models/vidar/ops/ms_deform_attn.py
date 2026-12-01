"""Multi-scale deformable attention sampling (Deformable DETR), pure PyTorch.

Port of ``mmcv.ops.multi_scale_deform_attn.multi_scale_deformable_attn_pytorch``. ViDAR uses mmcv's
CUDA kernel on GPU; this implementation computes the same values with ``F.grid_sample`` and needs no
compiled extension, at the cost of speed and memory. A faster kernel can be swapped in globally with
:func:`set_ms_deform_attn_kernel` without touching any module.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import torch
import torch.nn.functional as F
from torch import Tensor

SpatialShapes = Sequence[tuple[int, int]]
MSDeformAttnKernel = Callable[[Tensor, SpatialShapes, Tensor, Tensor], Tensor]


def ms_deform_attn_pytorch(
    value: Tensor,
    spatial_shapes: SpatialShapes,
    sampling_locations: Tensor,
    attention_weights: Tensor,
) -> Tensor:
    """Bilinearly sample ``value`` at ``sampling_locations`` and mix with ``attention_weights``.

    Args:
        value: ``[B, sum(h*w), num_heads, head_dim]``, levels concatenated along dim 1.
        spatial_shapes: ``(h, w)`` of each level.
        sampling_locations: ``[B, Lq, num_heads, num_levels, num_points, 2]``, (x, y) in [0, 1].
        attention_weights: ``[B, Lq, num_heads, num_levels, num_points]``.

    Returns:
        ``[B, Lq, num_heads * head_dim]``.
    """
    bs, _, num_heads, head_dim = value.shape
    _, num_queries, _, num_levels, num_points, _ = sampling_locations.shape
    value_list = value.split([h * w for h, w in spatial_shapes], dim=1)
    sampling_grids = 2 * sampling_locations - 1
    sampled = []
    for level, (h, w) in enumerate(spatial_shapes):
        # [B, h*w, heads, D] -> [B*heads, D, h, w]
        value_l = (
            value_list[level].flatten(2).transpose(1, 2).reshape(bs * num_heads, head_dim, h, w)
        )
        # [B, Lq, heads, P, 2] -> [B*heads, Lq, P, 2]
        grid_l = sampling_grids[:, :, :, level].transpose(1, 2).flatten(0, 1)
        sampled.append(
            F.grid_sample(
                value_l, grid_l, mode="bilinear", padding_mode="zeros", align_corners=False
            )
        )  # [B*heads, D, Lq, P]
    weights = attention_weights.transpose(1, 2).reshape(
        bs * num_heads, 1, num_queries, num_levels * num_points
    )
    out = (torch.stack(sampled, dim=-2).flatten(-2) * weights).sum(-1)
    return out.view(bs, num_heads * head_dim, num_queries).transpose(1, 2).contiguous()


_kernel: MSDeformAttnKernel = ms_deform_attn_pytorch


def set_ms_deform_attn_kernel(kernel: MSDeformAttnKernel | None) -> None:
    """Replace the sampling kernel used by every deformable attention module (``None`` resets)."""
    global _kernel
    _kernel = kernel if kernel is not None else ms_deform_attn_pytorch


def ms_deform_attn(
    value: Tensor,
    spatial_shapes: SpatialShapes,
    sampling_locations: Tensor,
    attention_weights: Tensor,
) -> Tensor:
    """Dispatch to the active kernel (see :func:`set_ms_deform_attn_kernel`)."""
    return _kernel(value, spatial_shapes, sampling_locations, attention_weights)
