"""Chamfer distance without compiled extensions.

Replaces ``mmdet3d.models.losses.chamfer_distance`` (training loss) and the ``chamferdist`` package
(evaluation metric) used by ViDAR. Both use squared L2 nearest-neighbour distances. Computed in
chunks so the ``[N, M]`` distance matrix never has to fit in memory at once.
"""

from __future__ import annotations

import torch
from torch import Tensor

from navis.models.vidar.ops.geometry import PointCloudRange, inside_mask


def _sq_dists(a: Tensor, b: Tensor) -> Tensor:
    return (
        (a * a).sum(-1, keepdim=True) + (b * b).sum(-1)[None, :] - 2.0 * a @ b.transpose(0, 1)
    ).clamp_min(0.0)


def chamfer_distance(src: Tensor, dst: Tensor, chunk_size: int = 2048) -> tuple[Tensor, Tensor]:
    """Mean squared nearest-neighbour distance in both directions.

    Args:
        src: ``[N, 3]`` points. dst: ``[M, 3]`` points.

    Returns:
        ``(mean_n min_m |src_n - dst_m|^2, mean_m min_n |src_n - dst_m|^2)``, matching
        ``mmdet3d.chamfer_distance(src[None], dst[None], criterion_mode='l2', reduction='mean')``.
    """
    src_min = []
    dst_min = torch.full((dst.shape[0],), float("inf"), dtype=src.dtype, device=src.device)
    for start in range(0, src.shape[0], chunk_size):
        d = _sq_dists(src[start : start + chunk_size], dst)
        src_min.append(d.min(dim=1).values)
        dst_min = torch.minimum(dst_min, d.min(dim=0).values)
    return torch.cat(src_min).mean(), dst_min.mean()


def chamfer_distance_metric(
    pred: Tensor, gt: Tensor, pc_range: PointCloudRange | None = None
) -> Tensor:
    """ViDAR's evaluation Chamfer Distance (``compute_chamfer_distance[_inner]``): mean of both directions.

    With ``pc_range`` only points inside the range are compared (the paper's ``[-51.2, 51.2]`` setting).
    """
    if pc_range is not None:
        pred = pred[inside_mask(pred, pc_range)]
        gt = gt[inside_mask(gt, pc_range)]
        if pred.shape[0] == 0 or gt.shape[0] == 0:
            return pred.new_zeros(())
    src, dst = chamfer_distance(pred, gt)
    return (src + dst) / 2.0
