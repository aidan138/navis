"""Ray casting through predicted occupancy volumes (paper Sec. 3.1 ``Projection``, Eq. 7).

Shared by the training loss (``ViDARHeadBase._get_grid_features`` / ``_custom_gumbel_softmax_distance``)
and inference (``ViDARHeadBase.get_point_cloud_prediction``).

Volumes are ``[Z, H, W]`` logits; points and origins are in continuous voxel units (see
:func:`navis.models.vidar.ops.metric_to_voxel`).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor

from navis.models.vidar.ops.geometry import PointCloudRange, metric_to_voxel, transform_points


@dataclass
class RaySamples:
    """Logits sampled along rays from an origin through target points.

    logits: ``[R, S]`` (``-inf`` outside the volume). lengths: ``[R, S]`` distance from the origin.
    keep: ``[P]`` which targets produced a ray (``R = keep.sum()``).
    """

    logits: Tensor
    lengths: Tensor
    keep: Tensor


def sample_rays(
    volume: Tensor,
    origin: Tensor,
    targets: Tensor,
    num_steps: int,
    step: float,
    *,
    include_target: bool,
    drop_outside_targets: bool,
) -> RaySamples:
    """Sample ``num_steps`` waypoints (spacing ``step`` voxels) from ``origin`` towards each target.

    With ``include_target`` the target point itself is sample 0 (the positive in Eq. 7).
    ``drop_outside_targets`` removes rays whose target lies outside the volume.
    """
    depth, height, width = volume.shape
    dists = (torch.arange(num_steps, device=volume.device, dtype=volume.dtype) + 0.5) * step
    dirs = torch.nan_to_num((targets - origin) / (targets - origin).norm(dim=-1, keepdim=True))
    grid = origin.view(1, 1, 3) + dirs[:, None, :] * dists.view(1, -1, 1)  # P, G, 3
    if include_target:
        grid = torch.cat([targets[:, None], grid], 1)
    lengths = (grid - origin.view(1, 1, 3)).norm(dim=-1)
    grid = grid / grid.new_tensor([width, height, depth]) * 2 - 1
    outside = ((grid <= -1.0) | (grid >= 1.0)).any(-1)
    keep = torch.ones(grid.shape[0], dtype=torch.bool, device=grid.device)
    if drop_outside_targets:
        keep = ((grid[:, 0] > -1.0) & (grid[:, 0] < 1.0)).all(-1)
        grid, lengths, outside = grid[keep], lengths[keep], outside[keep]
    sampled = F.grid_sample(volume[None, None], grid[None, None], align_corners=False)[0, 0, 0]
    return RaySamples(sampled.masked_fill(outside, float("-inf")), lengths, keep)


def gumbel_softmax_distance(logits: Tensor, lengths: Tensor) -> Tensor:
    """Differentiable ray depth: sample a stopping waypoint with hard Gumbel-softmax, then pass the
    gradient through the probability mass beyond it (ViDAR ``_custom_gumbel_softmax_distance``)."""
    hard = F.gumbel_softmax(logits, hard=True)
    dist = (hard * lengths).sum(-1).detach()
    shifted = logits - logits.max(-1, keepdim=True).values
    exp = shifted.exp()
    prob_next = (exp * (lengths > dist[..., None]).to(exp.dtype)).sum(-1) / exp.sum(-1)
    prob_next = 1 - prob_next.detach() + prob_next
    return prob_next * dist


def gather_frame_points(
    points: Sequence[Tensor],
    src_frames: Sequence[int],
    tgt_frames: Sequence[int],
    cur2ref: Tensor,
    ref2cur: Tensor,
) -> tuple[list[Tensor], Tensor]:
    """Express the LiDAR points of each ``src_frames[v]`` in the coordinates of ``tgt_frames[v]``.

    Args:
        points: per sample ``[P, D]``; columns ``:3`` are xyz, the last column the frame index.
        cur2ref / ref2cur: ``[B, T, 4, 4]`` row-vector transforms to/from the reference frame.

    Returns:
        per sample ``[P', 4]`` (xyz, v) and the source sensor origins ``[B, V, 3]``.
    """
    num_total = cur2ref.shape[1]
    out, origins = [], []
    for b, pts in enumerate(points):
        frame_idx = pts[:, -1].round().long()
        chunks, sample_origins = [], []
        for v, (src, tgt) in enumerate(zip(src_frames, tgt_frames, strict=True)):
            if src >= num_total or tgt >= num_total:
                sample_origins.append(pts.new_zeros(3))
                continue
            src_to_tgt = cur2ref[b, src] @ ref2cur[b, tgt]
            sel = pts[frame_idx == src]
            xyz = transform_points(sel[:, :3], src_to_tgt)
            chunks.append(torch.cat([xyz, xyz.new_full((len(xyz), 1), float(v))], 1))
            sample_origins.append(src_to_tgt[3, :3])
        out.append(torch.cat(chunks) if chunks else pts.new_zeros((0, 4)))
        origins.append(torch.stack(sample_origins))
    return out, torch.stack(origins)


def decode_point_clouds(
    volumes: Tensor,
    points: Sequence[Tensor],
    origins: Tensor,
    pc_range: PointCloudRange,
    num_steps: int,
    step: float,
) -> tuple[list[list[Tensor]], list[list[Tensor]]]:
    """Render predicted point clouds along the ground-truth LiDAR rays (ViDAR inference).

    Each ray stops at the waypoint with the highest occupancy logit.

    Args:
        volumes: ``[B, V, Z, H, W]`` occupancy logits. points: per sample ``[P, 4]`` (xyz, v).
        origins: ``[B, V, 3]`` sensor origins in metric coordinates.

    Returns:
        ``(pred, gt)``: per sample, per frame ``[P_v, 3]`` metric point clouds on the same rays.
    """
    bs, num_frames, depth, height, width = volumes.shape
    voxel_size = (pc_range[3] - pc_range[0]) / width
    preds: list[list[Tensor]] = []
    gts: list[list[Tensor]] = []
    for b in range(bs):
        pts = points[b]
        frame_idx = pts[:, -1].round().long()
        pred_b, gt_b = [], []
        for v in range(num_frames):
            gt = pts[frame_idx == v, :3]
            origin = origins[b, v]
            gt_vox = metric_to_voxel(gt, height, width, depth, pc_range)
            origin_vox = metric_to_voxel(origin[None], height, width, depth, pc_range)[0]
            gt_dist = (gt_vox - origin_vox).norm(dim=-1) * voxel_size
            pred_dist = torch.zeros_like(gt_dist)
            if len(gt):
                rays = sample_rays(
                    volumes[b, v],
                    origin_vox,
                    gt_vox,
                    num_steps,
                    step,
                    include_target=False,
                    drop_outside_targets=False,
                )
                # ViDAR masks exact zeros (zero-padded samples outside the volume).
                logits = rays.logits.masked_fill(rays.logits == 0, float("-inf"))
                best = logits.argmax(1)
                pred_dist = rays.lengths.gather(1, best[:, None])[:, 0] * voxel_size
            valid = gt_dist > 0
            dirs = gt[valid] - origin
            dirs = dirs / dirs.norm(dim=-1, keepdim=True)
            pred_b.append(origin + dirs * pred_dist[valid, None])
            gt_b.append(origin + dirs * gt_dist[valid, None])
        preds.append(pred_b)
        gts.append(gt_b)
    return preds, gts
