"""Latent Rendering operator (paper Sec. 3.2, Eq. 3/5/6, Fig. 4).

Port of ``ray_operations/latent_rendering.py``. For every BEV cell it:
  1. predicts ``pred_height`` occupancy logits (one per "group", Fig. 4 multi-group rendering),
  2. marches the ray from the ego origin to the cell and computes the conditional probability that the
     ray terminates in this cell (Eq. 3),
  3. gathers a ray-wise feature as the probability-weighted sum of features along the ray (Eq. 5),
     through a low-rank bottleneck (``lora_a``/``lora_b``),
  4. returns the ray feature scaled by the cell's own conditional probability, per group (Eq. 6).

Note this *replaces* the BEV features (no residual), exactly as in ViDAR; the following FFN adds one.
"""

from __future__ import annotations

from typing import Literal

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from navis.models.vidar.layers import FFN
from navis.models.vidar.ops.geometry import bev_grid_2d

Activation = Literal["sigmoid", "exp"]


class LatentRendering(nn.Module):
    """
    Args:
        embed_dims: BEV feature channels.
        pred_height: number of rendering groups (paper: 16 groups of 16 channels).
        num_pred_fcs: hidden Linear-LN-ReLU blocks before the occupancy logits (ViDAR: 0).
        grid_num: waypoints sampled per ray.
        grid_step: waypoint spacing in BEV cells.
        reduction: channel reduction of the low-rank ray-feature bottleneck.
        act: ``'sigmoid'`` (ViDAR) or ``'exp'`` (1 - exp(-relu(x))) occupancy activation.
    """

    def __init__(
        self,
        embed_dims: int = 256,
        pred_height: int = 16,
        num_pred_fcs: int = 0,
        grid_num: int = 256,
        grid_step: float = 1.0,
        reduction: int = 16,
        act: Activation = "sigmoid",
    ) -> None:
        super().__init__()
        if (embed_dims // reduction) % pred_height:
            raise ValueError(
                f"embed_dims // reduction ({embed_dims // reduction}) must be divisible by "
                f"pred_height ({pred_height})"
            )
        self.embed_dims, self.pred_height = embed_dims, pred_height
        self.grid_num, self.grid_step, self.act = grid_num, grid_step, act

        head: list[nn.Module] = []
        for _ in range(num_pred_fcs):
            head += [nn.Linear(embed_dims, embed_dims), nn.LayerNorm(embed_dims), nn.ReLU(True)]
        head.append(nn.Linear(embed_dims, pred_height))
        self.unsup_raymarching_head = nn.Sequential(*head)
        self.lora_a = nn.Linear(embed_dims, embed_dims // reduction)
        self.lora_b = nn.Linear(embed_dims // reduction, embed_dims)

    def _activate(self, x: Tensor) -> Tensor:
        if self.act == "sigmoid":
            return torch.sigmoid(x)
        return 1 - torch.exp(-F.relu(x))

    def forward(self, embed: Tensor, eps: float = 1e-3) -> Tensor:
        """``embed``: ``[B, H, W, C]`` -> ``[B, H, W, C]``."""
        bs, bev_h, bev_w, _ = embed.shape
        num_cells = bev_h * bev_w

        # 1. per-group occupancy logits.
        occ_pred = self.unsup_raymarching_head(embed).permute(0, 3, 1, 2).contiguous()  # B,Z,H,W

        # 2. waypoints from the BEV center (ego) towards every cell, in [0, 1].
        grids = bev_grid_2d(bev_h, bev_w, bs, device=embed.device, dtype=embed.dtype)
        grids_r = grids - 0.5
        dirs = torch.nan_to_num(grids_r / grids_r.norm(dim=-1, keepdim=True))
        step = self.grid_step / (min(bev_h, bev_w) // 2)
        dists = (torch.arange(self.grid_num, device=embed.device, dtype=embed.dtype) + 0.5) * step
        waypoints = 0.5 + dirs.view(bs, -1, 1, 2) * dists.view(1, 1, -1, 1)  # B, HW, G, 2
        path = torch.cat([waypoints, grids.view(bs, num_cells, 1, 2)], 2) * 2 - 1  # [-1, 1]
        path_prob = F.grid_sample(occ_pred, path, align_corners=False).permute(0, 2, 3, 1)

        # 3. Eq. (3): P(ray stops at the cell) = prod(1 - p_prior) * p_cell. Waypoints beyond the
        #    cell itself are ignored.
        path_len = path.norm(dim=-1, keepdim=True)  # B, HW, G+1, 1
        before_cell = path_len < path_len[..., -1:, :]
        path_prob = self._activate(path_prob)
        prior_free = torch.cumprod(1 - path_prob * before_cell, dim=2)
        cell_prob = (prior_free[..., -1, :] * path_prob[..., -1, :]).view(
            bs, bev_h, bev_w, self.pred_height
        )

        # 4. Eq. (5): ray feature = sum_k p_k F_k over waypoints inside the BEV.
        path = path[..., :-1, :].contiguous()
        low_rank = self.lora_a(embed).permute(0, 3, 1, 2).contiguous()  # B, C/r, H, W
        path_feat = F.grid_sample(low_rank, path, align_corners=False)  # B, C/r, HW, G
        boundary = torch.minimum(1 / dirs[..., 0:1].abs(), 1 / dirs[..., 1:2].abs())  # B, HW, 1
        inside = path_len[..., :-1, :] < boundary.view(bs, -1, 1, 1)
        path_weight = F.grid_sample(
            cell_prob.permute(0, 3, 1, 2).contiguous(), path, align_corners=False
        )  # B, Z, HW, G
        path_weight = path_weight * inside.view(bs, 1, num_cells, self.grid_num)
        path_weight = path_weight / (path_weight.sum(-1, keepdim=True) + eps)
        ray_feat = path_feat.view(
            bs, self.pred_height, -1, num_cells, self.grid_num
        ) * path_weight.view(bs, self.pred_height, 1, num_cells, self.grid_num)
        ray_feat = ray_feat.view(bs, -1, num_cells, self.grid_num).sum(-1)  # B, C/r, HW
        ray_feat = self.lora_b(ray_feat.permute(0, 2, 1)).view(bs, bev_h, bev_w, self.embed_dims)

        # 5. Eq. (6): scale each group's channels by the cell's conditional probability.
        out = ray_feat.view(bs, bev_h, bev_w, self.pred_height, -1) * cell_prob[..., None]
        return out.view(bs, bev_h, bev_w, self.embed_dims)


class LatentRenderBlock(nn.Module):
    """``latent_render -> ffn (residual) -> norm``: the tail of ViDAR's ``BEVFormerLayerV2`` as a
    standalone block, for encoders without transformer layers (e.g. Simple-BEV)."""

    def __init__(
        self, latent_render: LatentRendering, feedforward_channels: int, ffn_dropout: float = 0.1
    ) -> None:
        super().__init__()
        dims = latent_render.embed_dims
        self.latent_render = latent_render
        self.ffn = FFN(dims, feedforward_channels, ffn_dropout)
        self.norm = nn.LayerNorm(dims)

    def forward(self, bev: Tensor) -> Tensor:
        """``[B, H, W, C]`` -> ``[B, H, W, C]``."""
        return self.norm(self.ffn(self.latent_render(bev)))
