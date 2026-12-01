"""Future Decoder (paper Sec. 3.3, Fig. 5).

Ports ViDAR's ``ViDARHeadTemplate._get_next_bev_features`` (future BEV queries + ego-motion MLP +
previous-frame embedding), ``PredictionTransformer``, ``PredictionDecoder`` and
``PredictionTransformerLayer``, plus the detector's ``_align_bev_coordnates``.

Given the BEV features of the last ``F`` frames and the ego motion to the next frame, it predicts the
next frame's BEV features. ViDAR rolls it out auto-regressively (see ``ViDAR.rollout_future``).
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import Tensor, nn

from navis.models.vidar.attention import DeformableAttention
from navis.models.vidar.latent_rendering import LatentRendering
from navis.models.vidar.layers import FFN, LearnedPositionalEncoding
from navis.models.vidar.ops.geometry import (
    PointCloudRange,
    bev_grid_2d,
    metric_to_signed_grid,
    normalized_to_metric,
)


class FutureDecoderLayer(nn.Module):
    """``deformable self-attn -> norm -> temporal cross-attn -> norm -> [latent_render] -> ffn -> norm``.

    The cross-attention samples the previous BEV maps at each future query's location expressed in
    the previous frames' coordinates (``ref_points``), compensating ego motion.
    """

    def __init__(
        self,
        self_attn: DeformableAttention,
        cross_attn: DeformableAttention,
        feedforward_channels: int,
        ffn_dropout: float = 0.1,
        latent_render: LatentRendering | None = None,
    ) -> None:
        super().__init__()
        dims = self_attn.embed_dims
        self.self_attn = self_attn
        self.cross_attn = cross_attn
        self.latent_render = latent_render
        self.norm1 = nn.LayerNorm(dims)
        self.norm2 = nn.LayerNorm(dims)
        self.ffn = FFN(dims, feedforward_channels, ffn_dropout)
        self.norm3 = nn.LayerNorm(dims)

    def forward(
        self,
        query: Tensor,
        prev_feats: Tensor,
        *,
        bev_pos: Tensor,
        tgt_points: Tensor,
        ref_points: Tensor,
        bev_hw: tuple[int, int],
    ) -> Tensor:
        """
        Args:
            query, bev_pos: ``[B, L, C]``. prev_feats: ``[B, F, L, C]``.
            tgt_points: ``[B, L, 2]`` query positions in the target frame, [0, 1].
            ref_points: ``[B, L, F, 2]`` the same positions in each previous frame, [0, 1].
        """
        bs, num_frames, num_cells, dims = prev_feats.shape
        assert num_cells == bev_hw[0] * bev_hw[1]
        if self.cross_attn.num_levels != num_frames:
            raise ValueError(
                f"cross-attention built for {self.cross_attn.num_levels} previous frames, "
                f"got {num_frames}"
            )
        query = self.self_attn(query, tgt_points[:, :, None], [bev_hw], query_pos=bev_pos)
        query = self.norm1(query)
        query = self.cross_attn(
            query,
            ref_points,
            [bev_hw] * num_frames,
            value=prev_feats.reshape(bs, num_frames * num_cells, dims),
            query_pos=bev_pos,
        )
        query = self.norm2(query)
        if self.latent_render is not None:
            query = self.latent_render(query.view(bs, *bev_hw, dims)).view(bs, num_cells, dims)
        return self.norm3(self.ffn(query))


class FuturePredictor(nn.Module):
    """Predicts the next BEV map from the previous ones and the next ego motion.

    Returns the output of every decoder layer, ``[num_layers, B, L, C]`` (each gets its own
    occupancy head for auxiliary supervision).

    Args:
        can_bus_dims: CAN bus entries describing the next ego motion (ViDAR: x, y, z, yaw).
    """

    def __init__(
        self,
        layers: Sequence[FutureDecoderLayer],
        embed_dims: int,
        bev_hw: tuple[int, int],
        can_bus_dims: Sequence[int] = (0, 1, 2, 17),
        can_bus_norm: bool = True,
    ) -> None:
        super().__init__()
        self.embed_dims, self.bev_hw = embed_dims, bev_hw
        self.can_bus_dims = list(can_bus_dims)
        self.layers = nn.ModuleList(layers)
        self.bev_embedding = nn.Embedding(bev_hw[0] * bev_hw[1], embed_dims)
        self.positional_encoding = LearnedPositionalEncoding(embed_dims // 2, bev_hw[0], bev_hw[1])
        self.prev_frame_embedding = nn.Parameter(torch.empty(1, embed_dims))
        self.can_bus_mlp = nn.Sequential(
            nn.Linear(len(self.can_bus_dims), embed_dims // 2),
            nn.ReLU(inplace=True),
            nn.Linear(embed_dims // 2, embed_dims),
            nn.ReLU(inplace=True),
        )
        if can_bus_norm:
            self.can_bus_mlp.add_module("norm", nn.LayerNorm(embed_dims))
        self.reset_parameters()

    @property
    def num_layers(self) -> int:
        return len(self.layers)

    def reset_parameters(self) -> None:
        """``PredictionTransformer.init_weights`` re-initializes *every* matrix of the decoder with
        xavier, including the deformable attentions' offset/weight projections (they are not in its
        special-case list). Reproduced as is."""
        for p in self.layers.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
        nn.init.normal_(self.prev_frame_embedding)

    def forward(
        self,
        prev_feats: Tensor,
        ego_motion: Tensor,
        tgt_points: Tensor,
        ref_points: Tensor,
    ) -> Tensor:
        """
        Args:
            prev_feats: ``[B, F, L, C]`` previous BEV maps (aligned via ``ref_points``).
            ego_motion: ``[B, 18]`` CAN bus of the target frame relative to the last one.
            tgt_points: ``[B, L, 2]``. ref_points: ``[B, L, F, 2]``.
        """
        bs, _, num_cells, dims = prev_feats.shape
        dtype = prev_feats.dtype
        bev_h, bev_w = self.bev_hw
        assert num_cells == bev_h * bev_w == tgt_points.shape[1] and dims == self.embed_dims
        bev_pos = self.positional_encoding(bs, bev_h, bev_w).to(dtype).flatten(2).transpose(1, 2)
        motion = self.can_bus_mlp(ego_motion[:, self.can_bus_dims].to(dtype))
        query = self.bev_embedding.weight.to(dtype)[None] + motion[:, None]
        prev = prev_feats + self.prev_frame_embedding[None, :, None, :]

        outputs = []
        for layer in self.layers:
            query = layer(
                query,
                prev,
                bev_pos=bev_pos,
                tgt_points=tgt_points,
                ref_points=ref_points,
                bev_hw=self.bev_hw,
            )
            outputs.append(query)
        return torch.stack(outputs)


def align_bev_queries(
    future2ref: Tensor,
    ref_to_history: Tensor,
    bev_hw: tuple[int, int],
    pc_range: PointCloudRange,
) -> tuple[Tensor, Tensor]:
    """Locate the target frame's BEV cells in every previous frame (ViDAR ``_align_bev_coordnates``).

    Args:
        future2ref: ``[B, 4, 4]`` target frame -> reference (current) frame, row-vector.
        ref_to_history: ``[B, F, 4, 4]`` reference frame -> each previous frame, row-vector.

    Returns:
        ``tgt_grids [B, L, 2]`` and ``aligned_grids [B, L, F, 2]``, both normalized to [0, 1].
    """
    bs, num_frames = ref_to_history.shape[:2]
    bev_h, bev_w = bev_hw
    future_to_history = future2ref[:, None] @ ref_to_history  # B, F, 4, 4
    grids = bev_grid_2d(
        bev_h, bev_w, bs * num_frames, device=future2ref.device, dtype=future2ref.dtype
    ).view(bs, num_frames, -1, 2)
    coords = normalized_to_metric(grids, pc_range)
    # ViDAR appends (1, 1): the cell is placed at z = 1 m before transforming.
    coords = torch.cat([coords, torch.ones_like(coords)], -1) @ future_to_history
    aligned, _ = metric_to_signed_grid(coords[..., :2], bev_h, bev_w, pc_range)
    aligned = ((aligned + 1) / 2).permute(0, 2, 1, 3).contiguous()
    return grids[:, -1].contiguous(), aligned
