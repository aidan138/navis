"""Deformable attention modules used by the History Encoder (BEVFormer) and the Future Decoder.

Ports of ViDAR's ``TemporalSelfAttention``, ``SpatialCrossAttention`` + ``MSDeformableAttention3D``
(BEVFormer) and ``PredictionMSDeformableAttention`` (Future Decoder). All tensors are batch-first.
``spatial_shapes`` is a Python list of ``(h, w)`` per value level instead of a tensor + start index.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn

from navis.models.vidar.layers import xavier_init_
from navis.models.vidar.ops.ms_deform_attn import SpatialShapes, ms_deform_attn


def _grid_init_offsets(linear: nn.Linear, num_heads: int, num_levels: int, num_points: int) -> None:
    """Deformable-DETR init: zero weights, bias spreads each head's points along its own direction."""
    nn.init.zeros_(linear.weight)
    thetas = torch.arange(num_heads, dtype=torch.float32) * (2.0 * math.pi / num_heads)
    grid = torch.stack([thetas.cos(), thetas.sin()], -1)
    grid = (grid / grid.abs().max(-1, keepdim=True)[0]).view(num_heads, 1, 1, 2)
    grid = grid.repeat(1, num_levels, num_points, 1)
    for i in range(num_points):
        grid[:, :, i, :] *= i + 1
    with torch.no_grad():
        linear.bias.copy_(grid.view(-1))


def _offset_normalizer(spatial_shapes: SpatialShapes, ref: Tensor) -> Tensor:
    """``[num_levels, 2]`` of (w, h), to turn pixel offsets into normalized offsets."""
    return torch.tensor([[w, h] for h, w in spatial_shapes], dtype=ref.dtype, device=ref.device)


class DeformableAttention(nn.Module):
    """Multi-scale deformable attention with output projection and residual.

    ViDAR's ``PredictionMSDeformableAttention`` (Future Decoder self- and cross-attention).

    ``reference_points`` is ``[B, Lq, R, 2]`` in [0, 1]; ``R`` is either ``num_levels`` or 1 (broadcast
    over levels). Values of all levels are concatenated along dim 1 in ``spatial_shapes`` order.
    """

    def __init__(
        self,
        embed_dims: int = 256,
        num_heads: int = 8,
        num_levels: int = 1,
        num_points: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if embed_dims % num_heads:
            raise ValueError(f"embed_dims {embed_dims} not divisible by num_heads {num_heads}")
        self.embed_dims, self.num_heads = embed_dims, num_heads
        self.num_levels, self.num_points = num_levels, num_points
        self.sampling_offsets = nn.Linear(embed_dims, num_heads * num_levels * num_points * 2)
        self.attention_weights = nn.Linear(embed_dims, num_heads * num_levels * num_points)
        self.value_proj = nn.Linear(embed_dims, embed_dims)
        self.output_proj = nn.Linear(embed_dims, embed_dims)
        self.dropout = nn.Dropout(dropout)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        _grid_init_offsets(self.sampling_offsets, self.num_heads, self.num_levels, self.num_points)
        nn.init.zeros_(self.attention_weights.weight)
        nn.init.zeros_(self.attention_weights.bias)
        xavier_init_(self.value_proj)
        xavier_init_(self.output_proj)

    def forward(
        self,
        query: Tensor,
        reference_points: Tensor,
        spatial_shapes: SpatialShapes,
        value: Tensor | None = None,
        query_pos: Tensor | None = None,
    ) -> Tensor:
        value = query if value is None else value
        identity = query
        if query_pos is not None:
            query = query + query_pos
        bs, num_query, _ = query.shape
        num_value = value.shape[1]
        assert sum(h * w for h, w in spatial_shapes) == num_value

        v = self.value_proj(value).view(bs, num_value, self.num_heads, -1)
        offsets = self.sampling_offsets(query).view(
            bs, num_query, self.num_heads, self.num_levels, self.num_points, 2
        )
        weights = self.attention_weights(query).view(
            bs, num_query, self.num_heads, self.num_levels * self.num_points
        )
        weights = weights.softmax(-1).view(
            bs, num_query, self.num_heads, self.num_levels, self.num_points
        )
        normalizer = _offset_normalizer(spatial_shapes, reference_points)
        locations = (
            reference_points[:, :, None, :, None, :]
            + offsets / normalizer[None, None, None, :, None, :]
        )
        out = ms_deform_attn(v, spatial_shapes, locations, weights)
        return self.dropout(self.output_proj(out)) + identity


class TemporalSelfAttention(nn.Module):
    """BEVFormer temporal self-attention over ``[prev_bev, current]`` (``num_bev_queue=2``).

    Offsets and weights are predicted from ``cat(prev_bev, query + pos)``; each queue entry is
    sampled separately and the two results are averaged.

    Args (forward):
        query: ``[B, L, C]`` current BEV queries.
        value: ``[B, 2, L, C]``: (history, current) values. Without history the encoder passes
            ``(query, query)``, exactly like ViDAR's ``value=None`` path.
        reference_points: ``[B, 2, L, num_levels, 2]``: (ego-motion shifted, plain) BEV grid.
    """

    def __init__(
        self,
        embed_dims: int = 256,
        num_heads: int = 8,
        num_levels: int = 1,
        num_points: int = 4,
        num_bev_queue: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if embed_dims % num_heads:
            raise ValueError(f"embed_dims {embed_dims} not divisible by num_heads {num_heads}")
        self.embed_dims, self.num_heads = embed_dims, num_heads
        self.num_levels, self.num_points, self.num_bev_queue = num_levels, num_points, num_bev_queue
        q = num_bev_queue
        self.sampling_offsets = nn.Linear(
            embed_dims * q, q * num_heads * num_levels * num_points * 2
        )
        self.attention_weights = nn.Linear(embed_dims * q, q * num_heads * num_levels * num_points)
        self.value_proj = nn.Linear(embed_dims, embed_dims)
        self.output_proj = nn.Linear(embed_dims, embed_dims)
        self.dropout = nn.Dropout(dropout)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        _grid_init_offsets(
            self.sampling_offsets,
            self.num_heads,
            self.num_levels * self.num_bev_queue,
            self.num_points,
        )
        nn.init.zeros_(self.attention_weights.weight)
        nn.init.zeros_(self.attention_weights.bias)
        xavier_init_(self.value_proj)
        xavier_init_(self.output_proj)

    def forward(
        self,
        query: Tensor,
        value: Tensor,
        reference_points: Tensor,
        spatial_shapes: SpatialShapes,
        query_pos: Tensor | None = None,
    ) -> Tensor:
        identity = query
        if query_pos is not None:
            query = query + query_pos
        bs, num_query, _ = query.shape
        nq, heads, levels, points = (
            self.num_bev_queue,
            self.num_heads,
            self.num_levels,
            self.num_points,
        )
        num_value = value.shape[2]
        assert value.shape[1] == nq and sum(h * w for h, w in spatial_shapes) == num_value

        query = torch.cat([value[:, 0], query], -1)
        v = self.value_proj(value.flatten(0, 1)).view(bs * nq, num_value, heads, -1)

        offsets = self.sampling_offsets(query).view(bs, num_query, heads, nq, levels, points, 2)
        weights = self.attention_weights(query).view(bs, num_query, heads, nq, levels * points)
        weights = weights.softmax(-1).view(bs, num_query, heads, nq, levels, points)
        weights = weights.permute(0, 3, 1, 2, 4, 5).reshape(
            bs * nq, num_query, heads, levels, points
        )
        offsets = offsets.permute(0, 3, 1, 2, 4, 5, 6).reshape(
            bs * nq, num_query, heads, levels, points, 2
        )
        ref = reference_points.flatten(0, 1)  # [B*nq, L, levels, 2]
        normalizer = _offset_normalizer(spatial_shapes, ref)
        locations = ref[:, :, None, :, None, :] + offsets / normalizer[None, None, None, :, None, :]

        out = ms_deform_attn(v, spatial_shapes, locations, weights)  # [B*nq, L, C]
        out = out.view(bs, nq, num_query, -1).mean(1)
        return self.dropout(self.output_proj(out)) + identity


class MSDeformableAttention3D(nn.Module):
    """BEVFormer's per-camera deformable attention: each query has ``Z`` reference points (one per
    pillar height) and ``num_points`` samples split evenly across them. No output projection or
    residual (SpatialCrossAttention adds those)."""

    def __init__(
        self, embed_dims: int = 256, num_heads: int = 8, num_levels: int = 4, num_points: int = 8
    ) -> None:
        super().__init__()
        if embed_dims % num_heads:
            raise ValueError(f"embed_dims {embed_dims} not divisible by num_heads {num_heads}")
        self.embed_dims, self.num_heads = embed_dims, num_heads
        self.num_levels, self.num_points = num_levels, num_points
        self.sampling_offsets = nn.Linear(embed_dims, num_heads * num_levels * num_points * 2)
        self.attention_weights = nn.Linear(embed_dims, num_heads * num_levels * num_points)
        self.value_proj = nn.Linear(embed_dims, embed_dims)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        _grid_init_offsets(self.sampling_offsets, self.num_heads, self.num_levels, self.num_points)
        nn.init.zeros_(self.attention_weights.weight)
        nn.init.zeros_(self.attention_weights.bias)
        xavier_init_(self.value_proj)

    def forward(
        self, query: Tensor, value: Tensor, reference_points: Tensor, spatial_shapes: SpatialShapes
    ) -> Tensor:
        """``query [B', Lq, C]``, ``value [B', Lv, C]``, ``reference_points [B', Lq, Z, 2]``."""
        bs, num_query, _ = query.shape
        num_value = value.shape[1]
        heads, levels = self.num_heads, self.num_levels
        assert sum(h * w for h, w in spatial_shapes) == num_value

        v = self.value_proj(value).view(bs, num_value, heads, -1)
        offsets = self.sampling_offsets(query).view(
            bs, num_query, heads, levels, self.num_points, 2
        )
        weights = self.attention_weights(query).view(bs, num_query, heads, levels * self.num_points)
        weights = weights.softmax(-1).view(bs, num_query, heads, levels, self.num_points)

        num_z = reference_points.shape[2]
        normalizer = _offset_normalizer(spatial_shapes, reference_points)
        offsets = offsets / normalizer[None, None, None, :, None, :]
        offsets = offsets.view(bs, num_query, heads, levels, self.num_points // num_z, num_z, 2)
        locations = reference_points[:, :, None, None, None, :, :] + offsets
        locations = locations.view(bs, num_query, heads, levels, self.num_points, 2)
        return ms_deform_attn(v, spatial_shapes, locations, weights)


class SpatialCrossAttention(nn.Module):
    """BEVFormer spatial cross-attention: every BEV query attends to the cameras it projects into.

    Each camera only processes the queries visible to it (padded to the longest camera), results
    are averaged over the cameras that saw each query.

    Deviation from ViDAR: ViDAR selects each camera's queries from batch element 0's visibility
    mask; here it uses the union over the batch. Identical for batch size 1 (ViDAR's only setting).
    """

    def __init__(self, deformable_attention: MSDeformableAttention3D, dropout: float = 0.1) -> None:
        super().__init__()
        self.embed_dims = deformable_attention.embed_dims
        self.deformable_attention = deformable_attention
        self.output_proj = nn.Linear(self.embed_dims, self.embed_dims)
        self.dropout = nn.Dropout(dropout)
        xavier_init_(self.output_proj)

    def forward(
        self,
        query: Tensor,
        value: Tensor,
        reference_points_cam: Tensor,
        bev_mask: Tensor,
        spatial_shapes: SpatialShapes,
    ) -> Tensor:
        """
        Args:
            query: ``[B, L, C]``.
            value: ``[B, N, Lv, C]`` flattened multi-level image features per camera.
            reference_points_cam: ``[N, B, L, Z, 2]`` projections in normalized image coords.
            bev_mask: ``[N, B, L, Z]`` projection lands inside the image (and in front of it).
        """
        bs, _, dims = query.shape
        num_cams = value.shape[1]
        indexes = [m.any(-1).any(0).nonzero().squeeze(-1) for m in bev_mask]
        max_len = max(1, max(len(i) for i in indexes))

        queries, refs = [], []
        for cam, idx in enumerate(indexes):
            pad = max_len - len(idx)
            queries.append(nn.functional.pad(query[:, idx], (0, 0, 0, pad)))
            refs.append(nn.functional.pad(reference_points_cam[cam][:, idx], (0, 0, 0, 0, 0, pad)))
        q = torch.stack(queries, 1).view(bs * num_cams, max_len, dims)
        ref = torch.stack(refs, 1).view(bs * num_cams, max_len, *reference_points_cam.shape[3:])
        out = self.deformable_attention(q, value.flatten(0, 1), ref, spatial_shapes).view(
            bs, num_cams, max_len, dims
        )

        slots = torch.zeros_like(query)
        for cam, idx in enumerate(indexes):
            slots = slots.index_add(1, idx, out[:, cam, : len(idx)])
        count = bev_mask.any(-1).permute(1, 2, 0).sum(-1).clamp(min=1).to(slots.dtype)
        slots = self.output_proj(slots / count[..., None])
        return self.dropout(slots) + query
