"""History Encoder (paper Sec. 3.1 (a)): BEVFormer encoder with Latent Rendering.

Ports ViDAR's ``ViDARBEVFormerHead`` (BEV queries + positional encoding, ``only_bev=True``),
``PerceptionTransformer.get_bev_features`` (ego-motion alignment, CAN bus, camera/level embeddings),
``CustomBEVFormerEncoder`` (reference points, camera projection) and ``BEVFormerLayerV2``.

One call encodes one timestep given the previous BEV; the recurrence over the history queue lives in
:class:`navis.models.vidar.model.ViDAR`.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import Tensor, nn
from torchvision.transforms.functional import rotate

from navis.models.vidar.attention import (
    MSDeformableAttention3D,
    SpatialCrossAttention,
    TemporalSelfAttention,
)
from navis.models.vidar.latent_rendering import LatentRendering
from navis.models.vidar.layers import FFN, LearnedPositionalEncoding
from navis.models.vidar.ops.geometry import PointCloudRange, bev_grid_2d, bev_grid_3d
from navis.models.vidar.ops.ms_deform_attn import SpatialShapes


class BEVFormerLayer(nn.Module):
    """``self_attn -> norm -> cross_attn -> norm -> [latent_render] -> ffn -> norm`` (post-norm)."""

    def __init__(
        self,
        temporal_attn: TemporalSelfAttention,
        spatial_attn: SpatialCrossAttention,
        feedforward_channels: int,
        ffn_dropout: float = 0.1,
        latent_render: LatentRendering | None = None,
    ) -> None:
        super().__init__()
        dims = temporal_attn.embed_dims
        self.temporal_attn = temporal_attn
        self.spatial_attn = spatial_attn
        self.latent_render = latent_render
        self.norm1 = nn.LayerNorm(dims)
        self.norm2 = nn.LayerNorm(dims)
        self.ffn = FFN(dims, feedforward_channels, ffn_dropout)
        self.norm3 = nn.LayerNorm(dims)

    def forward(
        self,
        query: Tensor,
        *,
        temporal_value: Tensor,
        ref_2d: Tensor,
        bev_pos: Tensor,
        bev_hw: tuple[int, int],
        img_value: Tensor,
        img_spatial_shapes: SpatialShapes,
        reference_points_cam: Tensor,
        bev_mask: Tensor,
    ) -> Tensor:
        query = self.temporal_attn(query, temporal_value, ref_2d, [bev_hw], query_pos=bev_pos)
        query = self.norm1(query)
        query = self.spatial_attn(
            query, img_value, reference_points_cam, bev_mask, img_spatial_shapes
        )
        query = self.norm2(query)
        if self.latent_render is not None:
            bs, num_cells, dims = query.shape
            query = self.latent_render(query.view(bs, *bev_hw, dims)).view(bs, num_cells, dims)
        return self.norm3(self.ffn(query))


class BEVFormerEncoder(nn.Module):
    """Stack of :class:`BEVFormerLayer` plus the geometry shared by all layers.

    After a layer that has Latent Rendering, the "current" half of the temporal-attention value is
    replaced by that layer's output (ViDAR ``latent_rendering_lid``).
    """

    def __init__(
        self,
        layers: Sequence[BEVFormerLayer],
        pc_range: PointCloudRange,
        num_points_in_pillar: int = 4,
    ) -> None:
        super().__init__()
        self.layers = nn.ModuleList(layers)
        self.pc_range = tuple(pc_range)
        self.num_points_in_pillar = num_points_in_pillar

    def point_sampling(
        self, ref_3d: Tensor, lidar2img: Tensor, img_hw: tuple[int, int]
    ) -> tuple[Tensor, Tensor]:
        """Project pillar points into every camera (always fp32, TF32 off, as in ViDAR).

        Args:
            ref_3d: ``[B, Z, L, 3]`` normalized pillar points. lidar2img: ``[B, N, 4, 4]``.
            img_hw: (padded) input image size used to normalize pixel coordinates.

        Returns:
            ``reference_points_cam [N, B, L, Z, 2]`` and ``bev_mask [N, B, L, Z]``.
        """
        pc = self.pc_range
        with torch.autocast(device_type=ref_3d.device.type, enabled=False):
            tf32 = torch.backends.cuda.matmul.allow_tf32
            torch.backends.cuda.matmul.allow_tf32 = False
            try:
                pts = ref_3d.float().clone()
                for i in range(3):
                    pts[..., i] = pts[..., i] * (pc[i + 3] - pc[i]) + pc[i]
                pts = torch.cat([pts, torch.ones_like(pts[..., :1])], -1)
                cam = torch.einsum("bnij,bzlj->zbnli", lidar2img.float(), pts)  # Z,B,N,L,4
            finally:
                torch.backends.cuda.matmul.allow_tf32 = tf32
            eps = 1e-5
            depth = cam[..., 2:3]
            mask = depth > eps
            uv = cam[..., 0:2] / torch.clamp(depth, min=eps)
            uv = uv / uv.new_tensor([img_hw[1], img_hw[0]])
            mask = (
                mask
                & (uv[..., 1:2] > 0.0)
                & (uv[..., 1:2] < 1.0)
                & (uv[..., 0:1] < 1.0)
                & (uv[..., 0:1] > 0.0)
            )
        return uv.permute(2, 1, 3, 0, 4), mask.squeeze(-1).permute(2, 1, 3, 0)

    def forward(
        self,
        bev_query: Tensor,
        *,
        bev_pos: Tensor,
        bev_hw: tuple[int, int],
        img_value: Tensor,
        img_spatial_shapes: SpatialShapes,
        lidar2img: Tensor,
        img_hw: tuple[int, int],
        prev_bev: Tensor | None,
        has_prev: Tensor,
        shift: Tensor,
    ) -> Tensor:
        """
        Args:
            bev_query, bev_pos: ``[B, L, C]``.
            img_value: ``[B, N, Lv, C]``.
            prev_bev: ``[B, L, C]`` (already rotated to the current frame) or ``None``.
            has_prev: ``[B]`` bool, which samples actually have a previous BEV.
            shift: ``[B, 2]`` ego translation in normalized BEV units.
        """
        bs = bev_query.shape[0]
        bev_h, bev_w = bev_hw
        z_extent = self.pc_range[5] - self.pc_range[2]
        ref_3d = bev_grid_3d(
            bev_h,
            bev_w,
            z_extent,
            self.num_points_in_pillar,
            bs,
            device=bev_query.device,
            dtype=bev_query.dtype,
        )
        ref_2d = bev_grid_2d(bev_h, bev_w, bs, device=bev_query.device, dtype=bev_query.dtype)
        ref_2d = ref_2d.unsqueeze(2)  # B, L, 1 level, 2
        reference_points_cam, bev_mask = self.point_sampling(ref_3d, lidar2img, img_hw)

        use_prev = has_prev.view(bs, 1, 1, 1, 1) if prev_bev is not None else None
        if use_prev is not None:
            shifted = ref_2d + shift[:, None, None, :]
            ref_pair = torch.where(
                use_prev, torch.stack([shifted, ref_2d], 1), torch.stack([ref_2d, ref_2d], 1)
            )
        else:
            ref_pair = torch.stack([ref_2d, ref_2d], 1)

        query, current_value = bev_query, bev_query
        for layer in self.layers:
            self_pair = torch.stack([query, query], 1)
            if prev_bev is not None and use_prev is not None:
                temporal_value = torch.where(
                    use_prev[..., 0], torch.stack([prev_bev, current_value], 1), self_pair
                )
            else:
                temporal_value = self_pair
            query = layer(
                query,
                temporal_value=temporal_value,
                ref_2d=ref_pair,
                bev_pos=bev_pos,
                bev_hw=bev_hw,
                img_value=img_value,
                img_spatial_shapes=img_spatial_shapes,
                reference_points_cam=reference_points_cam,
                bev_mask=bev_mask,
            )
            if layer.latent_render is not None:
                current_value = query
        return query


class HistoryEncoder(nn.Module):
    """Encodes one frame of multi-camera features into a BEV map, conditioned on the previous BEV.

    Args:
        encoder: the BEVFormer layer stack.
        bev_hw: BEV grid size (paper: 200 x 200 over [-51.2, 51.2] m).
        num_cams: rows of the learned camera embedding (6 for nuScenes). Camera subsets can select
            rows with ``cam_ids`` at call time.
        num_feature_levels: image feature levels from the neck.
    """

    def __init__(
        self,
        encoder: BEVFormerEncoder,
        embed_dims: int,
        bev_hw: tuple[int, int],
        pc_range: PointCloudRange,
        num_cams: int = 6,
        num_feature_levels: int = 4,
        rotate_prev_bev: bool = True,
        use_shift: bool = True,
        use_can_bus: bool = True,
        can_bus_norm: bool = True,
        use_cams_embeds: bool = True,
        can_bus_dims: int = 18,
    ) -> None:
        super().__init__()
        self.embed_dims = embed_dims
        self.bev_hw = bev_hw
        self.pc_range = tuple(pc_range)
        self.rotate_prev_bev, self.use_shift = rotate_prev_bev, use_shift
        self.use_can_bus, self.use_cams_embeds = use_can_bus, use_cams_embeds

        self.bev_embedding = nn.Embedding(bev_hw[0] * bev_hw[1], embed_dims)
        self.positional_encoding = LearnedPositionalEncoding(embed_dims // 2, bev_hw[0], bev_hw[1])
        self.level_embeds = nn.Parameter(torch.empty(num_feature_levels, embed_dims))
        self.cams_embeds = nn.Parameter(torch.empty(num_cams, embed_dims))
        self.can_bus_mlp = nn.Sequential(
            nn.Linear(can_bus_dims, embed_dims // 2),
            nn.ReLU(inplace=True),
            nn.Linear(embed_dims // 2, embed_dims),
            nn.ReLU(inplace=True),
        )
        if can_bus_norm:
            self.can_bus_mlp.add_module("norm", nn.LayerNorm(embed_dims))
        self.encoder = encoder
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """``PerceptionTransformer.init_weights``: xavier on every matrix of the transformer, then
        each attention's own init, then normal camera/level embeddings."""
        for module in (self.encoder, self.can_bus_mlp):
            for p in module.parameters():
                if p.dim() > 1:
                    nn.init.xavier_uniform_(p)
        for m in self.encoder.modules():
            if isinstance(m, TemporalSelfAttention | MSDeformableAttention3D):
                m.reset_parameters()
        nn.init.normal_(self.level_embeds)
        nn.init.normal_(self.cams_embeds)

    def _ego_shift(self, can_bus: Tensor, lidar2global_rotation: Tensor) -> Tensor:
        """Ego translation since the previous frame, in normalized BEV units. Returns ``[B, 2]``."""
        bev_h, bev_w = self.bev_hw
        real_h = self.pc_range[4] - self.pc_range[1]
        real_w = self.pc_range[3] - self.pc_range[0]
        delta_lidar = torch.linalg.solve(
            lidar2global_rotation.double(), can_bus[:, :3, None].double()
        )[..., 0].to(can_bus.dtype)
        shift_y = delta_lidar[:, 1] / (real_h / bev_h) / bev_h
        shift_x = delta_lidar[:, 0] / (real_w / bev_w) / bev_w
        return torch.stack([shift_x, shift_y], -1) * float(self.use_shift)

    def _rotate_prev(self, prev_bev: Tensor, angles_deg: Tensor) -> Tensor:
        bev_h, bev_w = self.bev_hw
        out = []
        for b in range(prev_bev.shape[0]):
            img = prev_bev[b].view(bev_h, bev_w, -1).permute(2, 0, 1)
            img = rotate(img, float(angles_deg[b]))
            out.append(img.permute(1, 2, 0).reshape(bev_h * bev_w, -1))
        return torch.stack(out)

    def forward(
        self,
        mlvl_feats: Sequence[Tensor],
        *,
        can_bus: Tensor,
        lidar2global_rotation: Tensor,
        lidar2img: Tensor,
        img_hw: tuple[int, int],
        prev_bev: Tensor | None = None,
        has_prev: Tensor | None = None,
        cam_ids: Tensor | None = None,
    ) -> Tensor:
        """
        Args:
            mlvl_feats: per level ``[B, N, C, h, w]``.
            can_bus: ``[B, 18]`` (position delta in ``[:3]``, yaw delta in degrees in ``[-1]``).
            lidar2global_rotation: ``[B, 3, 3]``. lidar2img: ``[B, N, 4, 4]``.
            prev_bev: ``[B, L, C]`` BEV of the previous frame.
            has_prev: ``[B]`` bool; defaults to "all" when ``prev_bev`` is given.
            cam_ids: ``[N]`` rows of ``cams_embeds`` for the given cameras (default ``0..N-1``).

        Returns:
            ``[B, bev_h * bev_w, C]``.
        """
        bs = mlvl_feats[0].shape[0]
        dtype = mlvl_feats[0].dtype
        bev_h, bev_w = self.bev_hw
        bev_query = self.bev_embedding.weight.to(dtype)[None].expand(bs, -1, -1)
        bev_pos = self.positional_encoding(bs, bev_h, bev_w).to(dtype).flatten(2).transpose(1, 2)

        shift = self._ego_shift(can_bus, lidar2global_rotation)
        if prev_bev is not None:
            if self.rotate_prev_bev:
                prev_bev = self._rotate_prev(prev_bev, can_bus[:, -1])
            if has_prev is None:
                has_prev = torch.ones(bs, dtype=torch.bool, device=prev_bev.device)
        else:
            has_prev = torch.zeros(bs, dtype=torch.bool, device=bev_query.device)
        bev_query = bev_query + self.can_bus_mlp(can_bus.to(dtype))[:, None] * float(
            self.use_can_bus
        )

        num_cams = mlvl_feats[0].shape[1]
        cams = self.cams_embeds if cam_ids is None else self.cams_embeds[cam_ids]
        if cams.shape[0] != num_cams:
            raise ValueError(
                f"{num_cams} cameras but {cams.shape[0]} camera embeddings; pass cam_ids"
            )
        flat, spatial_shapes = [], []
        for lvl, feat in enumerate(mlvl_feats):
            h, w = feat.shape[-2:]
            f = feat.flatten(3).transpose(2, 3)  # B, N, hw, C
            if self.use_cams_embeds:
                f = f + cams[None, :, None, :].to(dtype)
            flat.append(f + self.level_embeds[lvl].to(dtype))
            spatial_shapes.append((int(h), int(w)))

        return self.encoder(
            bev_query,
            bev_pos=bev_pos,
            bev_hw=self.bev_hw,
            img_value=torch.cat(flat, 2),
            img_spatial_shapes=spatial_shapes,
            lidar2img=lidar2img,
            img_hw=img_hw,
            prev_bev=prev_bev,
            has_prev=has_prev,
            shift=shift,
        )
