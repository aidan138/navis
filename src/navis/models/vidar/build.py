"""Assemble :class:`ViDAR` from a :class:`ViDARConfig`.

Every ``build_*`` function returns one paper component; to swap a component, build the others and
pass your own module to :class:`ViDAR`, or replace the attribute on a built model.

Registered models: ``"vidar"`` (BEVFormer History Encoder, as released), ``"vidar_simplebev"``
(Simple-BEV bilinear-lifting History Encoder) and ``"vidar_simplebev_small"`` (reduced Simple-BEV).
All default to their 1-future nuScenes preset.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from navis.models.base import MODELS
from navis.models.vidar.attention import (
    DeformableAttention,
    MSDeformableAttention3D,
    SpatialCrossAttention,
    TemporalSelfAttention,
)
from navis.models.vidar.backbone import ResNet
from navis.models.vidar.config import LatentRenderConfig, ViDARConfig
from navis.models.vidar.encoders.base import BEVEncoder
from navis.models.vidar.encoders.bevformer import (
    BEVFormerEncoder,
    BEVFormerHistoryEncoder,
    BEVFormerLayer,
)
from navis.models.vidar.encoders.simplebev import SimpleBEVHistoryEncoder, SimpleBEVNeck
from navis.models.vidar.future_decoder import FutureDecoderLayer, FuturePredictor
from navis.models.vidar.latent_rendering import LatentRenderBlock, LatentRendering
from navis.models.vidar.loss import ViDARLoss
from navis.models.vidar.model import ViDAR
from navis.models.vidar.neck import FPN
from navis.models.vidar.occupancy_head import OccupancyHead


def build_latent_rendering(embed_dims: int, cfg: LatentRenderConfig) -> LatentRendering:
    return LatentRendering(
        embed_dims=embed_dims,
        pred_height=cfg.pred_height,
        num_pred_fcs=cfg.num_pred_fcs,
        grid_num=cfg.grid_num,
        grid_step=cfg.grid_step,
        reduction=cfg.reduction,
        act=cfg.act,
    )


def build_backbone(cfg: ViDARConfig) -> ResNet:
    b = cfg.backbone
    return ResNet(
        depth=b.depth,
        base_channels=b.base_channels,
        out_indices=b.out_indices,
        frozen_stages=b.frozen_stages,
        norm_eval=b.norm_eval,
        norm_requires_grad=b.norm_requires_grad,
        style=b.style,
        dcn_stages=b.dcn_stages,
    )


def build_neck(cfg: ViDARConfig, in_channels: list[int]) -> FPN | SimpleBEVNeck:
    if cfg.encoder == "simplebev":
        sb = cfg.simplebev
        return SimpleBEVNeck(in_channels, sb.image_channels, sb.neck_channels)
    return FPN(
        in_channels,
        cfg.embed_dims,
        cfg.fpn.num_outs,
        add_extra_convs=cfg.fpn.add_extra_convs,
        relu_before_extra_convs=cfg.fpn.relu_before_extra_convs,
    )


def build_history_encoder(cfg: ViDARConfig) -> BEVEncoder:
    if cfg.encoder == "simplebev":
        return build_simplebev_encoder(cfg)
    return build_bevformer_encoder(cfg)


def build_simplebev_encoder(cfg: ViDARConfig) -> SimpleBEVHistoryEncoder:
    sb, dims = cfg.simplebev, cfg.embed_dims
    render = None
    if sb.latent_render_position is not None:
        render = LatentRenderBlock(
            build_latent_rendering(dims, sb.latent_render), sb.ffn_channels, sb.ffn_dropout
        )
    return SimpleBEVHistoryEncoder(
        dims,
        cfg.bev_hw,
        cfg.pc_range,
        image_channels=sb.image_channels,
        num_z=sb.num_z,
        temporal_fusion=sb.temporal_fusion,
        latent_render=render,
        latent_render_position=sb.latent_render_position or "pre",
        bev_width=sb.bev_width,
    )


def build_bevformer_encoder(cfg: ViDARConfig) -> BEVFormerHistoryEncoder:
    e, dims = cfg.bevformer, cfg.embed_dims
    layers = [
        BEVFormerLayer(
            TemporalSelfAttention(
                dims, e.num_heads, 1, e.temporal_num_points, dropout=e.attn_dropout
            ),
            SpatialCrossAttention(
                MSDeformableAttention3D(dims, e.num_heads, cfg.fpn.num_outs, e.spatial_num_points),
                dropout=e.attn_dropout,
            ),
            e.ffn_channels,
            e.ffn_dropout,
            build_latent_rendering(dims, e.latent_render) if i in e.latent_render_layers else None,
        )
        for i in range(e.num_layers)
    ]
    return BEVFormerHistoryEncoder(
        BEVFormerEncoder(layers, cfg.pc_range, e.num_points_in_pillar),
        dims,
        cfg.bev_hw,
        cfg.pc_range,
        num_cams=e.num_cams,
        num_feature_levels=cfg.fpn.num_outs,
        rotate_prev_bev=e.rotate_prev_bev,
        use_shift=e.use_shift,
        use_can_bus=e.use_can_bus,
        can_bus_norm=e.can_bus_norm,
        use_cams_embeds=e.use_cams_embeds,
    )


def build_future_predictor(cfg: ViDARConfig) -> FuturePredictor:
    f, dims = cfg.future, cfg.embed_dims
    layers = [
        FutureDecoderLayer(
            DeformableAttention(dims, f.num_heads, 1, f.num_points, f.attn_dropout),
            DeformableAttention(dims, f.num_heads, f.num_prev_frames, f.num_points, f.attn_dropout),
            f.ffn_channels,
            f.ffn_dropout,
            build_latent_rendering(dims, f.latent_render) if i in f.latent_render_layers else None,
        )
        for i in range(f.num_layers)
    ]
    return FuturePredictor(layers, dims, cfg.bev_hw, f.can_bus_dims, f.can_bus_norm)


def build_occupancy_head(cfg: ViDARConfig) -> OccupancyHead:
    h = cfg.head
    return OccupancyHead(
        cfg.embed_dims,
        num_layers=cfg.future.num_layers,
        num_height=h.num_height,
        num_pred_fcs=h.num_pred_fcs,
        pred_history=h.pred_history,
        pred_future=h.pred_future,
    )


def build_loss(cfg: ViDARConfig) -> ViDARLoss:
    lc = cfg.loss
    return ViDARLoss(
        cfg.bev_hw,
        cfg.head.num_height,
        cfg.pc_range,
        history_queue_length=cfg.history_queue_length,
        pred_history=cfg.head.pred_history,
        pred_future=cfg.head.pred_future,
        per_frame_loss_weight=lc.per_frame_loss_weight,
        frame_loss_weight=lc.frame_loss_weight,
        ray_grid_num=lc.ray_grid_num,
        ray_grid_step=lc.ray_grid_step,
        use_ce_loss=lc.use_ce_loss,
        use_dense_loss=lc.use_dense_loss,
        dense_loss_weight=lc.dense_loss_weight,
        dense_sample_interval=lc.dense_sample_interval,
    )


def assemble_vidar(cfg: ViDARConfig) -> ViDAR:
    """Build every component for ``cfg`` (History Encoder chosen by ``cfg.encoder``)."""
    backbone = build_backbone(cfg)
    return ViDAR(
        backbone=backbone,
        neck=build_neck(cfg, backbone.out_channels),
        history_encoder=build_history_encoder(cfg),
        occupancy_head=build_occupancy_head(cfg),
        loss=build_loss(cfg),
        future_predictor=build_future_predictor(cfg) if cfg.needs_future_decoder else None,
        pc_range=cfg.pc_range,
        train_cfg=cfg.train,
    )


ConfigLike = ViDARConfig | Mapping[str, Any] | None


def _as_config(cfg: ConfigLike, default: ViDARConfig) -> ViDARConfig:
    if cfg is None:
        return default
    return cfg if isinstance(cfg, ViDARConfig) else ViDARConfig.from_dict(cfg)


@MODELS.register("vidar")
def build_vidar(cfg: ConfigLike = None) -> ViDAR:
    """ViDAR with the History Encoder chosen by ``cfg.encoder`` (default: BEVFormer, 1-future).

    ``cfg`` may be a :class:`ViDARConfig` or a mapping such as ``configs/model/vidar.yaml``.
    """
    return assemble_vidar(_as_config(cfg, ViDARConfig.nuscenes_1future()))


@MODELS.register("vidar_simplebev")
def build_vidar_simplebev(cfg: ConfigLike = None) -> ViDAR:
    """ViDAR with the Simple-BEV History Encoder (default: 1-future nuScenes preset)."""
    cfg = _as_config(cfg, ViDARConfig.nuscenes_1future(encoder="simplebev"))
    if cfg.encoder != "simplebev":
        raise ValueError("vidar_simplebev needs cfg.encoder == 'simplebev' (see with_encoder)")
    return assemble_vidar(cfg)


@MODELS.register("vidar_simplebev_small")
def build_vidar_simplebev_small(cfg: ConfigLike = None) -> ViDAR:
    """Reduced Simple-BEV ViDAR for limited memory (default: :meth:`ViDARConfig.simplebev_small`)."""
    cfg = _as_config(cfg, ViDARConfig.simplebev_small())
    if cfg.encoder != "simplebev":
        raise ValueError("vidar_simplebev_small needs cfg.encoder == 'simplebev'")
    return assemble_vidar(cfg)
