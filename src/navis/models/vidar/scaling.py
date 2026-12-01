"""Scaling ladders for comparing History Encoders: Simple-BEV vs BEVFormer at matched model sizes.

Each ladder has five rungs at ~4.5M, 9M, 18M, 36M and 67M parameters (~2x apart, evenly spaced on a
log axis), and rung ``i`` of one ladder is within ~10% of rung ``i`` of the other in size.

Shared by every rung of both ladders (:func:`shared_base`), so losses and memory are comparable and
only the History Encoder differs:

* the 100 x 100 x 8 grid of ~1 m voxels, occupancy head, rays and losses of
  :meth:`ViDARConfig.simplebev_small`, and its training settings,
* a standard-width ResNet (ImageNet weights usable) using stages 2-3 (strides 8 and 16). Simple-BEV
  uses exactly these; BEVFormer gets its multi-scale input from them through the FPN, whose extra
  convs add strides 32 and 64. Holding the image stages fixed keeps the comparison about lifting,
* FFNs of ``2E`` and Latent Rendering with ``E / 16`` groups of 16 channels (ViDAR's ratios).

Each family scales the way its paper does, compound-style (width and depth together):

* Simple-BEV: latent ``E`` and backbone depth; image channels ``E / 2``, image head ``2E`` and BEV
  ResNet width ``E / 2`` follow ``E`` (Simple-BEV: 128 / 512 / 64 at ``E = 128``).
* BEVFormer: latent ``E``, backbone depth and encoder layers, from 3 layers (BEVFormer-tiny/small)
  to 6 (BEVFormer-base); Latent Rendering after the middle layer (ViDAR: layer 2 of 6).
"""

from __future__ import annotations

from dataclasses import replace

from navis.models.vidar.config import (
    BackboneConfig,
    BEVFormerConfig,
    LatentRenderConfig,
    ViDARConfig,
)

# name -> (E, ResNet depth); 4.5M, 8.6M, 17.0M (= ViDARConfig.simplebev_small), 35.4M, 67.3M.
SIMPLEBEV_LADDER: dict[str, tuple[int, int]] = {
    "simplebev-4M": (64, 18),
    "simplebev-9M": (128, 18),
    "simplebev-17M": (128, 50),
    "simplebev-35M": (256, 50),
    "simplebev-67M": (320, 101),
}

# name -> (E, ResNet depth, encoder layers); 4.7M, 9.3M, 18.9M, 37.9M, 66.4M.
BEVFORMER_LADDER: dict[str, tuple[int, int, int]] = {
    "bevformer-5M": (96, 18, 3),
    "bevformer-9M": (192, 18, 6),
    "bevformer-19M": (256, 50, 6),
    "bevformer-38M": (256, 101, 6),
    "bevformer-66M": (576, 101, 6),
}


def _render(embed_dims: int) -> LatentRenderConfig:
    if embed_dims % 16:
        raise ValueError("embed_dims must be a multiple of 16 (16-channel rendering groups)")
    small = ViDARConfig.simplebev_small().simplebev.latent_render
    return replace(small, pred_height=embed_dims // 16)


def shared_base(embed_dims: int, depth: int) -> ViDARConfig:
    """Everything but the History Encoder: grid, head, losses, training, image backbone stages,
    Future Decoder widths. Its encoder sections still need setting (see the ``scale_*`` functions)."""
    base = ViDARConfig.simplebev_small()
    return replace(
        base,
        embed_dims=embed_dims,
        backbone=BackboneConfig(
            depth=depth, style="pytorch", out_indices=(1, 2), dcn_stages=(False,) * 4
        ),
        future=replace(base.future, ffn_channels=2 * embed_dims, latent_render=_render(embed_dims)),
    )


def scale_simplebev(embed_dims: int, depth: int) -> ViDARConfig:
    """Simple-BEV rung with BEV latent ``embed_dims`` and a ResNet-``depth``."""
    base = shared_base(embed_dims, depth)
    return replace(
        base,
        simplebev=replace(
            base.simplebev,
            image_channels=embed_dims // 2,
            neck_channels=2 * embed_dims,
            bev_width=embed_dims // 2,
            ffn_channels=2 * embed_dims,
            latent_render=_render(embed_dims),
        ),
    )


def scale_bevformer(embed_dims: int, depth: int, num_layers: int) -> ViDARConfig:
    """BEVFormer rung with BEV latent ``embed_dims``, a ResNet-``depth`` and ``num_layers`` layers."""
    base = shared_base(embed_dims, depth)
    return replace(
        base,
        encoder="bevformer",
        bevformer=BEVFormerConfig(
            num_layers=num_layers,
            ffn_channels=2 * embed_dims,
            latent_render_layers=((num_layers - 1) // 2,),
            latent_render=_render(embed_dims),
        ),
    )


def simplebev_ladder() -> dict[str, ViDARConfig]:
    """All rungs of :data:`SIMPLEBEV_LADDER`, smallest first."""
    return {name: scale_simplebev(e, d) for name, (e, d) in SIMPLEBEV_LADDER.items()}


def bevformer_ladder() -> dict[str, ViDARConfig]:
    """All rungs of :data:`BEVFORMER_LADDER`, smallest first."""
    return {name: scale_bevformer(e, d, n) for name, (e, d, n) in BEVFORMER_LADDER.items()}


def scaling_ladders() -> dict[str, dict[str, ViDARConfig]]:
    """``{"Simple-BEV": {...}, "BEVFormer": {...}}``; rung ``i`` of each is a matched-size pair."""
    return {"Simple-BEV": simplebev_ladder(), "BEVFormer": bevformer_ladder()}
