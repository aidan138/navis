"""Scaling ladders: log-uniform sizes, size-matched Simple-BEV / BEVFormer pairs, fair shared setup."""

from __future__ import annotations

import dataclasses
import itertools
import math

import pytest
import torch

from navis.models.vidar import ViDARConfig, build_vidar
from navis.models.vidar.encoders import BEVFormerHistoryEncoder, SimpleBEVHistoryEncoder
from navis.models.vidar.scaling import (
    BEVFORMER_LADDER,
    SIMPLEBEV_LADDER,
    bevformer_ladder,
    scale_simplebev,
    scaling_ladders,
    simplebev_ladder,
)

ENCODER_TYPES = {"Simple-BEV": SimpleBEVHistoryEncoder, "BEVFormer": BEVFormerHistoryEncoder}


def _num_params(cfg: ViDARConfig) -> int:
    with torch.device("meta"):
        return sum(p.numel() for p in build_vidar(cfg).parameters())


@pytest.fixture(scope="module")
def sizes() -> dict[str, list[int]]:
    return {
        family: [_num_params(cfg) for cfg in ladder.values()]
        for family, ladder in scaling_ladders().items()
    }


@pytest.mark.parametrize("family", ["Simple-BEV", "BEVFormer"])
def test_rungs_are_evenly_spaced_in_log_params(family: str, sizes: dict[str, list[int]]) -> None:
    ratios = [b / a for a, b in itertools.pairwise(sizes[family])]
    assert all(1.7 < r < 2.3 for r in ratios), ratios
    names = list(scaling_ladders()[family])
    for name, n in zip(names, sizes[family], strict=True):  # names state the size
        assert abs(math.log(n / 1e6) - math.log(float(name.split("-")[1][:-1]))) < 0.15, (name, n)


def test_ladders_are_size_matched_pairs(sizes: dict[str, list[int]]) -> None:
    assert len(SIMPLEBEV_LADDER) == len(BEVFORMER_LADDER)
    for s, b in zip(sizes["Simple-BEV"], sizes["BEVFormer"], strict=True):
        assert abs(math.log(b / s)) < math.log(1.12), (s, b)


@pytest.mark.parametrize("family", ["Simple-BEV", "BEVFormer"])
def test_rungs_build_the_right_encoder(family: str) -> None:
    for cfg in scaling_ladders()[family].values():
        with torch.device("meta"):
            assert isinstance(build_vidar(cfg).history_encoder, ENCODER_TYPES[family])


def test_only_the_history_encoder_differs() -> None:
    """Grid, head, losses, training and image stages are identical across both ladders."""
    shared = ("bev_h", "bev_w", "pc_range", "history_queue_length", "head", "loss", "train")
    reference = simplebev_ladder()["simplebev-4M"]
    for ladder in scaling_ladders().values():
        for cfg in ladder.values():
            for f in shared:
                assert getattr(cfg, f) == getattr(reference, f), f
            assert cfg.backbone.out_indices == (1, 2) and cfg.backbone.style == "pytorch"
            assert not any(cfg.backbone.dcn_stages)


def test_middle_simplebev_rung_is_the_small_preset() -> None:
    assert simplebev_ladder()["simplebev-17M"] == ViDARConfig.simplebev_small()


@pytest.mark.parametrize("name", SIMPLEBEV_LADDER)
def test_simplebev_widths_follow_the_latent(name: str) -> None:
    cfg = simplebev_ladder()[name]
    e, sb = cfg.embed_dims, cfg.simplebev
    assert (sb.image_channels, sb.neck_channels, sb.bev_width, sb.ffn_channels) == (
        e // 2, 2 * e, e // 2, 2 * e,
    )  # fmt: skip
    assert e // sb.latent_render.pred_height == 16
    assert cfg.bev_hw == (100, 100) and sb.num_z == cfg.head.num_height == 8


@pytest.mark.parametrize("name", BEVFORMER_LADDER)
def test_bevformer_rungs_follow_bevformer_conventions(name: str) -> None:
    cfg = bevformer_ladder()[name]
    bf, e = cfg.bevformer, cfg.embed_dims
    assert cfg.encoder == "bevformer" and cfg.fpn.num_outs == 4  # strides 8, 16, 32, 64
    assert bf.num_layers in (3, 6) and bf.ffn_channels == 2 * e
    assert bf.latent_render_layers == ((bf.num_layers - 1) // 2,)  # middle layer, 2 of 6 in ViDAR
    assert e // bf.latent_render.pred_height == 16 and e % bf.num_heads == 0


def test_bevformer_ladder_grows_monotonically() -> None:
    rungs = list(BEVFORMER_LADDER.values())
    for (e0, d0, l0), (e1, d1, l1) in itertools.pairwise(rungs):
        assert e1 >= e0 and d1 >= d0 and l1 >= l0


def test_rejects_widths_without_whole_render_groups() -> None:
    with pytest.raises(ValueError, match="multiple of 16"):
        scale_simplebev(72, 18)


def test_ladder_configs_are_independent_objects() -> None:
    a, b = simplebev_ladder()["simplebev-4M"], simplebev_ladder()["simplebev-4M"]
    assert a == b and a is not b
    for f in dataclasses.fields(a):
        value = getattr(a, f.name)
        if dataclasses.is_dataclass(value):
            assert value is not getattr(b, f.name)
