"""YAML model configs (configs/model/) for the ViDAR variants."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
import yaml
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from navis.models import MODELS
from navis.models.vidar import ViDARConfig
from navis.models.vidar.encoders import BEVFormerHistoryEncoder, SimpleBEVHistoryEncoder
from navis.utils.dataclass_config import ConfigError

CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs"
MODEL_CONFIGS = {
    "vidar": (ViDARConfig.nuscenes_1future(), BEVFormerHistoryEncoder),
    "vidar_simplebev": (ViDARConfig.nuscenes_1future(encoder="simplebev"), SimpleBEVHistoryEncoder),
    "vidar_simplebev_small": (ViDARConfig.simplebev_small(), SimpleBEVHistoryEncoder),
}


def _load(name: str) -> dict[str, object]:
    data = yaml.safe_load((CONFIG_DIR / "model" / f"{name}.yaml").read_text(encoding="utf-8"))
    assert isinstance(data, dict)
    return data


def test_every_model_config_is_covered() -> None:
    assert {p.stem for p in (CONFIG_DIR / "model").glob("*.yaml")} == set(MODEL_CONFIGS)


@pytest.mark.parametrize("name", MODEL_CONFIGS)
def test_yaml_matches_python_preset(name: str) -> None:
    """Keeps the YAML files and ViDARConfig presets from drifting apart."""
    data = _load(name)
    assert data.pop("name") == name
    preset, _ = MODEL_CONFIGS[name]
    assert ViDARConfig.from_dict(data) == preset


@pytest.mark.parametrize("name", MODEL_CONFIGS)
def test_hydra_selects_model_and_applies_overrides(name: str) -> None:
    with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base="1.3"):
        cfg = compose(
            config_name="config",
            overrides=[
                f"model={name}",
                "model.bev_h=50",
                "model.bev_w=50",
                "model.train.grid_mask=false",
            ],
        )
    model_cfg = OmegaConf.to_container(cfg.model, resolve=True)
    assert isinstance(model_cfg, dict)
    with torch.device("meta"):
        model = MODELS.build(model_cfg.pop("name"), cfg=model_cfg)
    _, encoder_type = MODEL_CONFIGS[name]
    assert isinstance(model.history_encoder, encoder_type)
    assert model.bev_hw == (50, 50) and model.cfg.grid_mask is False


def test_hydra_default_model_is_vidar() -> None:
    with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base="1.3"):
        cfg = compose(config_name="config")
    assert cfg.model.name == "vidar"


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"bevformer": {"num_layer": 3}}, "bevformer: unknown key"),
        ({"encoder": "lss"}, "encoder: 'lss' is not one of"),
        ({"simplebev": {"latent_render_position": "middle"}}, "latent_render_position"),
        ({"loss": {"per_frame_loss_weight": [1.0]}}, "per_frame_loss_weight has 1 entries"),
    ],
)
def test_bad_values_are_reported(override: dict[str, object], message: str) -> None:
    data = _load("vidar_simplebev")
    data.pop("name")
    data.update(override)
    with pytest.raises(ConfigError, match=message):
        ViDARConfig.from_dict(data)


def test_simplebev_latent_render_can_be_disabled_from_yaml() -> None:
    data = _load("vidar_simplebev")
    data.pop("name")
    data["simplebev"]["latent_render_position"] = None  # type: ignore[index]
    with torch.device("meta"):
        model = MODELS.build("vidar_simplebev", cfg=data)
    assert model.history_encoder.latent_render is None


def _num_params(module: torch.nn.Module) -> float:
    return sum(p.numel() for p in module.parameters()) / 1e6


def test_small_simplebev_is_smaller_and_consistent() -> None:
    with torch.device("meta"):
        full = MODELS.build("vidar_simplebev")
        small = MODELS.build("vidar_simplebev_small")
    assert _num_params(small) < 0.4 * _num_params(full)
    cfg = ViDARConfig.simplebev_small()
    sb = cfg.simplebev
    # lifting grid == occupancy grid, ~1 m voxels
    assert sb.num_z == cfg.head.num_height
    cell = (cfg.pc_range[3] - cfg.pc_range[0]) / cfg.bev_w
    assert abs(cell - 1.024) < 1e-6
    assert abs((cfg.pc_range[5] - cfg.pc_range[2]) / sb.num_z - 1.0) < 1e-6
    # same compression ratio (C * Z -> latent) as vidar_simplebev
    full_cfg = ViDARConfig.nuscenes_1future(encoder="simplebev")
    ratio = full_cfg.simplebev.image_channels * full_cfg.simplebev.num_z / full_cfg.embed_dims
    assert sb.image_channels * sb.num_z / cfg.embed_dims == ratio
    # Latent Rendering reaches the BEV corners; rays reach the far side of the volume
    half_diagonal = (cfg.bev_h**2 + cfg.bev_w**2) ** 0.5 / 2
    assert sb.latent_render.grid_num * sb.latent_render.grid_step >= half_diagonal
    assert cfg.loss.ray_grid_num * cfg.loss.ray_grid_step >= 2 * half_diagonal * 0.9
    assert small.backbone.out_channels == [512, 1024]
