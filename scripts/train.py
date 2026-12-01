"""Entry point: uv run python scripts/train.py [hydra overrides]

uv run python scripts/train.py model=vidar_simplebev model.bev_h=100 model.bev_w=100
"""

import hydra
from omegaconf import DictConfig, OmegaConf

from navis.data import DATASETS
from navis.models import MODELS


@hydra.main(config_path="../configs", config_name="config", version_base="1.3")
def main(cfg: DictConfig) -> None:
    print(OmegaConf.to_yaml(cfg))
    dataset_cfg = OmegaConf.to_container(cfg.dataset, resolve=True)
    assert isinstance(dataset_cfg, dict)
    dataset = DATASETS.build(dataset_cfg.pop("name"), **dataset_cfg)
    print(f"dataset: {type(dataset).__name__} ({len(dataset)} sequences)")

    model_cfg = OmegaConf.to_container(cfg.model, resolve=True)
    assert isinstance(model_cfg, dict)
    model = MODELS.build(model_cfg.pop("name"), cfg=model_cfg)
    num_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"model: {type(model).__name__} ({num_params:.1f}M parameters)")


if __name__ == "__main__":
    main()
