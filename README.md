# navis
Investigating how different camera viewpoints influence perception, scene understanding, and decision-making in autonomous driving models.

## Setup
```bash
uv sync --extra cpu      # or: uv sync --extra cu128  (CUDA 12.8)
```

## Layout
```
src/navis/      library (data, models, training, analysis, utils)
configs/        Hydra configs
scripts/        runnable entry points
tests/          pytest
```

## Usage
```bash
uv run python scripts/train.py dataset.num_sequences=10
uv run pytest
uv run ruff check . && uv run ruff format .
```

## ViDAR pretraining on camera subsets
ViDAR (`third_party/ViDAR`, git submodule) is used unmodified in its own Python 3.8 / mmcv 1.4 env
(`docker/vidar/Dockerfile`). `vidar_ext/` is a small mmdet3d plugin on top of it:

- `configs/rigs/*.yaml` names the cameras of each rig (`all6`, `front3`, `front1`, `back3`).
- `NuScenesViDARSubsetDataset` keeps only the rig's cameras; the future-LiDAR target stays 360°.
- `make_rig_config.py` sets `num_cams` on the BEVFormer modules and swaps in the subset dataset.
- `slice_ckpt.py` adapts a 6-camera checkpoint's `cams_embeds` to a rig.

```bash
git submodule update --init
# on the Linux GPU box, inside the container; data/ and pretrained/ live under third_party/ViDAR
scripts/vidar/train.sh front3 projects/configs/vidar_pretrain/nusc_1_8_subset/vidar_1_8_nusc_1future.py 8
```
