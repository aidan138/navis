# navis
Investigating how different camera viewpoints influence perception, scene understanding, and decision-making in autonomous driving models.

## Setup
```bash
uv sync --extra cpu      # or: uv sync --extra cu128  (CUDA 12.8)
```

## Layout
```
src/navis/      library (data, models, training, utils)
  data/         datasets, SurroundViewSequence batches, synthetic nuScenes data, view masking
  models/vidar/ ViDAR ported to plain PyTorch (model, layers, loss, ops)
configs/        Hydra configs (+ camera rigs)
scripts/        runnable entry points
tests/          pytest
reference/      code for running original upstream models (not part of the navis package)
third_party/    upstream repos as git submodules
```

## Usage
```bash
uv run python scripts/train.py dataset.num_sequences=10
uv run python scripts/train.py model=vidar_simplebev model.bev_h=100 model.bev_w=100
uv run pytest
uv run ruff check . && uv run ruff format .
```

## ViDAR
`navis.models.vidar` is a plain-PyTorch port of ViDAR (Python 3.12, no mmcv / mmdet3d), built from
swappable components. The History Encoder (images -> BEV) comes in two variants, everything after
it (Latent Rendering, Future Decoder, occupancy head, loss) is shared:

| model | History Encoder | build |
|---|---|---|
| `vidar` | BEVFormer (deformable attention), as released | `MODELS.build("vidar")` |
| `vidar_simplebev` | Simple-BEV bilinear lifting + BEV ResNet | `MODELS.build("vidar_simplebev")` |
| `vidar_simplebev_small` | reduced Simple-BEV (17M params, ~1 m voxels) for limited memory | `MODELS.build("vidar_simplebev_small")` |

Each has a config in `configs/model/<name>.yaml` whose keys map 1:1 to
`ViDARConfig`; select with `model=<name>` and override any key from the command line. In Python,
`build_vidar(ViDARConfig.nuscenes_3future(encoder="simplebev"))` or `build_vidar(yaml_dict)`.
`navis.models.vidar.scaling.scaling_ladders()` gives size-matched Simple-BEV and BEVFormer ladders (~4.5M-67M
parameters, ~2x apart; only the History Encoder differs) for scaling studies.
`notebooks/vidar_scaling_colab.ipynb` trains both on a Colab GPU and plots memory, speed and loss vs size.

Models consume `navis.data.SurroundViewSequence` batches; `navis.data.synthetic_nuscenes_batch()`
makes one with nuScenes shapes. Full-size training tests need a GPU: `uv run pytest -m slow tests/vidar`.

### Original ViDAR on camera subsets (`reference/vidar/`)
The upstream code (`third_party/ViDAR`, git submodule) runs unmodified in its own Python 3.8 /
mmcv 1.4 env (`reference/vidar/Dockerfile`), for reproducing the paper and checking the port against
it. `reference/vidar/vidar_ext/` is a small mmdet3d plugin on top of it:

- `configs/rigs/*.yaml` names the cameras of each rig (`all6`, `front3`, `front1`, `back3`).
- `NuScenesViDARSubsetDataset` keeps only the rig's cameras; the future-LiDAR target stays 360°.
- `make_rig_config.py` sets `num_cams` on the BEVFormer modules and swaps in the subset dataset.
- `slice_ckpt.py` adapts a 6-camera checkpoint's `cams_embeds` to a rig.

```bash
git submodule update --init
# on the Linux GPU box, inside the container; data/ and pretrained/ live under third_party/ViDAR
reference/vidar/train.sh front3 projects/configs/vidar_pretrain/nusc_1_8_subset/vidar_1_8_nusc_1future.py 8
```
