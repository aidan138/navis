# Colab runs, 2026-12-07

Executed copies of the three data/eval notebooks plus the eval result file. Code under test: commit `a4a3381`
("added the eval script"). Only Colab's embedded user metadata (display name, Google user id) was removed;
all text outputs and figures are kept. The two larger notebooks are about 2 MB each.

| File | What it is | GPU |
|---|---|---|
| `nuscenes_slice_colab.executed.ipynb` | Setup cell only. It shows a `KeyboardInterrupt` during `pip install nuscenes-devkit`; the slice build and fetch cells were **not** run in this copy. | none |
| `nuscenes_vidar_dataset_colab.executed.ipynb` | Restore shards, load `NuScenesViDARDataset`, geometry/CAN-bus checks, DataLoader throughput, one forward/backward pass. | L4 |
| `vehicle_seg_eval_colab.executed.ipynb` | Vehicle-segmentation eval on 30 val scenes. | T4 |
| `vehicle_seg_vidar_simplebev_small_randinit_20261207-174706.json` | Full eval results of that run (per-sample counts, per-range metrics, maps). | T4 |

## Read these correctly

- **The eval is a pipeline test, not a result.** The model and head are randomly initialised (`checkpoint.random_init: true`).
  IoU 0.0124 is about the always-"vehicle" baseline (vehicle cells are 1.15% of the grid).
- The eval notebook's `DRIVE_DIR`/`RESULTS_DIR` were edited to `CSC 5666 - Final Project/...`, and the dataset notebook's
  restore cell was replaced by a parallel `tar` extraction (9 shards in 3.4 min, versus 715 s for the serial restore
  in the eval notebook). These edits are not in `notebooks/`.
- Measured DataLoader throughput (L4, 12 CPU cores): 0.58 / 1.10 / 2.19 items/s with 0 / 2 / 4 workers.
- One forward/backward pass: peak GPU memory 6.0 GiB; loss finite.
- Eval set: 30 val scenes, 1,205 keyframes, 272 evaluated samples (every 4th keyframe with 4 in-scene history frames).
  The dataset notebook's val set has 1,025 items (257 in its every-4th micro-set), i.e. 6 fewer frames per scene,
  probably because it also requires the 2 future frames (inferred from the counts, not checked in code).
