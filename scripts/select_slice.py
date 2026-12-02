"""Pick the smallest representative scene-level slice of nuScenes (logic: navis.data.nuscenes_slice).

Needs only the metadata JSON (v1.0-trainval_meta), not the sensor blobs. Run with the navis env
(`uv run python scripts/...`; on Colab: `PYTHONPATH=src python scripts/...`).

  uv run python scripts/select_slice.py --dataroot /content/nuscenes --sweep
  uv run python scripts/select_slice.py --dataroot /content/nuscenes --n-train 100 --n-val 30 \
      --out slice.json --filelist files.txt --radar-sweeps --lidar-sweeps 2
  uv run python scripts/select_slice.py --filter-infos nuscenes_infos_temporal_train.pkl train_slice.pkl \
      --slice slice.json --split train
"""

import argparse
import json
import pickle
import sys

from navis.data.nuscenes_slice import (
    build_slice,
    filter_infos,
    load_scene_stats,
    official_split,
    select_scenes,
    slice_metrics,
    write_file_list,
)


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--dataroot")
    ap.add_argument("--version", default="v1.0-trainval")
    ap.add_argument(
        "--split-file",
        help='JSON {"train":[scene names],"val":[...]}; default: devkit official split',
    )
    ap.add_argument("--n-train", type=int, default=100)
    ap.add_argument("--n-val", type=int, default=30)
    ap.add_argument(
        "--boost", type=float, default=1.0, help="weight for night/rain strata (1.0 = proportional)"
    )
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--sweep", action="store_true", help="report coverage metrics for several slice sizes"
    )
    ap.add_argument("--sizes", default="10,25,50,75,100,150,200,300")
    ap.add_argument("--max-jsd", type=float, default=0.005)
    ap.add_argument("--max-tv", type=float, default=0.06)
    ap.add_argument(
        "--min-instances", type=int, default=100, help="distinct objects required for every class"
    )
    ap.add_argument(
        "--nested",
        help='e.g. "200,100,50": each smaller slice is a stratified subset of the next larger one '
        "(escalate 50->100->200 without re-extracting data)",
    )
    ap.add_argument(
        "--filelist",
        help="write file paths of the chosen train+val scenes (input for fetch_slice.py)",
    )
    ap.add_argument(
        "--radar-sweeps",
        action="store_true",
        help="also keep non-keyframe RADAR sweeps (multi-sweep radar models)",
    )
    ap.add_argument(
        "--lidar-sweeps",
        type=int,
        default=0,
        help="also keep the N LIDAR_TOP sweeps before each keyframe (ViDAR pretrain uses 2); "
        "fetch them with fetch_slice.py --preset lidar (~135 GB streamed)",
    )
    ap.add_argument(
        "--val-greedy",
        action="store_true",
        help="pick val scenes with the class-greedy picker too (default: stratified random, which keeps "
        "the val metric unbiased; the greedy picker over-represents crowded scenes)",
    )
    ap.add_argument("--out", default="slice.json")
    ap.add_argument("--filter-infos", nargs=2, metavar=("IN_PKL", "OUT_PKL"))
    ap.add_argument("--slice", default="slice.json")
    ap.add_argument("--split", default="train", choices=["train", "val"])
    a = ap.parse_args()

    if a.filter_infos:
        with open(a.slice) as f:
            keep = set(json.load(f)["scene_tokens"][a.split])
        with open(a.filter_infos[0], "rb") as f:
            d = pickle.load(f)
        n_in = len(d["infos"] if isinstance(d, dict) else d)
        d = filter_infos(d, keep)
        with open(a.filter_infos[1], "wb") as f:
            pickle.dump(d, f)
        print(f"kept {len(d['infos'] if isinstance(d, dict) else d)}/{n_in} samples")
        return

    if not a.dataroot:
        sys.exit("--dataroot required")
    table = load_scene_stats(a.dataroot, a.version)
    split = official_split(a.split_file)
    train = [table[n] for n in split["train"] if n in table]
    val = [table[n] for n in split["val"] if n in table]
    print(
        f"pool: {len(train)} train scenes ({sum(s.num_samples for s in train)} samples), {len(val)} val scenes"
    )

    if a.sweep:
        print(
            f"{'N':>4} {'samples':>8} {'frac':>5} {'strataTV':>8} {'classJSD':>9} {'density':>7} "
            f"{'minInst':>7} {'rarest':>22} {'logs':>5}"
        )
        rec = None
        for n in [int(x) for x in a.sizes.split(",")]:
            m = slice_metrics(train, select_scenes(train, n, a.boost, seed=a.seed))
            ok = (
                m["class_jsd"] <= a.max_jsd
                and m["strata_tv"] <= a.max_tv
                and m["min_class_instances"] >= a.min_instances
            )
            if ok and rec is None:
                rec = n
            print(
                f"{n:>4} {m['samples']:>8} {m['frac_of_pool']:>5} {m['strata_tv']:>8} {m['class_jsd']:>9} "
                f"{m['ann_per_sample_ratio']:>7} {m['min_class_instances']:>7} {m['rarest_class']:>22} "
                f"{m['logs']:>5} {'<- meets thresholds' if ok else ''}"
            )
        print(
            f"\nsmallest N meeting thresholds (JSD<={a.max_jsd}, TV<={a.max_tv}, "
            f">= {a.min_instances} distinct objects/class): {rec}"
        )
        return

    out = build_slice(
        train,
        val,
        n_train=a.n_train,
        tiers=[int(x) for x in a.nested.split(",")] if a.nested else None,
        n_val=a.n_val,
        boost=a.boost,
        seed=a.seed,
        radar_sweeps=a.radar_sweeps,
        lidar_sweeps=a.lidar_sweeps,
        val_greedy=a.val_greedy,
    )
    if a.filelist:
        n, n_key = write_file_list(a.dataroot, a.version, out, a.filelist)
        print(f"wrote {n} file paths ({n_key} keyframe, {n - n_key} sweep) to {a.filelist}")
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out["report"], indent=1))
    print("strata:", out["strata_train"])
    print("wrote", a.out)


if __name__ == "__main__":
    main()
