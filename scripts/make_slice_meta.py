"""Write a metadata-only nuScenes slice that the devkit loads like any other version
(logic: navis.data.nuscenes_slice.metadata).

Name the output version v1.0-trainval inside a NEW dataroot and downstream code (devkit, mmdet3d /
BEVFormer / ViDAR create_data, nuScenes eval) runs unmodified. Which sweeps are kept comes from
slice.json (select_slice.py --radar-sweeps / --lidar-sweeps), matching the fetched file list.

  uv run python scripts/make_slice_meta.py --src-root /content/nusc_meta --slice slice.json \
      --out-root /content/nusc_slice --verify
  # if camera JPEGs were shrunk by fetch_slice.py --img-size 800x450 (rescales intrinsics + width/height):
  uv run python scripts/make_slice_meta.py ... --img-size 800x450
"""

import argparse
import json
import os
import sys
from collections import Counter

from navis.data.nuscenes_slice import link_maps, load_tables, slice_tables, write_tables


def _wh(s: str) -> tuple[int, int]:
    w, h = (int(x) for x in s.lower().split("x"))
    return w, h


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--src-root", required=True, help="dir containing the full v1.0-trainval/ metadata tables"
    )
    ap.add_argument("--src-version", default="v1.0-trainval")
    ap.add_argument("--slice", default="slice.json")
    ap.add_argument("--splits", nargs="*", default=["train", "val"])
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--version-name", default="v1.0-trainval")
    ap.add_argument("--orig-size", default="1600x900")
    ap.add_argument("--img-size", help="WxH the camera JPEGs were shrunk to")
    ap.add_argument("--copy-maps", action="store_true", help="copy maps/ instead of symlinking it")
    ap.add_argument("--verify", action="store_true")
    a = ap.parse_args()

    with open(a.slice) as f:
        sl = json.load(f)
    names = {n for sp in a.splits for n in sl[f"{sp}_scenes"]}
    sd_cfg = sl.get("sample_data", {"radar_sweeps": False, "lidar_sweeps": 0})
    print(f"sample_data rule from slice: {sd_cfg}")

    try:
        out = slice_tables(
            load_tables(a.src_root, a.src_version),
            names,
            radar_sweeps=sd_cfg["radar_sweeps"],
            lidar_sweeps=sd_cfg["lidar_sweeps"],
            image_size=_wh(a.img_size) if a.img_size else None,
            orig_image_size=_wh(a.orig_size),
        )
    except KeyError as e:
        sys.exit(str(e))
    od = write_tables(out, a.out_root, a.version_name)
    try:
        print("maps/:", link_maps(a.src_root, a.out_root, copy=a.copy_maps))
    except FileNotFoundError as e:
        print(f"WARNING: {e}; NuScenes() fails until maps/ exists in {a.out_root}")

    sd = out["sample_data"]
    print(
        f"wrote {od}: {len(out['scene'])} scenes, {len(out['sample'])} samples, "
        f"{len(sd)} sample_data, {len(out['sample_annotation'])} annotations"
    )
    print(
        "keyframe channels:",
        dict(Counter(r["filename"].split("/")[1] for r in sd if r["is_key_frame"])),
    )

    if a.verify:
        bad = Counter(
            r["filename"].split("/")[1]
            for r in sd
            if not os.path.exists(os.path.join(a.out_root, r["filename"]))
        )
        print("missing files by channel:", dict(bad) if bad else "none")
        try:
            from nuscenes.nuscenes import NuScenes
        except ImportError:
            print(
                "nuscenes-devkit not installed: skipped SDK load check (pip install nuscenes-devkit)"
            )
            sys.exit(1 if bad else 0)
        nusc = NuScenes(version=a.version_name, dataroot=a.out_root, verbose=False)
        n_ok = sum(
            os.path.exists(nusc.get_sample_data_path(t))
            for s in nusc.sample
            for t in s["data"].values()
        )
        print(
            f"devkit loaded '{a.version_name}': {len(nusc.scene)} scenes, {len(nusc.sample)} samples; "
            f"{n_ok} keyframe files resolvable"
        )
        sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
