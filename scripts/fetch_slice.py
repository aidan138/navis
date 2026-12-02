"""Stream nuScenes archives and keep ONLY the files in a list (logic: navis.data.nuscenes_slice.fetch).

Disk needed = size of the extracted subset (~1.3 MB per keyframe sample at original resolution).
Network transfer is the full size of every archive streamed, so run it where bandwidth is good
(Colab: `PYTHONPATH=src python scripts/fetch_slice.py ...`) and cache the result somewhere persistent.

  # 1. file list from select_slice.py:  --filelist files.txt --radar-sweeps [--lidar-sweeps 2]
  # 2. stream the 10 keyframe archives + 10 radar archives from the public Motional bucket
  uv run python scripts/fetch_slice.py --filelist files.txt --out /content/nusc_slice --preset keyframes --preset radar
  # LiDAR sweeps (select_slice.py --lidar-sweeps N; ViDAR pretrain uses 2): add --preset lidar (~135 GB streamed)
  # optional: shrink camera JPEGs while streaming (then make_slice_meta.py --img-size, and set the
  # ViDAR/BEVFormer ida_aug_conf H/W to the new size)
  uv run python scripts/fetch_slice.py ... --img-size 800x450
  # Do NOT --exclude-channels LIDAR_TOP for ViDAR/BEVFormer/UniAD: their create_data drops every scene whose
  # LIDAR_TOP file is missing (get_available_scenes), and ViDAR's targets are LiDAR.
  # nuScenes CAN bus (BEVFormer/UniAD/ViDAR need it): downloads the 0.78 GB zip temporarily, keeps slice scenes only
  uv run python scripts/fetch_slice.py --can-bus --slice slice.json --out /content/nusc_slice

Archives may also be local .tgz paths or any http(s) URL (--archive). Respect the nuScenes terms of use.
"""

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

from navis.data.nuscenes_slice import (
    CAN_BUS_URL,
    PRESETS,
    extract_with_retries,
    fetch_can_bus,
    missing_files,
    read_file_list,
)


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--filelist")
    ap.add_argument("--out", required=True)
    ap.add_argument("--preset", action="append", default=[], choices=list(PRESETS))
    ap.add_argument("--archive", action="append", default=[], help="extra URL or local .tgz")
    ap.add_argument("--img-size", help="WxH to shrink camera JPEGs while streaming, e.g. 800x450")
    ap.add_argument("--quality", type=int, default=90)
    ap.add_argument(
        "--exclude-channels",
        nargs="*",
        default=[],
        help="channels no model needs (not LIDAR_TOP, see above)",
    )
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--retries", type=int, default=3)
    ap.add_argument("--can-bus", action="store_true")
    ap.add_argument("--slice", default="slice.json")
    ap.add_argument(
        "--can-bus-url", default=CAN_BUS_URL, help="override (URL or local path), e.g. for testing"
    )
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    if a.can_bus:
        with open(a.slice) as f:
            sl = json.load(f)
        scenes = sl["train_scenes"] + sl["val_scenes"]
        n = fetch_can_bus(scenes, a.out, a.can_bus_url)
        print(f"can_bus: extracted {n} files for {len(scenes)} scenes")
        if not a.filelist:
            return
    if not a.filelist:
        sys.exit("--filelist required")

    archives = [u for p in a.preset for u in PRESETS[p]] + a.archive
    if not archives:
        sys.exit("give --preset and/or --archive")
    size = tuple(int(x) for x in a.img_size.lower().split("x")) if a.img_size else None
    wanted = read_file_list(a.filelist, set(a.exclude_channels))
    print(f"{len(wanted):,} wanted files, {len(archives)} archives, {a.workers} parallel streams")

    t0 = time.time()
    failed = []
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        futures = [
            ex.submit(extract_with_retries, s, wanted, a.out, size, a.quality, a.retries)
            for s in archives
        ]
        for fut in futures:
            r = fut.result()
            print(
                f"{r.tag}: kept {r.kept:,} files ({r.new_bytes / 1e6:,.0f} MB new) from {r.members:,} members "
                f"in {r.seconds:.0f}s" + (f"  FAILED: {r.error}" if r.error else "")
            )
            if r.error:
                failed.append(r.tag)

    missing = missing_files(wanted, a.out)
    with open(os.path.join(a.out, "missing_files.txt"), "w") as f:
        f.write("\n".join(missing))
    total = sum(
        os.path.getsize(os.path.join(dp, fn)) for dp, _, fns in os.walk(a.out) for fn in fns
    )
    print(
        f"done in {time.time() - t0:.0f}s: {len(wanted) - len(missing):,}/{len(wanted):,} files present, "
        f"{total / 1e9:.2f} GB on disk"
    )
    if missing:
        print(
            f"MISSING {len(missing):,} files (see missing_files.txt). Likely a failed archive"
            f"{' (' + ', '.join(failed) + ')' if failed else ''} or a preset not passed "
            "(radar sweeps live in the radar archives, lidar sweeps in the lidar archives)."
        )
        sys.exit(1)


if __name__ == "__main__":
    main()
