#!/usr/bin/env python3
"""Epoch-time / budget calculator for training several BEV models on a nuScenes slice, 1x Colab A100.

Throughputs below are PRIORS, not measurements. Replace them with real numbers from a 150-iteration
benchmark (see README in the plan) via --measured name=samples_per_sec. Re-run whenever a number changes.

  python budget.py
  python budget.py --measured "SimpleBEV-cam=1.9" --measured "BEVFormer-tiny=3.4" --units-per-hour 6.8
"""

import argparse

SAMPLES_PER_SCENE = 28130 / 700  # official nuScenes train split: ~40.2 keyframes / scene

# name, A100 samples/s prior (bf16, loader not limiting), min epochs on slice (prior), basis
MODELS = [
    (
        "SimpleBEV-cam",
        2.5,
        20,
        "R50 224x400. Anchor: paper reports ~1 sample/s/A100 for R101 448x800 (40 samples in ~5 s on 8 A100)",
    ),
    ("SimpleBEV-cam+radar", 2.3, 20, "as above + radar BEV branch"),
    ("BEVFormer-tiny", 3.0, 20, "R50, 800x450, 50x50 BEV queries; assumed"),
    (
        "BEVFormer-small",
        1.0,
        12,
        "R101-DCN, larger BEV grid; assumed, pretrained backbone => fewer epochs",
    ),
    (
        "ViDAR-pretrain",
        0.5,
        12,
        "BEVFormer-small encoder + future decoder, 5-frame history; assumed",
    ),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--slices", default="50,100,200", help="scene counts to compare")
    ap.add_argument(
        "--units-per-hour",
        type=float,
        default=5.4,
        help="Colab A100-40GB burn rate (check the live meter)",
    )
    ap.add_argument("--usd-per-unit", type=float, default=0.10)
    ap.add_argument("--measured", action="append", default=[], help='"Model name=samples_per_sec"')
    a = ap.parse_args()

    meas = {k.strip(): float(v) for k, v in (m.rsplit("=", 1) for m in a.measured)}
    models = []
    for name, sps, ep, _note in MODELS:
        src = "measured" if name in meas else "prior"
        models.append((name, meas.get(name, sps), ep, src))

    for n_scenes in [int(x) for x in a.slices.split(",")]:
        n = round(n_scenes * SAMPLES_PER_SCENE)
        print(f"\n=== slice: {n_scenes} scenes = {n:,} samples ({n_scenes / 700:.0%} of train) ===")
        print(
            f"{'model':<20}{'s/s':>6}{'src':>9}{'epoch min':>11}{'epochs':>8}{'hours':>8}{'units':>8}{'USD':>7}"
        )
        th = tu = 0.0
        for name, sps, ep, src in models:
            epoch_min = n / sps / 60
            hours = ep * epoch_min / 60
            units = hours * a.units_per_hour
            th += hours
            tu += units
            print(
                f"{name:<20}{sps:>6.2f}{src:>9}{epoch_min:>11.1f}{ep:>8}{hours:>8.1f}{units:>8.0f}{units * a.usd_per_unit:>7.0f}"
            )
        print(
            f"{'TOTAL (5 models)':<20}{'':>6}{'':>9}{'':>11}{'':>8}{th:>8.1f}{tu:>8.0f}{tu * a.usd_per_unit:>7.0f}"
        )
        print(
            f"  = {tu / 100:.1f}x a 100-unit Colab Pro allotment, {tu / 600:.2f}x a 600-unit Pro+ allotment (plan sizes: verify on the pricing page)"
        )


if __name__ == "__main__":
    main()
