"""Adapt a 6-camera ViDAR/BEVFormer checkpoint to a camera rig by slicing ``cams_embeds`` rows.

python reference/vidar/vidar_ext/tools/slice_ckpt.py --ckpt in.pth --rig configs/rigs/front3.yaml --out out.pth
"""

import argparse

import torch
import yaml

# Order used by tools/create_data.py, so it is the row order of 6-cam cams_embeds.
NUSCENES_CAMERAS = (
    "CAM_FRONT",
    "CAM_FRONT_RIGHT",
    "CAM_FRONT_LEFT",
    "CAM_BACK",
    "CAM_BACK_LEFT",
    "CAM_BACK_RIGHT",
)


def slice_state_dict(state_dict, cameras):
    """Keep the cams_embeds rows of ``cameras`` in canonical nuScenes order. Returns #keys sliced."""
    idx = sorted(NUSCENES_CAMERAS.index(c) for c in cameras)
    hits = 0
    for k, v in state_dict.items():
        if k.endswith("cams_embeds") and v.shape[0] == len(NUSCENES_CAMERAS):
            state_dict[k] = v[idx].clone()
            hits += 1
    return hits


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--rig", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args()

    with open(args.rig) as f:
        cameras = yaml.safe_load(f)["cameras"]
    ckpt = torch.load(args.ckpt, map_location="cpu")
    sd = ckpt.get("state_dict", ckpt)
    hits = slice_state_dict(sd, cameras)
    torch.save(ckpt, args.out)
    print(f"sliced {hits} cams_embeds tensor(s) to {len(cameras)} cameras -> {args.out}")


if __name__ == "__main__":
    main()
