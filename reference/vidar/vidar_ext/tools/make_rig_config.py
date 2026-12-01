"""Turn a ViDAR config + a navis camera rig into a runnable mmcv config.

    python ../../reference/vidar/vidar_ext/tools/make_rig_config.py \
        --base projects/configs/vidar_pretrain/nusc_1_8_subset/vidar_1_8_nusc_1future.py \
        --rig ../../configs/rigs/front3.yaml \
        --out ../../reference/vidar/vidar_ext/configs/generated/x.py

Run from the ViDAR root (base configs use relative paths) with ``reference/vidar`` on PYTHONPATH;
``reference/vidar/train.sh`` does both.
"""

import argparse

import yaml
from mmcv import Config

NUM_CAMS_TYPES = {
    "PerceptionTransformer",
    "PerceptionTransformerV2",
    "PerceptionTransformerBEVEncoder",
    "SpatialCrossAttention",
}
SUPPORTED_DATASETS = {"NuScenesViDARDatasetV1"}


def set_num_cams(node, n):
    """Recursively set num_cams on every module whose constructor takes it. Returns #nodes hit."""
    hits = 0
    if isinstance(node, dict):
        if node.get("type") in NUM_CAMS_TYPES:
            node["num_cams"] = n
            hits += 1
        for v in node.values():
            hits += set_num_cams(v, n)
    elif isinstance(node, (list, tuple)):
        for v in node:
            hits += set_num_cams(v, n)
    return hits


def make_rig_config(base, cameras):
    cfg = Config.fromfile(base)
    n = len(cameras)

    if set_num_cams(cfg.model, n) == 0:
        raise RuntimeError(f"no num_cams-bearing module found in {base}")
    if cfg.model.type == "ViDAR":
        cfg.model.type = "ViDARSubset"

    for split in ("train", "val", "test"):
        ds = cfg.data[split]
        if ds.type not in SUPPORTED_DATASETS:
            raise NotImplementedError(f"data.{split}.type={ds.type} has no camera-subset variant")
        ds.type = "NuScenesViDARSubsetDataset"
        ds.camera_names = list(cameras)

    cfg.custom_imports = dict(imports=["vidar_ext"], allow_failed_imports=False)
    return cfg


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base", required=True)
    p.add_argument("--rig", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args()

    with open(args.rig) as f:
        rig = yaml.safe_load(f)
    make_rig_config(args.base, rig["cameras"]).dump(args.out)
    print(f"wrote {args.out} ({rig['name']}: {len(rig['cameras'])} cameras)")


if __name__ == "__main__":
    main()
