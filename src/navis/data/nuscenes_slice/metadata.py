"""Metadata-only nuScenes slices that the official devkit loads like any other version.

Same trick the devkit authors used for v1.0-mini: filter every table down to the chosen scenes and
keep all links consistent. Written as version ``v1.0-trainval`` inside a NEW dataroot, downstream
code (devkit, mmdet3d/BEVFormer/ViDAR ``create_data``, nuScenes eval) runs unmodified on the subset.
"""

from __future__ import annotations

import json
import os
import shutil
from collections.abc import Collection, Iterable, Mapping, Sequence
from typing import Any

from navis.data.nuscenes_slice.scenes import Row, load_table

TABLES = (
    "category",
    "attribute",
    "visibility",
    "instance",
    "sensor",
    "calibrated_sensor",
    "ego_pose",
    "log",
    "scene",
    "sample",
    "sample_data",
    "sample_annotation",
    "map",
)


def keep_sample_data(
    sample_data: Sequence[Row],
    sample_scene: Mapping[str, str],
    keep_scene_tokens: Collection[str],
    radar_sweeps: bool = False,
    lidar_sweeps: int = 0,
) -> list[Row]:
    """The sample_data records a slice keeps; single source of truth for the file list to fetch and
    for the sliced metadata, so the two cannot drift apart.

    Keeps every keyframe of the kept scenes, plus optionally all RADAR sweeps and the ``lidar_sweeps``
    LIDAR_TOP records preceding each LIDAR_TOP keyframe. Multi-sweep loaders walk ``prev`` from the
    keyframe; :func:`slice_tables` cuts ``prev`` after the last kept record, so a loader asking for N
    nearest sweeps sees exactly what it would see on the full dataset.
    """
    rows = [r for r in sample_data if sample_scene.get(r["sample_token"]) in keep_scene_tokens]
    keep = {
        r["token"]
        for r in rows
        if r["is_key_frame"] or (radar_sweeps and r["filename"].startswith("sweeps/RADAR"))
    }
    if lidar_sweeps > 0:
        by_tok = {r["token"]: r for r in sample_data}
        for r in rows:
            if r["is_key_frame"] and r["filename"].startswith("samples/LIDAR_TOP"):
                cur = r
                for _ in range(lidar_sweeps):
                    if not cur["prev"]:
                        break
                    cur = by_tok[cur["prev"]]
                    keep.add(cur["token"])
    return [r for r in rows if r["token"] in keep]


def write_file_list(
    dataroot: str, version: str, slice_: Mapping[str, Any], path: str
) -> tuple[int, int]:
    """Write the dataset-relative file paths of a slice (``build_slice`` output) for fetching.

    Returns (files, keyframe files)."""
    keep = set(slice_["scene_tokens"]["train"]) | set(slice_["scene_tokens"]["val"])
    smp = {x["token"]: x["scene_token"] for x in load_table(dataroot, version, "sample")}
    rule = slice_.get("sample_data", {})
    rows = keep_sample_data(
        load_table(dataroot, version, "sample_data"),
        smp,
        keep,
        rule.get("radar_sweeps", False),
        rule.get("lidar_sweeps", 0),
    )
    with open(path, "w") as f:
        f.writelines(r["filename"] + "\n" for r in rows)
    return len(rows), sum(r["is_key_frame"] for r in rows)


def load_tables(dataroot: str, version: str = "v1.0-trainval") -> dict[str, list[Row]]:
    return {n: load_table(dataroot, version, n) for n in TABLES}


def _cut_links(rows: Iterable[Row], kept: Collection[str]) -> None:
    for r in rows:
        r["prev"] = r["prev"] if r["prev"] in kept else ""
        r["next"] = r["next"] if r["next"] in kept else ""


def slice_tables(
    tables: Mapping[str, list[Row]],
    scene_names: Collection[str],
    radar_sweeps: bool = False,
    lidar_sweeps: int = 0,
    image_size: tuple[int, int] | None = None,
    orig_image_size: tuple[int, int] = (1600, 900),
) -> dict[str, list[Row]]:
    """All 13 tables reduced to ``scene_names`` with consistent links.

    ``image_size`` (W, H): camera JPEGs were shrunk to this, so camera intrinsics and sample_data
    width/height are rescaled from ``orig_image_size``. Rows are modified in place (no copy of the
    multi-GB tables); reload ``tables`` before reusing them.
    """
    scenes = [s for s in tables["scene"] if s["name"] in scene_names]
    if len(scenes) != len(set(scene_names)):
        missing = set(scene_names) - {s["name"] for s in scenes}
        raise KeyError(f"{len(missing)} scene names not in source metadata: {sorted(missing)[:5]}")
    scene_tok = {s["token"] for s in scenes}
    log_tok = {s["log_token"] for s in scenes}
    samples = [s for s in tables["sample"] if s["scene_token"] in scene_tok]
    sample_tok = {s["token"] for s in samples}

    sample_scene = {s["token"]: s["scene_token"] for s in samples}
    sd = keep_sample_data(
        tables["sample_data"], sample_scene, scene_tok, radar_sweeps, lidar_sweeps
    )
    _cut_links(sd, {r["token"] for r in sd})  # chains end at dropped sweeps
    _cut_links(samples, sample_tok)

    anns = [r for r in tables["sample_annotation"] if r["sample_token"] in sample_tok]
    _cut_links(anns, {r["token"] for r in anns})
    inst_tok = {r["instance_token"] for r in anns}
    ego_tok = {r["ego_pose_token"] for r in sd}
    cs_tok = {r["calibrated_sensor_token"] for r in sd}
    css = [r for r in tables["calibrated_sensor"] if r["token"] in cs_tok]

    if image_size is not None:
        (ow, oh), (nw, nh) = orig_image_size, image_size
        sx, sy = nw / ow, nh / oh
        for c in css:
            k = c.get("camera_intrinsic")
            if k:
                k[0] = [v * sx for v in k[0]]
                k[1] = [v * sy for v in k[1]]
        for r in sd:
            if r["filename"].startswith(("samples/CAM_", "sweeps/CAM_")):
                r["width"], r["height"] = nw, nh

    return {
        "category": tables["category"],
        "attribute": tables["attribute"],
        "visibility": tables["visibility"],
        "sensor": tables["sensor"],
        "map": tables["map"],  # log_tokens of dropped logs are harmless to the devkit
        "instance": [r for r in tables["instance"] if r["token"] in inst_tok],
        "calibrated_sensor": css,
        "ego_pose": [r for r in tables["ego_pose"] if r["token"] in ego_tok],
        "log": [r for r in tables["log"] if r["token"] in log_tok],
        "scene": scenes,
        "sample": samples,
        "sample_data": sd,
        "sample_annotation": anns,
    }


def write_tables(
    tables: Mapping[str, list[Row]], out_root: str, version: str = "v1.0-trainval"
) -> str:
    od = os.path.join(out_root, version)
    os.makedirs(od, exist_ok=True)
    for n, rows in tables.items():
        with open(os.path.join(od, n + ".json"), "w") as f:
            json.dump(rows, f, separators=(",", ":"))
    return od


def link_maps(src_root: str, out_root: str, copy: bool = False) -> str:
    """Make ``src_root/maps`` available as ``out_root/maps`` (the devkit asserts every map mask
    exists when constructing ``NuScenes``). Symlinks unless ``copy`` or symlinks are not permitted
    (Windows without admin / Developer Mode). Returns 'exists', 'symlinked' or 'copied'."""
    src, dst = os.path.join(src_root, "maps"), os.path.join(out_root, "maps")
    if not os.path.isdir(src):
        raise FileNotFoundError(
            f"no maps/ under {src_root}; it ships in v1.0-trainval_meta.tgz (or v1.0-mini.tgz)"
        )
    if os.path.lexists(dst):
        return "exists"
    if not copy:
        try:
            os.symlink(os.path.abspath(src), dst, target_is_directory=True)
            return "symlinked"
        except OSError:
            pass
    shutil.copytree(src, dst)
    return "copied"


def filter_infos(infos: Any, scene_tokens: Collection[str]) -> Any:
    """Keep only samples of ``scene_tokens`` in a BEVFormer/ViDAR/UniAD info pickle, either
    ``{"infos": [...], "metadata": ...}`` or a bare list of per-sample dicts with ``scene_token``."""
    rows = infos["infos"] if isinstance(infos, dict) else infos
    kept = [i for i in rows if i["scene_token"] in scene_tokens]
    return dict(infos, infos=kept) if isinstance(infos, dict) else kept
