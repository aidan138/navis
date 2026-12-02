"""Statistics for exploring a slice against the pool it came from (plots live in the notebooks)."""

from __future__ import annotations

import math
import os
from collections import Counter, defaultdict
from dataclasses import dataclass

import numpy as np

from navis.data.nuscenes_slice.scenes import load_table


@dataclass
class SceneMotion:
    """Ego motion of one scene from its LIDAR_TOP keyframe poses (2 Hz)."""

    name: str
    location: str
    xy: np.ndarray  # [T, 2] global ego positions, meters
    speed: np.ndarray  # [T-1] m/s between keyframes
    yaw_rate: np.ndarray  # [T-1] rad/s, wrapped to (-pi, pi]

    @property
    def stationary_frac(self) -> float:
        """Share of keyframe intervals with the ego below 0.5 m/s."""
        return float((self.speed < 0.5).mean()) if len(self.speed) else 0.0


def _yaw(q: list[float]) -> float:
    w, x, y, z = q
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def scene_motion(dataroot: str, version: str = "v1.0-trainval") -> dict[str, SceneMotion]:
    """``{scene name: SceneMotion}`` from the metadata tables only."""
    channel = {s["token"]: s["channel"] for s in load_table(dataroot, version, "sensor")}
    lidar_cs = {
        c["token"]
        for c in load_table(dataroot, version, "calibrated_sensor")
        if channel[c["sensor_token"]] == "LIDAR_TOP"
    }
    pose = {e["token"]: e for e in load_table(dataroot, version, "ego_pose")}
    sample_scene = {s["token"]: s["scene_token"] for s in load_table(dataroot, version, "sample")}
    per_scene: dict[str, list[tuple[int, dict]]] = defaultdict(list)
    for r in load_table(dataroot, version, "sample_data"):
        if r["is_key_frame"] and r["calibrated_sensor_token"] in lidar_cs:
            per_scene[sample_scene[r["sample_token"]]].append(
                (r["timestamp"], pose[r["ego_pose_token"]])
            )
    loc = {lg["token"]: lg["location"] for lg in load_table(dataroot, version, "log")}
    out = {}
    for s in load_table(dataroot, version, "scene"):
        recs = sorted(per_scene.get(s["token"], []), key=lambda x: x[0])
        if not recs:
            continue
        t = np.array([r[0] for r in recs]) / 1e6
        xy = np.array([r[1]["translation"][:2] for r in recs])
        yaw = np.array([_yaw(r[1]["rotation"]) for r in recs])
        dt = np.maximum(np.diff(t), 1e-6)
        dyaw = (np.diff(yaw) + math.pi) % (2 * math.pi) - math.pi
        out[s["name"]] = SceneMotion(
            name=s["name"],
            location=loc[s["log_token"]],
            xy=xy,
            speed=np.linalg.norm(np.diff(xy, axis=0), axis=1) / dt,
            yaw_rate=dyaw / dt,
        )
    return out


def channel_usage(root: str) -> dict[str, tuple[int, int]]:
    """``{"samples/CAM_FRONT": (files, bytes), ...}`` for a fetched slice."""
    out: Counter[str] = Counter()
    nbytes: Counter[str] = Counter()
    for top in ("samples", "sweeps"):
        base = os.path.join(root, top)
        if not os.path.isdir(base):
            continue
        for ch in sorted(os.listdir(base)):
            for dp, _, fns in os.walk(os.path.join(base, ch)):
                for fn in fns:
                    out[f"{top}/{ch}"] += 1
                    nbytes[f"{top}/{ch}"] += os.path.getsize(os.path.join(dp, fn))
    return {k: (out[k], nbytes[k]) for k in sorted(out)}
