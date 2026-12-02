"""A light, devkit-free reader of nuScenes metadata tables for data loaders.

Reproduces the geometry of mmdet3d / BEVFormer / ViDAR ``create_data`` (``nuscenes_converter``):
sensor -> LiDAR transforms go through each record's *own* ego pose (``obtain_sensor2top``), and the
CAN bus vector is built like ``_get_can_bus_info``. All matrices here are column-vector 4x4
(``p_out = M @ [x, y, z, 1]``), float64.
"""

from __future__ import annotations

import json
import os
from collections.abc import Collection, Sequence
from functools import lru_cache
from typing import Any

import numpy as np

from navis.data.nuscenes_slice.scenes import Row, load_table

# nuScenes CAN bus API: these scenes have no CAN bus data (``NuScenesCanBus.get_messages`` raises).
CAN_BUS_BLACKLIST = frozenset(
    {161, 162, 163, 164, 165, 166, 167, 168, 170, 171, 172, 173, 174, 175, 176}
    | {309, 310, 311, 312, 313, 314}
)


def quaternion_to_matrix(q: Sequence[float]) -> np.ndarray:
    """Rotation matrix of a (w, x, y, z) quaternion (normalized first, as pyquaternion does)."""
    w, x, y, z = np.asarray(q, dtype=np.float64) / np.linalg.norm(q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def transform_matrix(translation: Sequence[float], rotation: Sequence[float]) -> np.ndarray:
    """4x4 from a translation and a (w, x, y, z) quaternion."""
    m = np.eye(4)
    m[:3, :3] = quaternion_to_matrix(rotation)
    m[:3, 3] = translation
    return m


def yaw_degrees(rotation: Sequence[float]) -> float:
    """Heading in [0, 360) degrees, as BEVFormer's ``get_data_info`` writes into ``can_bus[-1]``."""
    v = quaternion_to_matrix(rotation) @ np.array([1.0, 0.0, 0.0])
    angle = float(np.degrees(np.arctan2(v[1], v[0])))
    return angle + 360.0 if angle < 0 else angle


def can_bus_vector(messages: Sequence[dict[str, Any]] | None, timestamp: int) -> np.ndarray:
    """18-d CAN bus vector at ``timestamp`` (us), exactly as upstream ``_get_can_bus_info``.

    pos (3) + orientation (4) of the last pose message not after ``timestamp``, then accel (3),
    rotation_rate (3) and vel (3), then two zeros. Upstream reads those 9 values from the loop
    variable, i.e. the first message *after* ``timestamp`` (or the last message); kept for parity.
    """
    if not messages:
        return np.zeros(18)
    last_pose = messages[0]
    pose = messages[0]
    for pose in messages:
        if pose["utime"] > timestamp:
            break
        last_pose = pose
    rest = [k for k in last_pose if k not in ("utime", "pos", "orientation")]
    values = [*last_pose["pos"], *last_pose["orientation"]]
    for k in rest:
        values.extend(pose[k])
    values.extend([0.0, 0.0])
    return np.asarray(values, dtype=np.float64)


class NuScenesDB:
    """Indexes the tables of one nuScenes version (or a slice made by ``make_slice_meta.py``).

    Only LIDAR_TOP and camera sample_data are indexed (radar is not needed by camera/LiDAR loaders).
    """

    def __init__(
        self, dataroot: str, version: str = "v1.0-trainval", can_bus_root: str | None = None
    ) -> None:
        self.dataroot = dataroot
        self.version = version
        self.can_bus_root = dataroot if can_bus_root is None else can_bus_root  # holds can_bus/
        sensors = {s["token"]: s["channel"] for s in load_table(dataroot, version, "sensor")}
        self.calibrated_sensor = {
            c["token"]: c for c in load_table(dataroot, version, "calibrated_sensor")
        }
        self._channel = {t: sensors[c["sensor_token"]] for t, c in self.calibrated_sensor.items()}
        self.ego_pose = {e["token"]: e for e in load_table(dataroot, version, "ego_pose")}
        self.scene = {s["token"]: s for s in load_table(dataroot, version, "scene")}
        self.scene_by_name = {s["name"]: s for s in self.scene.values()}
        self.sample = {s["token"]: s for s in load_table(dataroot, version, "sample")}
        self.sample_data: dict[str, Row] = {}
        self.keyframe: dict[tuple[str, str], Row] = {}  # (sample token, channel) -> record
        for r in load_table(dataroot, version, "sample_data"):
            ch = self._channel[r["calibrated_sensor_token"]]
            if ch != "LIDAR_TOP" and not ch.startswith("CAM_"):
                continue
            r["channel"] = ch
            self.sample_data[r["token"]] = r
            if r["is_key_frame"]:
                self.keyframe[(r["sample_token"], ch)] = r

    # ------------------------------------------------------------------------------ structure
    def scene_samples(self, scene_name: str) -> list[Row]:
        """Samples of a scene in time order (following the ``next`` chain)."""
        out, tok = [], self.scene_by_name[scene_name]["first_sample_token"]
        while tok:
            out.append(self.sample[tok])
            tok = self.sample[tok]["next"]
        return out

    def scenes_in_order(self, names: Collection[str]) -> list[str]:
        """``names`` in scene-table order (upstream info files follow the table order)."""
        wanted = set(names)
        missing = wanted - set(self.scene_by_name)
        if missing:
            raise KeyError(f"{len(missing)} scenes not in {self.version}: {sorted(missing)[:5]}")
        return [s["name"] for s in self.scene.values() if s["name"] in wanted]

    def get(self, sample_token: str, channel: str) -> Row:
        return self.keyframe[(sample_token, channel)]

    def path(self, sd: Row) -> str:
        return os.path.join(self.dataroot, sd["filename"])

    def sweeps(self, lidar_sd: Row, n: int) -> list[Row]:
        """Up to ``n`` previous LiDAR records, nearest first (the ``prev`` walk of ``create_data``)."""
        out: list[Row] = []
        cur = lidar_sd
        while len(out) < n and cur["prev"]:
            cur = self.sample_data[cur["prev"]]
            out.append(cur)
        return out

    # ------------------------------------------------------------------------------ geometry
    def sensor2ego(self, sd: Row) -> np.ndarray:
        c = self.calibrated_sensor[sd["calibrated_sensor_token"]]
        return transform_matrix(c["translation"], c["rotation"])

    def ego2global(self, sd: Row) -> np.ndarray:
        e = self.ego_pose[sd["ego_pose_token"]]
        return transform_matrix(e["translation"], e["rotation"])

    def sensor2global(self, sd: Row) -> np.ndarray:
        return self.ego2global(sd) @ self.sensor2ego(sd)

    def sensor_to_lidar(self, sd: Row, lidar_sd: Row) -> np.ndarray:
        """``sd``'s sensor frame -> the keyframe LiDAR frame, via both records' own ego poses."""
        return np.linalg.inv(self.sensor2global(lidar_sd)) @ self.sensor2global(sd)

    def intrinsic(self, sd: Row) -> np.ndarray:
        return np.asarray(self.calibrated_sensor[sd["calibrated_sensor_token"]]["camera_intrinsic"])

    # ------------------------------------------------------------------------------ CAN bus
    def can_bus(self, scene_name: str, timestamp: int) -> np.ndarray:
        """Raw 18-d CAN bus vector (zeros if the scene has no CAN bus data, as upstream)."""
        return can_bus_vector(self._pose_messages(scene_name), timestamp)

    @lru_cache(maxsize=64)  # noqa: B019  (one DB per dataset; scenes are few)
    def _pose_messages(self, scene_name: str) -> tuple[dict[str, Any], ...] | None:
        if int(scene_name[-4:]) in CAN_BUS_BLACKLIST:
            return None
        path = os.path.join(self.can_bus_root, "can_bus", f"{scene_name}_pose.json")
        if not os.path.exists(path):
            return None
        with open(path) as f:
            return tuple(json.load(f))
