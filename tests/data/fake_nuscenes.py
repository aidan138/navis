"""A tiny nuScenes with the real table layout and consistent geometry, for the data tests.

Tables (:func:`make_tables`): each scene has ``samples`` keyframes 0.5 s apart; LIDAR_TOP has 3 sweeps
per keyframe interval (20 Hz is 9 in nuScenes); cameras are keyframes only, each with its own
timestamp and ego pose (so loaders must use the camera's pose, as nuScenes requires); RADAR_FRONT
has 1 sweep per interval. ``sample_data`` chains run per channel within a scene.

Geometry: the ego car drives at ``SPEED`` m/s while turning at ``YAW_RATE`` rad/s; the LiDAR is
mounted like nuScenes' (x right, y forward, z up, i.e. rotated -90 deg about z from the ego frame);
cameras look out at the yaws of ``NUSCENES_CAMERAS``. Ground truth here is computed independently of
``navis.data.nuscenes_db`` so tests can check the loader against it.

Files (:func:`write_fake_nuscenes`): every LiDAR record holds the scene's static world points seen
from its own pose, plus ``EGO_BODY_POINTS`` on the car itself (which the ego masks must remove);
camera JPEGs are solid ``CAMERA_COLORS``; ``can_bus/<scene>_pose.json`` has 50 Hz pose messages.
"""

from __future__ import annotations

import json
import math
import os

import numpy as np
from PIL import Image

from navis.data.nuscenes import NUSCENES_CAMERAS
from navis.data.nuscenes_slice import write_tables
from navis.data.nuscenes_slice.metadata import TABLES

VERSION = "v1.0-trainval"
LOCS = ["boston-seaport", "singapore-onenorth"]
DESCR = ["Parked cars, peds", "Night, intersection", "Rain, bus stop", "Wait at light"]
CATS = [
    "vehicle.car",
    "human.pedestrian.adult",
    "vehicle.bus.rigid",
    "human.pedestrian.stroller",
    "vehicle.truck",
]
SPEED, YAW_RATE = 5.0, 0.2
KEYFRAME_US, SWEEP_US = 500_000, 50_000
T0 = 1_533_000_000_000_000  # scene 0 start (us)
LIDAR_TRANSLATION = (0.94, 0.0, 1.84)
CAMERA_COLORS = {
    name: (20 * i + 30, 200 - 20 * i, 90 + 10 * i) for i, (name, *_) in enumerate(NUSCENES_CAMERAS)
}
EGO_BODY_POINTS = np.array([[0.3, 0.5, -1.0], [-0.5, 2.0, -0.5], [0.1, -1.2, -1.5]])  # LiDAR frame
WORLD_POINTS_PER_SCENE = 1500


# ------------------------------------------------------------------------------------- geometry
def rot_z(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def matrix_to_quaternion(m: np.ndarray) -> list[float]:
    """(w, x, y, z) of a rotation matrix."""
    w = math.sqrt(max(0.0, 1 + m[0, 0] + m[1, 1] + m[2, 2])) / 2
    x = math.copysign(math.sqrt(max(0.0, 1 + m[0, 0] - m[1, 1] - m[2, 2])) / 2, m[2, 1] - m[1, 2])
    y = math.copysign(math.sqrt(max(0.0, 1 - m[0, 0] + m[1, 1] - m[2, 2])) / 2, m[0, 2] - m[2, 0])
    z = math.copysign(math.sqrt(max(0.0, 1 - m[0, 0] - m[1, 1] + m[2, 2])) / 2, m[1, 0] - m[0, 1])
    return [w, x, y, z]


def scene_start(sc: int) -> int:
    return T0 + sc * 100_000_000  # 100 s apart


def ego_pose(sc: int, t_us: int) -> np.ndarray:
    """Ego -> global 4x4 at absolute time ``t_us`` in scene ``sc`` (a circular arc)."""
    t = (t_us - scene_start(sc)) / 1e6
    h0 = 0.3 * sc
    h = h0 + YAW_RATE * t
    r = SPEED / YAW_RATE
    m = np.eye(4)
    m[:3, :3] = rot_z(h)
    m[:3, 3] = [
        200.0 * sc + r * (math.sin(h) - math.sin(h0)),
        -r * (math.cos(h) - math.cos(h0)),
        0.0,
    ]
    return m


def lidar2ego() -> np.ndarray:
    m = np.eye(4)
    m[:3, :3] = rot_z(-math.pi / 2)
    m[:3, 3] = LIDAR_TRANSLATION
    return m


def cam2ego(name: str) -> np.ndarray:
    """Camera (x right, y down, z forward) -> ego, looking out at the camera's yaw."""
    yaw = math.radians(dict((n, y) for n, y, _ in NUSCENES_CAMERAS)[name])
    base = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])  # columns: cam x, y, z
    m = np.eye(4)
    m[:3, :3] = rot_z(yaw) @ base
    m[:3, 3] = [1.0 * math.cos(yaw), 1.0 * math.sin(yaw), 1.5]
    return m


def intrinsic(image_hw: tuple[int, int]) -> list[list[float]]:
    s = image_hw[1] / 1600
    return [[1266.0 * s, 0.0, 816.0 * s], [0.0, 1266.0 * s, 491.0 * s], [0.0, 0.0, 1.0]]


def camera_time(sample_time: int, cam_index: int) -> int:
    return sample_time + 5_000 * (cam_index + 1)  # cameras fire a few ms after the LiDAR


def world_points(sc: int) -> np.ndarray:
    """Static global points around scene ``sc``'s path (walls and posts, no ground plane)."""
    rng = np.random.default_rng(sc)
    xy = rng.uniform([-30, -30], [30, 30], size=(WORLD_POINTS_PER_SCENE, 2))
    xy += ego_pose(sc, scene_start(sc) + 2_000_000)[:2, 3]
    xy = xy[np.linalg.norm(xy - ego_pose(sc, scene_start(sc))[:2, 3], axis=1) > 3.0]
    z = rng.uniform(-1.5, 2.0, size=(len(xy), 1))
    return np.concatenate([xy, z], 1)


# ------------------------------------------------------------------------------------- tables
def make_tables(
    n_scenes: int = 16,
    samples: int = 3,
    cameras: tuple[str, ...] = ("CAM_FRONT",),
    image_hw: tuple[int, int] = (900, 1600),
    sweeps_before_first: bool = True,
) -> dict[str, list[dict]]:
    t: dict[str, list[dict]] = {k: [] for k in TABLES}
    t["category"] = [{"token": f"cat{i}", "name": n} for i, n in enumerate(CATS)]
    t["attribute"], t["visibility"] = [{"token": "a0"}], [{"token": "v0"}]
    channels = {"LIDAR_TOP": "lidar", **dict.fromkeys(cameras, "camera"), "RADAR_FRONT": "radar"}
    t["sensor"] = [{"token": f"sen_{c}", "channel": c, "modality": m} for c, m in channels.items()]
    for c in channels:
        m = lidar2ego() if c == "LIDAR_TOP" else cam2ego(c) if c.startswith("CAM") else np.eye(4)
        t["calibrated_sensor"].append(
            {
                "token": f"cs_{c}",
                "sensor_token": f"sen_{c}",
                "translation": m[:3, 3].tolist(),
                "rotation": matrix_to_quaternion(m[:3, :3]),
                "camera_intrinsic": intrinsic(image_hw) if c.startswith("CAM") else [],
            }
        )
    t["log"] = [{"token": f"log{i}", "location": LOCS[i % 2]} for i in range((n_scenes + 1) // 2)]
    t["map"] = [
        {"token": "map0", "log_tokens": [lg["token"] for lg in t["log"]], "filename": "maps/m.png"}
    ]
    for sc in range(n_scenes):
        s_tok = f"scene{sc}"
        smp = [f"s{sc}_{k}" for k in range(samples)]
        times = [scene_start(sc) + 1_000_000 + k * KEYFRAME_US for k in range(samples)]
        t["scene"].append(
            {
                "token": s_tok,
                "name": f"scene-{sc:04d}",
                "log_token": f"log{sc // 2}",
                "description": DESCR[sc % 4],
                "nbr_samples": samples,
                "first_sample_token": smp[0],
                "last_sample_token": smp[-1],
            }
        )
        for k, tok in enumerate(smp):
            t["sample"].append(
                {
                    "token": tok,
                    "scene_token": s_tok,
                    "timestamp": times[k],
                    "prev": smp[k - 1] if k else "",
                    "next": smp[k + 1] if k < samples - 1 else "",
                }
            )
        for chan in channels:
            per_kf = {"LIDAR_TOP": 3, "RADAR_FRONT": 1}.get(chan, 0)
            folder = chan
            recs = []
            for k, tok in enumerate(smp):
                n_sw = per_kf if (k or sweeps_before_first) else 0
                for j in range(per_kf - n_sw, per_kf):
                    ts = times[k] - (per_kf - j) * SWEEP_US
                    recs.append(
                        (
                            f"sd_{chan}_{sc}_{k}_sw{j}",
                            tok,
                            False,
                            f"sweeps/{folder}/{sc}_{k}_{j}.bin",
                            ts,
                        )
                    )
                ext = "jpg" if chan.startswith("CAM") else "bin"
                ts = (
                    camera_time(times[k], cameras.index(chan))
                    if chan.startswith("CAM")
                    else times[k]
                )
                recs.append(
                    (f"sd_{chan}_{sc}_{k}_kf", tok, True, f"samples/{folder}/{sc}_{k}.{ext}", ts)
                )
            for i, (tok, sample_tok, kf, fn, ts) in enumerate(recs):
                is_cam = chan.startswith("CAM")
                t["sample_data"].append(
                    {
                        "token": tok,
                        "sample_token": sample_tok,
                        "is_key_frame": kf,
                        "filename": fn,
                        "timestamp": ts,
                        "ego_pose_token": f"ego_{tok}",
                        "calibrated_sensor_token": f"cs_{chan}",
                        "width": image_hw[1] if is_cam else 0,
                        "height": image_hw[0] if is_cam else 0,
                        "prev": recs[i - 1][0] if i else "",
                        "next": recs[i + 1][0] if i + 1 < len(recs) else "",
                    }
                )
                pose = ego_pose(sc, ts)
                t["ego_pose"].append(
                    {
                        "token": f"ego_{tok}",
                        "timestamp": ts,
                        "translation": pose[:3, 3].tolist(),
                        "rotation": matrix_to_quaternion(pose[:3, :3]),
                    }
                )
        # objects: every scene has cars; scene sc has (sc % 5) pedestrians, odd scenes a bus, all a stroller
        objs = [0] * 4 + [1] * (sc % 5) + [2] * (sc % 2) + [3]
        for o, cat in enumerate(objs):
            inst = f"i{sc}_{o}"
            anns = [f"a{sc}_{o}_{k}" for k in range(samples)]
            t["instance"].append(
                {
                    "token": inst,
                    "category_token": f"cat{cat}",
                    "nbr_annotations": samples,
                    "first_annotation_token": anns[0],
                    "last_annotation_token": anns[-1],
                }
            )
            for k, a in enumerate(anns):
                t["sample_annotation"].append(
                    {
                        "token": a,
                        "sample_token": smp[k],
                        "instance_token": inst,
                        # a box parked 6 m right of the ego's position at that keyframe
                        "translation": [
                            float(v)
                            for v in ego_pose(sc, times[k])[:3, :3] @ [6.0, 3.0 * o, 0.8]
                            + ego_pose(sc, times[k])[:3, 3]
                        ],
                        "size": [1.9, 4.5, 1.6],
                        "rotation": [1.0, 0.0, 0.0, 0.0],
                        "visibility_token": "v0",
                        "attribute_tokens": [],
                        "num_lidar_pts": 10,
                        "num_radar_pts": 0,
                        "prev": anns[k - 1] if k else "",
                        "next": anns[k + 1] if k < samples - 1 else "",
                    }
                )
    return t


# ------------------------------------------------------------------------------------- files
def pose_messages(sc: int, samples: int) -> list[dict]:
    """50 Hz CAN bus pose messages covering the scene; accel/rotation_rate/vel encode the time."""
    out = []
    start = scene_start(sc) + 500_000
    for i in range(int((samples * KEYFRAME_US + 1_000_000) / 20_000)):
        ut = start + i * 20_000
        pose = ego_pose(sc, ut)
        out.append(
            {
                "accel": [ut / 1e6 - T0 / 1e6, 1.0, 2.0],
                "orientation": matrix_to_quaternion(pose[:3, :3]),
                "pos": pose[:3, 3].tolist(),
                "rotation_rate": [3.0, 4.0, float(i)],
                "utime": ut,
                "vel": [6.0, 7.0, 8.0],
            }
        )
    return out


def write_fake_nuscenes(
    root: str,
    n_scenes: int = 3,
    samples: int = 8,
    image_hw: tuple[int, int] = (90, 160),
    can_bus: bool = True,
) -> dict[str, list[dict]]:
    """Tables + files for a loader test; returns the tables."""
    cameras = tuple(n for n, *_ in NUSCENES_CAMERAS)
    tables = make_tables(n_scenes, samples, cameras, image_hw, sweeps_before_first=False)
    write_tables(tables, root, VERSION)
    sample_scene = {s["token"]: int(s["scene_token"][5:]) for s in tables["sample"]}
    for r in tables["sample_data"]:
        path = os.path.join(root, r["filename"])
        os.makedirs(os.path.dirname(path), exist_ok=True)
        chan = r["calibrated_sensor_token"][3:]
        sc = sample_scene[r["sample_token"]]
        if chan.startswith("CAM"):
            Image.new("RGB", (image_hw[1], image_hw[0]), CAMERA_COLORS[chan][::-1]).save(
                path, quality=100
            )
        elif chan == "LIDAR_TOP":
            to_lidar = np.linalg.inv(ego_pose(sc, r["timestamp"]) @ lidar2ego())
            w = world_points(sc)
            local = w @ to_lidar[:3, :3].T + to_lidar[:3, 3]
            xyz = np.concatenate([local, EGO_BODY_POINTS])
            pts = np.concatenate([xyz, np.full((len(xyz), 1), 0.5), np.full((len(xyz), 1), 7.0)], 1)
            pts.astype(np.float32).tofile(path)
        else:
            np.zeros((4, 18), dtype=np.float32).tofile(path)
    if can_bus:
        os.makedirs(os.path.join(root, "can_bus"), exist_ok=True)
        for sc in range(n_scenes):
            with open(os.path.join(root, "can_bus", f"scene-{sc:04d}_pose.json"), "w") as f:
                json.dump(pose_messages(sc, samples), f)
    return tables
