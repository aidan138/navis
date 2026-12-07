"""nuScenes as ViDAR sees it: a PyTorch port of ``NuScenesViDARDatasetV1`` + its config pipelines.

Each item is a batch-of-one :class:`SurroundViewSequence` (``queue_length`` history frames, the
current frame, ``future_length`` future frames); batch items with :func:`collate_sequences`.
Upstream sources reproduced here (paths under ``third_party/ViDAR``):

==============================  =====================================================================
upstream                        here
==============================  =====================================================================
``NuScenesViDARDatasetTemplate`` usable indices, history/future frame selection (``rand_interval=1``)
``CustomNuScenesDataset``       ``get_data_info``: lidar2img, lidar2global rotation, CAN bus overwrite
                                (incl. its quirk: ``can_bus[3:7]`` = the quaternion's w, 4 times)
``NuScenesViDARDatasetV1``      ``union2one``: cur2ref / ref2cur, CAN bus deltas, future CAN bus,
                                ``prev_bev_exists``, ego mask, frame index in the last point column
config ``train_pipeline``       keyframe + 2 sweeps (remove_close, ego mask, time 0), 0.5 m voxel
                                point sampler, images -> BGR caffe normalization, pad to /32
config ``test_pipeline``        raw keyframe points, same images
==============================  =====================================================================

Not reproduced yet: random image resize/flip and photometric distortion, and the random reversed
time order (``rand_frame_interval=(-1, 1)``). Images are resized deterministically by
``image_scale`` (upstream test-time resize), intrinsics scaled to match.
"""

from __future__ import annotations

import math
import os
from collections.abc import Sequence

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from navis.data.base import DATASETS
from navis.data.nuscenes import NUSCENES_CAMERAS, NUSCENES_PC_RANGE
from navis.data.nuscenes_db import NuScenesDB, yaw_degrees
from navis.data.nuscenes_slice.scenes import Row, scenes_from_slice
from navis.data.sequence import SurroundViewSequence

CAMERA_NAMES = tuple(c[0] for c in NUSCENES_CAMERAS)
IMAGE_MEAN_BGR = (103.530, 116.280, 123.675)  # img_norm_cfg: caffe style, std 1, to_rgb=False
EGO_MASK = (-0.8, -1.5, 0.8, 2.5)  # x_min, y_min, x_max, y_max in the LiDAR frame


# ------------------------------------------------------------------------------------- points
def load_points(path: str) -> np.ndarray:
    """``[P, 5]`` float32: x, y, z, intensity, ring index (nuScenes ``.pcd.bin``)."""
    return np.fromfile(path, dtype=np.float32).reshape(-1, 5)


def ego_mask_filter(points: np.ndarray, ego_mask: Sequence[float] = EGO_MASK) -> np.ndarray:
    """Drop points inside the ego-car rectangle (``_mask_points``)."""
    x0, y0, x1, y1 = ego_mask
    inside = (
        (x0 <= points[:, 0]) & (points[:, 0] <= x1) & (y0 <= points[:, 1]) & (points[:, 1] <= y1)
    )
    return points[~inside]


def remove_close(points: np.ndarray, radius: float = 1.0) -> np.ndarray:
    """``CustomLoadPointsFromMultiSweeps._remove_close``: the 1 m square, then the ego mask."""
    close = (np.abs(points[:, 0]) < radius) & (np.abs(points[:, 1]) < radius)
    return ego_mask_filter(points[~close])


def voxel_sample(
    points: np.ndarray,
    pc_range: Sequence[float] = NUSCENES_PC_RANGE,
    voxel_size: float = 0.5,
    max_voxels: int = 50000,
    generator: torch.Generator | None = None,
) -> np.ndarray:
    """``CustomVoxelBasedPointSampler`` with ``max_num_points=1`` (mmdet3d ``points_to_voxel``).

    Shuffle, keep the first point of every voxel inside the grid in first-seen order, stop at
    ``max_voxels``. The grid size is ``round(extent / voxel_size)`` cells, as in mmdet3d (so x and y
    run to 51.3 m for the nuScenes range), computed in float32 like the original.
    """
    if len(points) == 0:
        return points
    points = points[torch.randperm(len(points), generator=generator).numpy()]
    lo = np.asarray(pc_range[:3], dtype=np.float32)
    size = np.float32(voxel_size)
    grid = np.round((np.asarray(pc_range[3:], dtype=np.float32) - lo) / size).astype(np.int64)
    coor = np.floor((points[:, :3].astype(np.float32) - lo) / size).astype(np.int64)
    valid = np.all((coor >= 0) & (coor < grid), axis=1)
    idx = np.nonzero(valid)[0]
    keys = (coor[idx, 0] * grid[1] + coor[idx, 1]) * grid[2] + coor[idx, 2]
    _, first = np.unique(keys, return_index=True)
    first = np.sort(first)[:max_voxels]  # voxels are created in first-seen order
    return points[idx[first]]


# ------------------------------------------------------------------------------------- images
FULL_IMAGE_WH = (1600, 900)  # nuScenes camera images, (width, height)


def load_image(path: str, scale: float = 1.0, preshrunk: bool = False) -> tuple[np.ndarray, float]:
    """``[H, W, 3]`` float32 BGR (as ``mmcv.imread``), resized by ``scale`` like ``CropResizeFlipImage``
    (PIL default bicubic filter, size truncated to int). Returns the image and the intrinsic scale.

    ``preshrunk``: the file was already resized on disk by :func:`shrink_image`, so decode it as is
    (it must be exactly ``int(1600 * scale)`` x ``int(900 * scale)``). The intrinsic scale is the same.
    """
    with Image.open(path) as im:
        rgb = np.asarray(im.convert("RGB"))
    bgr = np.ascontiguousarray(rgb[..., ::-1])
    h, w = bgr.shape[:2]
    if preshrunk:
        want = (int(FULL_IMAGE_WH[0] * scale), int(FULL_IMAGE_WH[1] * scale))
        if (w, h) != want:
            raise ValueError(
                f"{path}: expected a pre-shrunk {want[0]}x{want[1]} image, got {w}x{h}"
            )
    elif scale != 1.0:
        bgr = np.asarray(
            Image.fromarray(bgr).resize((int(w * scale), int(h * scale)), Image.Resampling.BICUBIC)
        )
    return bgr.astype(np.float32), scale


def shrink_image(path: str, scale: float, quality: int = 95) -> bool:
    """Resize one full-size camera JPEG in place, exactly as :func:`load_image` would (bicubic).

    Writes a temp file then ``os.replace``s it. Returns False if the file was already shrunk.
    Only touch a local copy: the Drive shards keep the full-size originals.
    """
    want = (int(FULL_IMAGE_WH[0] * scale), int(FULL_IMAGE_WH[1] * scale))
    with Image.open(path) as im:
        if im.size == want:
            return False
        if im.size != FULL_IMAGE_WH:
            raise ValueError(f"{path}: expected {FULL_IMAGE_WH} or {want}, got {im.size}")
        small = im.convert("RGB").resize(want, Image.Resampling.BICUBIC)
    tmp = path + ".tmp"
    # subsampling=0 is 4:4:4, so the chroma is not degraded a second time
    small.save(tmp, "JPEG", quality=quality, subsampling=0)
    os.replace(tmp, path)
    return True


def normalize_and_pad(images: Sequence[np.ndarray], size_divisor: int = 32) -> torch.Tensor:
    """Caffe normalization then bottom/right zero padding (``NormalizeMultiviewImage`` +
    ``PadMultiViewImage``). Returns ``[N, 3, H_pad, W_pad]``."""
    h, w = images[0].shape[:2]
    ph, pw = math.ceil(h / size_divisor) * size_divisor, math.ceil(w / size_divisor) * size_divisor
    out = torch.zeros(len(images), 3, ph, pw)
    mean = np.asarray(IMAGE_MEAN_BGR, dtype=np.float32)
    for i, img in enumerate(images):
        out[i, :, :h, :w] = torch.from_numpy((img - mean).transpose(2, 0, 1))
    return out


# ------------------------------------------------------------------------------------- dataset
def _to_row(m: np.ndarray) -> np.ndarray:
    return m.T  # column-vector -> row-vector convention of the ViDAR dataset


@DATASETS.register("nuscenes_vidar")
class NuScenesViDARDataset(Dataset[SurroundViewSequence]):
    """ViDAR pre-training samples from a nuScenes root (full or a slice from ``make_slice_meta.py``).

    Args:
        dataroot: contains ``<version>/``, ``samples/``, ``sweeps/`` and ``can_bus/``.
        scenes: scene names; or give ``slice_json`` + ``split`` (+ ``tier`` for a nested train tier).
        train: upstream training mode: history may start before the scene (flagged by
            ``prev_bev_exists``), points get sweeps + voxel sampling. ``False`` is upstream test
            mode: full in-scene history required, raw keyframe points.
        image_scale: resize factor for the 1600x900 images (intrinsics follow).
        images_preshrunk: the camera JPEGs on disk were already resized to ``image_scale`` with
            :func:`shrink_image` (much faster to load); the loaded pixels stay the same up to JPEG noise.
        sweeps_num: previous LiDAR sweeps merged into each keyframe in train mode (ViDAR: 2).
        frame_interval: keep every k-th usable sample (upstream ``load_frame_interval``).
        cameras: subset of :data:`NUSCENES_CAMERAS` names, in any order (``cam_ids`` records which).
        can_bus_root: directory holding ``can_bus/``; defaults to ``dataroot``.
    """

    def __init__(
        self,
        dataroot: str,
        scenes: Sequence[str] | None = None,
        *,
        slice_json: str | None = None,
        split: str = "train",
        tier: int | str | None = None,
        version: str = "v1.0-trainval",
        queue_length: int = 4,
        future_length: int = 2,
        train: bool = True,
        image_scale: float = 1.0,
        images_preshrunk: bool = False,
        sweeps_num: int = 2,
        frame_interval: int = 1,
        cameras: Sequence[str] = CAMERA_NAMES,
        ego_mask: Sequence[float] = EGO_MASK,
        pc_range: Sequence[float] = NUSCENES_PC_RANGE,
        can_bus_root: str | None = None,
    ) -> None:
        if scenes is None:
            if slice_json is None:
                raise ValueError("give scenes or slice_json")
            scenes = scenes_from_slice(slice_json, split, tier)
        unknown = set(cameras) - set(CAMERA_NAMES)
        if unknown:
            raise ValueError(f"unknown cameras {sorted(unknown)}")
        self.db = NuScenesDB(dataroot, version, can_bus_root)
        self.queue_length = queue_length
        self.future_length = future_length
        self.train = train
        self.image_scale = image_scale
        self.images_preshrunk = images_preshrunk
        self.sweeps_num = sweeps_num
        self.cameras = list(cameras)
        self.cam_ids = torch.tensor([CAMERA_NAMES.index(c) for c in self.cameras])
        self.ego_mask = tuple(ego_mask)
        self.pc_range = tuple(pc_range)

        self.scene_names = self.db.scenes_in_order(scenes)
        self.frames: list[Row] = [
            s for name in self.scene_names for s in self.db.scene_samples(name)
        ]
        self.usable = self._usable_indices()[::frame_interval]

    def _usable_indices(self) -> list[int]:
        """``NuScenesViDARDatasetTemplate.__init__``: enough in-scene future (and, in test mode, history)."""
        usable: list[int] = []
        last_scene, pos = None, -1
        need_prev = 0 if self.train else self.queue_length
        for i, f in enumerate(self.frames):
            if f["scene_token"] != last_scene:
                last_scene, pos = f["scene_token"], -1
            pos += 1
            if pos < need_prev:
                continue
            j = i + self.future_length
            if j >= len(self.frames):
                break
            if self.frames[j]["scene_token"] == last_scene:
                usable.append(i)
        return usable

    def __len__(self) -> int:
        return len(self.usable)

    def frame_indices(self, idx: int) -> list[int]:
        """Global frame indices of item ``idx``: history (clamped, as upstream), current, future."""
        i = self.usable[idx]
        hist = [min(max(0, k), len(self.frames) - 1) for k in range(i - self.queue_length, i)]
        return [*hist, *range(i, i + self.future_length + 1)]

    def scene_name(self, idx: int) -> str:
        return self.db.scene[self.frames[self.usable[idx]]["scene_token"]]["name"]

    # ------------------------------------------------------------------------- per frame
    def _frame_info(self, sample: Row) -> dict[str, np.ndarray]:
        """``CustomNuScenesDataset.get_data_info`` geometry for one keyframe."""
        lidar = self.db.get(sample["token"], "LIDAR_TOP")
        lidar2ego, ego2global = self.db.sensor2ego(lidar), self.db.ego2global(lidar)
        pose = self.db.ego_pose[lidar["ego_pose_token"]]
        scene = self.db.scene[sample["scene_token"]]["name"]
        can_bus = self.db.can_bus(scene, sample["timestamp"])
        can_bus[:3] = pose["translation"]
        # Upstream writes `can_bus[3:7] = pyquaternion.Quaternion(...)`; numpy calls the quaternion's
        # __float__ (its w) and broadcasts it, so all four slots hold w. Kept for parity.
        can_bus[3:7] = pose["rotation"][0]
        angle = yaw_degrees(pose["rotation"])
        can_bus[-2] = angle / 180 * np.pi
        can_bus[-1] = angle
        return {
            "lidar2global": ego2global @ lidar2ego,
            "lidar2global_rotation": ego2global[:3, :3] @ lidar2ego[:3, :3],
            "can_bus": can_bus,
        }

    def _images(self, sample: Row) -> tuple[torch.Tensor, np.ndarray]:
        """Normalized, padded images ``[N, 3, H, W]`` and ``lidar2img`` ``[N, 4, 4]``."""
        lidar = self.db.get(sample["token"], "LIDAR_TOP")
        imgs, mats = [], []
        for cam in self.cameras:
            sd = self.db.get(sample["token"], cam)
            img, s = load_image(self.db.path(sd), self.image_scale, self.images_preshrunk)
            k = np.eye(4)
            k[:3, :3] = self.db.intrinsic(sd)
            k[:2, :3] *= s
            mats.append(k @ np.linalg.inv(self.db.sensor_to_lidar(sd, lidar)))
            imgs.append(img)
        return normalize_and_pad(imgs), np.stack(mats)

    def _points(self, sample: Row) -> np.ndarray:
        """``[P, 5]`` in the keyframe LiDAR frame: train or test point pipeline of the config."""
        lidar = self.db.get(sample["token"], "LIDAR_TOP")
        pts = load_points(self.db.path(lidar))
        if not self.train:
            return pts
        pts = pts.copy()
        pts[:, 4] = 0
        parts = [pts]
        sweeps = self.db.sweeps(lidar, self.sweeps_num)
        if not sweeps:  # pad_empty_sweeps
            parts += [remove_close(pts) for _ in range(self.sweeps_num)]
        for sd in sweeps:
            sw = remove_close(load_points(self.db.path(sd)).copy())
            m = self.db.sensor_to_lidar(sd, lidar)
            sw[:, :3] = sw[:, :3] @ m[:3, :3].T.astype(np.float32) + m[:3, 3].astype(np.float32)
            parts.append(sw)
        merged = np.concatenate(parts)
        merged[:, 4] = 0  # hard_sweeps_timestamp=0
        return voxel_sample(merged, self.pc_range)

    # ------------------------------------------------------------------------- one item
    def __getitem__(self, idx: int) -> SurroundViewSequence:
        q, f = self.queue_length, self.future_length
        frames = [self.frames[k] for k in self.frame_indices(idx)]
        infos = [self._frame_info(s) for s in frames]

        # union2one, part 1: transforms between every frame and the reference (current) frame.
        ref = infos[q]["lidar2global"]
        c2r = np.stack([_to_row(np.linalg.inv(ref) @ i["lidar2global"]) for i in infos])
        r2c = np.stack([_to_row(np.linalg.inv(i["lidar2global"]) @ ref) for i in infos])
        points = []
        for t, s in enumerate(frames):
            p = ego_mask_filter(self._points(s)).copy()
            p[:, -1] = t
            points.append(p)

        # union2one, part 2: history CAN bus as deltas, reset at scene changes.
        can_bus = np.stack([i["can_bus"].copy() for i in infos[: q + 1]])
        exists = np.zeros(q + 1, dtype=bool)
        prev_scene, prev_pos, prev_angle = None, None, None
        for t, s in enumerate(frames[: q + 1]):
            pos, angle = can_bus[t, :3].copy(), can_bus[t, -1]
            if s["scene_token"] != prev_scene:
                can_bus[t, :3], can_bus[t, -1] = 0, 0
                prev_scene = s["scene_token"]
            else:
                exists[t] = True
                can_bus[t, :3] = pos - prev_pos
                can_bus[t, -1] = angle - prev_angle
            prev_pos, prev_angle = pos, angle

        # union2one, part 3: future CAN bus (position of each frame in the previous frame).
        future = np.stack([i["can_bus"].copy() for i in infos[q:]])
        raw = future.copy()
        future[0, :3], future[0, -1] = 0, 0
        for k in range(1, f + 1):
            pos = np.array([0.0, 0.0, 0.0, 1.0]) @ c2r[q + k] @ r2c[q + k - 1]
            future[k, :3] = pos[:3]
            future[k, -1] = raw[k, -1] - raw[k - 1, -1]

        images, lidar2img = zip(*(self._images(s) for s in frames[: q + 1]), strict=True)
        return SurroundViewSequence(
            images=torch.stack(images)[None],
            lidar2img=torch.from_numpy(np.stack(lidar2img)).float()[None],
            can_bus=torch.from_numpy(can_bus).float()[None],
            lidar2global_rotation=torch.from_numpy(
                np.stack([i["lidar2global_rotation"] for i in infos[: q + 1]])
            ).float()[None],
            prev_bev_exists=torch.from_numpy(exists)[None],
            future_can_bus=torch.from_numpy(future).float()[None],
            cur2ref=torch.from_numpy(c2r).float()[None],
            ref2cur=torch.from_numpy(r2c).float()[None],
            points=[torch.from_numpy(np.concatenate(points)).float()],
            flipped=torch.zeros(1, dtype=torch.bool),
            cam_ids=self.cam_ids.clone(),
        )
