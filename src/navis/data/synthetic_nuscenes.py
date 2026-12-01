"""Synthetic batches with nuScenes geometry, for tests and smoke runs without the dataset.

Reproduces what ViDAR's ``NuScenesViDARDatasetV1`` hands the model: 6 surround cameras at 900x1600
(padded to 928x1600), a 4-frame history + current frame at 2 Hz, ``F`` future frames, CAN bus deltas,
row-vector frame transforms and ego-masked LiDAR points tagged with their frame index. Images are
noise; LiDAR comes from a static world (ground plane + boxes) seen from a moving, turning ego car.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
from torch import Tensor

from navis.data.nuscenes import (
    NUSCENES_CAMERAS,
    NUSCENES_IMAGE_HW,
    NUSCENES_PC_RANGE,
    NUSCENES_POINTS_PER_SWEEP,
)
from navis.data.sequence import SurroundViewSequence


def _rot_z(yaw: float) -> Tensor:
    c, s = math.cos(yaw), math.sin(yaw)
    return torch.tensor([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _pose(yaw: float, xyz: Tensor) -> Tensor:
    """LiDAR -> global, column-vector 4x4."""
    t = torch.eye(4)
    t[:3, :3] = _rot_z(yaw)
    t[:3, 3] = xyz
    return t


def _lidar2img(yaw_deg: float, focal: float, scale: float, hw: tuple[int, int]) -> Tensor:
    """Camera on a ring around the LiDAR; LiDAR frame is x-right, y-forward, z-up (nuScenes)."""
    yaw = math.radians(yaw_deg)
    forward = torch.tensor([-math.sin(yaw), math.cos(yaw), 0.0])
    right = torch.tensor([math.cos(yaw), math.sin(yaw), 0.0])
    down = torch.tensor([0.0, 0.0, -1.0])
    rot = torch.stack([right, down, forward])  # rows: camera axes in LiDAR coords
    center = forward * 1.0 + torch.tensor([0.0, 0.0, -0.3])
    extr = torch.eye(4)
    extr[:3, :3] = rot
    extr[:3, 3] = -rot @ center
    intr = torch.eye(4)
    intr[0, 0] = intr[1, 1] = focal * scale
    intr[0, 2], intr[1, 2] = hw[1] / 2, hw[0] / 2
    return intr @ extr


def _world(gen: torch.Generator, num: int) -> Tensor:
    """Static world points: ground at z=-1.8 plus the surfaces of a few boxes (global frame)."""
    n_ground = num // 2
    ground = torch.rand(n_ground, 3, generator=gen) * 140 - 70
    ground[:, 2] = -1.8
    n_box = num - n_ground
    centers = torch.rand(24, 2, generator=gen) * 100 - 50
    which = torch.randint(0, 24, (n_box,), generator=gen)
    local = torch.rand(n_box, 3, generator=gen) * torch.tensor([4.0, 2.0, 1.6]) - torch.tensor(
        [2.0, 1.0, 0.0]
    )
    face = torch.randint(0, 2, (n_box,), generator=gen).bool()
    local[face, 0] = torch.where(local[face, 0] > 0, 2.0, -2.0)
    local[~face, 1] = torch.where(local[~face, 1] > 0, 1.0, -1.0)
    boxes = torch.cat([centers[which] + local[:, :2], local[:, 2:] - 1.8], 1)
    return torch.cat([ground, boxes])


def synthetic_nuscenes_batch(
    batch_size: int = 1,
    *,
    queue_length: int = 4,
    future_length: int = 2,
    image_scale: float = 1.0,
    cameras: Sequence[int] = tuple(range(6)),
    points_per_frame: int = NUSCENES_POINTS_PER_SWEEP,
    pc_range: Sequence[float] = NUSCENES_PC_RANGE,
    speed: float = 5.0,
    yaw_rate: float = 0.05,
    seed: int = 0,
) -> SurroundViewSequence:
    """Build a :class:`SurroundViewSequence` with nuScenes shapes.

    Args:
        image_scale: 1.0 gives the exact nuScenes input (``[.., 6, 3, 928, 1600]``); smaller values
            shrink images and intrinsics together (still padded to a multiple of 32).
        cameras: indices into :data:`NUSCENES_CAMERAS` (camera-subset rigs).
        speed / yaw_rate: ego motion in m/s and rad/s; frames are 0.5 s apart.
    """
    gen = torch.Generator().manual_seed(seed)
    num_frames = queue_length + 1
    total = num_frames + future_length
    h, w = round(NUSCENES_IMAGE_HW[0] * image_scale), round(NUSCENES_IMAGE_HW[1] * image_scale)
    ph, pw = math.ceil(h / 32) * 32, math.ceil(w / 32) * 32
    cam_mats = torch.stack(
        [
            _lidar2img(NUSCENES_CAMERAS[c][1], NUSCENES_CAMERAS[c][2], image_scale, (h, w))
            for c in cameras
        ]
    )
    world = _world(gen, points_per_frame * 4)

    fields: dict[str, list[Tensor]] = {
        k: []
        for k in (
            "images",
            "lidar2img",
            "can_bus",
            "rot",
            "exists",
            "future_can_bus",
            "c2r",
            "r2c",
        )
    }
    points: list[Tensor] = []
    for _ in range(batch_size):
        yaw0 = float(torch.rand((), generator=gen)) * 2 * math.pi
        yaws, positions = [yaw0], [torch.zeros(3)]
        for _t in range(1, total):
            step = _rot_z(yaws[-1]) @ torch.tensor([0.0, speed * 0.5, 0.0])
            positions.append(positions[-1] + step)
            yaws.append(yaws[-1] + yaw_rate * 0.5)
        poses = [_pose(y, p) for y, p in zip(yaws, positions, strict=True)]
        ref = poses[queue_length]
        # row-vector transforms, as the ViDAR dataset stores them.
        c2r = torch.stack([(torch.linalg.inv(ref) @ p).T for p in poses])
        r2c = torch.stack([(torch.linalg.inv(p) @ ref).T for p in poses])

        can_bus = torch.randn(num_frames, 18, generator=gen) * 0.1
        for t in range(num_frames):
            if t == 0:
                can_bus[t, :3], can_bus[t, -1] = 0.0, 0.0
            else:
                can_bus[t, :3] = positions[t] - positions[t - 1]
                can_bus[t, -1] = math.degrees(yaws[t] - yaws[t - 1])
            can_bus[t, -2] = yaws[t]
        future_can_bus = torch.randn(future_length + 1, 18, generator=gen) * 0.1
        future_can_bus[0, :3], future_can_bus[0, -1] = 0.0, 0.0
        for i in range(1, future_length + 1):
            cur, prev = queue_length + i, queue_length + i - 1
            origin = torch.tensor([0.0, 0.0, 0.0, 1.0]) @ c2r[cur] @ r2c[prev]
            future_can_bus[i, :3] = origin[:3]
            future_can_bus[i, -1] = math.degrees(yaws[cur] - yaws[prev])

        frame_points = []
        for t, pose in enumerate(poses):
            idx = torch.randperm(world.shape[0], generator=gen)[: points_per_frame * 2]
            local = (
                torch.linalg.inv(pose) @ torch.cat([world[idx], torch.ones(len(idx), 1)], 1).T
            ).T
            local = local[:, :3]
            keep = (
                (local[:, 0].abs() < pc_range[3] + 5)
                & (local[:, 1].abs() < pc_range[4] + 5)
                & ~((local[:, 0].abs() < 0.8) & (local[:, 1] > -1.5) & (local[:, 1] < 2.5))
            )
            local = local[keep][:points_per_frame]
            intensity = torch.rand(len(local), 1, generator=gen)
            frame_points.append(torch.cat([local, intensity, torch.full_like(intensity, t)], 1))
        points.append(torch.cat(frame_points))

        fields["images"].append(torch.randn(num_frames, len(cameras), 3, ph, pw, generator=gen))
        fields["lidar2img"].append(cam_mats[None].repeat(num_frames, 1, 1, 1))
        fields["can_bus"].append(can_bus)
        fields["rot"].append(torch.stack([_rot_z(y) for y in yaws[:num_frames]]))
        fields["exists"].append(torch.tensor([False] + [True] * queue_length))
        fields["future_can_bus"].append(future_can_bus)
        fields["c2r"].append(c2r)
        fields["r2c"].append(r2c)

    return SurroundViewSequence(
        images=torch.stack(fields["images"]),
        lidar2img=torch.stack(fields["lidar2img"]),
        can_bus=torch.stack(fields["can_bus"]),
        lidar2global_rotation=torch.stack(fields["rot"]),
        prev_bev_exists=torch.stack(fields["exists"]),
        future_can_bus=torch.stack(fields["future_can_bus"]),
        cur2ref=torch.stack(fields["c2r"]),
        ref2cur=torch.stack(fields["r2c"]),
        points=points,
        flipped=torch.zeros(batch_size, dtype=torch.bool),
        cam_ids=torch.tensor(list(cameras)),
    )
