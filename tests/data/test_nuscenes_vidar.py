"""NuScenesViDARDataset against the independent ground truth of ``fake_nuscenes``."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from navis.data import NuScenesViDARDataset, SurroundViewSequence, collate_sequences
from navis.data.nuscenes import NUSCENES_CAMERAS
from navis.data.nuscenes_db import (
    CAN_BUS_BLACKLIST,
    can_bus_vector,
    quaternion_to_matrix,
    transform_matrix,
)
from navis.data.nuscenes_vidar import IMAGE_MEAN_BGR, voxel_sample

from . import fake_nuscenes as fake

N_SCENES, SAMPLES, HW = 3, 8, (90, 160)
SCENES = [f"scene-{i:04d}" for i in range(N_SCENES)]
Q, F = 4, 2


@pytest.fixture(scope="module")
def root(tmp_path_factory):
    d = tmp_path_factory.mktemp("nusc")
    fake.write_fake_nuscenes(str(d), N_SCENES, SAMPLES, HW)
    return str(d)


def make(root, **kw):
    kw.setdefault("future_length", F)
    return NuScenesViDARDataset(root, SCENES, **kw)


def lidar2global(sc: int, k: int) -> np.ndarray:
    """Ground truth: LiDAR -> global at keyframe ``k`` of scene ``sc``."""
    t = fake.scene_start(sc) + 1_000_000 + k * fake.KEYFRAME_US
    return fake.ego_pose(sc, t) @ fake.lidar2ego()


def homog(p: np.ndarray) -> np.ndarray:
    return np.concatenate([p, np.ones((len(p), 1))], 1)


# --------------------------------------------------------------------------------- indexing
def test_usable_indices(root):
    assert len(make(root)) == N_SCENES * (SAMPLES - F)  # train: every frame with F in-scene futures
    test = make(root, train=False)
    assert len(test) == N_SCENES * (SAMPLES - F - Q)  # test: also Q in-scene history frames
    assert len(make(root, frame_interval=4)) == math.ceil(N_SCENES * (SAMPLES - F) / 4)
    ds = make(root)
    assert ds.frame_indices(0) == [0, 0, 0, 0, 0, 1, 2]  # history clamped at the first frame
    assert ds.frame_indices(SAMPLES - F) == [4, 5, 6, 7, 8, 9, 10]  # crosses into scene 1


def test_item_shapes_and_collate(root):
    ds = make(root)
    item = ds[3]
    assert isinstance(item, SurroundViewSequence)
    assert item.images.shape == (1, Q + 1, 6, 3, 96, 160)  # 90 padded to a multiple of 32
    assert item.cur2ref.shape == (1, Q + 1 + F, 4, 4)
    assert item.future_can_bus.shape == (1, F + 1, 18)
    assert item.points[0].shape[1] == 5
    assert set(item.points[0][:, 4].unique().tolist()) == set(range(Q + 1 + F))
    batch = collate_sequences([ds[0], ds[3]])
    assert batch.batch_size == 2 and len(batch.points) == 2
    assert torch.equal(batch.cam_ids, torch.arange(6))
    half = make(root, image_scale=0.5, cameras=["CAM_BACK", "CAM_FRONT"])[0]
    assert half.images.shape[-3:] == (3, 64, 96)  # 45x80 padded
    assert half.cam_ids.tolist() == [3, 0]


def test_images_normalized_and_padded(root):
    item = make(root, cameras=["CAM_FRONT_LEFT", "CAM_BACK"])[2]
    for c, name in enumerate(["CAM_FRONT_LEFT", "CAM_BACK"]):
        want = np.subtract(fake.CAMERA_COLORS[name], IMAGE_MEAN_BGR)  # BGR minus caffe mean
        img = item.images[0, -1, c]
        assert np.allclose(img[:, :90].mean((1, 2)).numpy(), want, atol=2.0)
        assert img[:, 90:].abs().max() == 0  # bottom padding is zero


# --------------------------------------------------------------------------------- geometry
@pytest.mark.parametrize("train", [True, False])
def test_points_line_up_in_reference_frame(root, train):
    """Every frame's points, moved with cur2ref, are the static world seen from the current frame."""
    ds = make(root, train=train)
    idx = len(ds) - 1  # last usable sample of scene 2: in-scene history in both modes
    item = ds[idx]
    sc = 2
    ref_k = ds.frames[ds.usable[idx]]["token"].split("_")[1]
    world_ref = homog(fake.world_points(sc)) @ np.linalg.inv(lidar2global(sc, int(ref_k))).T
    pts = item.points[0].numpy().astype(np.float64)
    c2r = item.cur2ref[0].numpy().astype(np.float64)
    for t in range(Q + 1 + F):
        p = pts[pts[:, 4] == t]
        assert len(p) > 300
        in_ref = (homog(p[:, :3]) @ c2r[t])[:, :3]
        d = np.linalg.norm(in_ref[:, None] - world_ref[None, :, :3], axis=2).min(1)
        assert d.max() < 1e-3, (
            f"frame {t}: {d.max():.4f} m off the static world"
        )  # no ego-body points
        if train:  # voxel sampling: at most one point per 0.5 m voxel of the frame's own grid
            lo = np.array([-51.2, -51.2, -5.0], dtype=np.float32)
            keys = np.floor((item.points[0].numpy()[pts[:, 4] == t, :3] - lo) / np.float32(0.5))
            assert len(np.unique(keys, axis=0)) == len(p)


def test_sweeps_are_merged_and_padded(root):
    ds = make(root, future_length=0, queue_length=0)
    lidar = ds.db.get(ds.frames[0]["token"], "LIDAR_TOP")
    assert ds.db.sweeps(lidar, 2) == []  # first keyframe of a scene: padding path
    assert len(ds.db.sweeps(ds.db.get(ds.frames[1]["token"], "LIDAR_TOP"), 2)) == 2
    n_world = len(fake.world_points(0))
    # Static world: sweeps land on the keyframe's points, so voxel counts stay ~ the world count.
    assert 0.9 * n_world < len(ds[1].points[0]) <= n_world
    raw = make(root, future_length=0, queue_length=0, train=False)[1].points[0]
    local = homog(fake.world_points(0)) @ np.linalg.inv(lidar2global(0, 1)).T
    in_car = (np.abs(local[:, 0]) <= 0.8) & (local[:, 1] >= -1.5) & (local[:, 1] <= 2.5)
    assert len(raw) == n_world - in_car.sum()  # test pipeline: keyframe only, ego mask applied


def test_cur2ref_and_lidar2img(root):
    ds = make(root)
    idx = 9  # scene 1, keyframe 3: history 0..2 in scene
    item = ds[idx]
    frames = ds.frame_indices(idx)
    ks = [int(ds.frames[i]["token"].split("_")[1]) for i in frames]
    c2r, r2c = item.cur2ref[0].double(), item.ref2cur[0].double()
    assert torch.allclose(c2r @ r2c, torch.eye(4, dtype=torch.float64).expand_as(c2r), atol=1e-4)
    # lidar2img of history frame 1, camera CAM_FRONT_RIGHT, against camera pose at its own timestamp
    t, cam = 1, 1
    k = ks[t]
    world = homog(fake.world_points(1))
    sample_time = fake.scene_start(1) + 1_000_000 + k * fake.KEYFRAME_US
    cam2global = fake.ego_pose(1, fake.camera_time(sample_time, cam)) @ fake.cam2ego(
        NUSCENES_CAMERAS[cam][0]
    )
    kmat = np.eye(4)
    kmat[:3, :3] = fake.intrinsic(HW)
    want = world @ (kmat @ np.linalg.inv(cam2global)).T
    lidar_pts = world @ np.linalg.inv(lidar2global(1, k)).T
    got = lidar_pts @ item.lidar2img[0, t, cam].double().numpy().T
    front = want[:, 2] > 1
    assert np.allclose(
        got[front, :2] / got[front, 2:3], want[front, :2] / want[front, 2:3], atol=1e-2
    )
    half = make(root, image_scale=0.5)[idx].lidar2img[0, t, cam].double().numpy()
    got_half = lidar_pts @ half.T
    assert np.allclose(
        got_half[front, :2] / got_half[front, 2:3],
        want[front, :2] / want[front, 2:3] / 2,
        atol=1e-2,
    )


def _yaw_deg(m: np.ndarray) -> float:
    a = math.degrees(math.atan2(m[1, 0], m[0, 0]))
    return a + 360 if a < 0 else a


def test_can_bus_history_and_future(root):
    ds = make(root)
    idx = 10  # scene 1, keyframe 4: the whole history is in scene 1
    item = ds[idx]
    ks = [int(ds.frames[i]["token"].split("_")[1]) for i in ds.frame_indices(idx)]
    ego = [fake.ego_pose(1, fake.scene_start(1) + 1_000_000 + k * fake.KEYFRAME_US) for k in ks]
    cb = item.can_bus[0].double().numpy()
    assert item.prev_bev_exists[0].tolist() == [False, True, True, True, True]
    assert np.allclose(cb[0, :3], 0) and cb[0, -1] == 0
    for t in range(1, Q + 1):
        assert np.allclose(cb[t, :3], ego[t][:3, 3] - ego[t - 1][:3, 3], atol=1e-4)
        assert cb[t, -1] == pytest.approx(_yaw_deg(ego[t]) - _yaw_deg(ego[t - 1]), abs=1e-3)
        assert cb[t, -2] == pytest.approx(math.radians(_yaw_deg(ego[t])), abs=1e-5)
        # upstream quirk: the quaternion's w broadcast into all four slots
        w = fake.matrix_to_quaternion(ego[t][:3, :3])[0]
        assert np.allclose(cb[t, 3:7], w, atol=1e-6)
    fut = item.future_can_bus[0].double().numpy()
    assert np.allclose(fut[0, :3], 0) and fut[0, -1] == 0
    l2g = [e @ fake.lidar2ego() for e in ego]
    for k in range(1, F + 1):  # position of frame q+k in frame q+k-1's LiDAR frame
        want = np.linalg.inv(l2g[Q + k - 1]) @ l2g[Q + k] @ np.array([0, 0, 0, 1.0])
        assert np.allclose(fut[k, :3], want[:3], atol=1e-3)
        assert fut[k, -1] == pytest.approx(
            _yaw_deg(ego[Q + k]) - _yaw_deg(ego[Q + k - 1]), abs=1e-3
        )


def test_scene_boundary_resets_history(root):
    ds = make(root)
    item = ds[SAMPLES - F]  # first frame of scene 1; history comes from the end of scene 0
    assert item.prev_bev_exists[0].tolist() == [False, True, True, True, False]
    assert np.allclose(item.can_bus[0, -1, :3].numpy(), 0)


def test_can_bus_vector_matches_upstream_quirk(root):
    msgs = fake.pose_messages(0, SAMPLES)
    ts = msgs[10]["utime"] + 5_000  # between message 10 and 11
    v = can_bus_vector(msgs, ts)
    assert v.shape == (18,)
    assert np.allclose(v[:3], msgs[10]["pos"]) and np.allclose(v[3:7], msgs[10]["orientation"])
    # upstream reads accel / rotation_rate / vel from the *next* message (the loop variable)
    assert np.allclose(v[7:10], msgs[11]["accel"]) and v[12] == 11.0
    assert np.allclose(v[13:16], msgs[11]["vel"]) and np.allclose(v[16:], 0)
    assert np.allclose(can_bus_vector(msgs, msgs[-1]["utime"] + 1)[12], len(msgs) - 1)
    assert not can_bus_vector(None, ts).any()
    ds = make(root)
    assert not ds.db.can_bus("scene-0999", ts).any()  # no file -> zeros
    assert min(CAN_BUS_BLACKLIST) == 161


# --------------------------------------------------------------------------------- voxel sampler
def test_voxel_sample_matches_mmdet3d_rules():
    pts = np.array(
        [
            [0.10, 0.10, 0.10, 1, 0],
            [0.20, 0.20, 0.20, 2, 0],  # same voxel as the first
            [51.25, 0.0, 0.0, 3, 0],  # cell 204: kept (grid has round(204.8) = 205 cells)
            [51.31, 0.0, 0.0, 4, 0],  # cell 205: outside the grid
            [0.0, 0.0, 3.0, 5, 0],  # z = 3.0 -> cell 16 of 16: outside
            [-51.2, -51.2, -5.0, 6, 0],  # first cell: kept
        ],
        dtype=np.float32,
    )
    out = voxel_sample(pts, generator=torch.Generator().manual_seed(0))
    assert sorted(out[:, 3].tolist()) in ([1, 3, 6], [2, 3, 6])
    capped = voxel_sample(
        np.repeat(pts[[0, 2, 5]], 1, 0), max_voxels=2, generator=torch.Generator().manual_seed(1)
    )
    assert len(capped) == 2


# --------------------------------------------------------------------------------- model
@pytest.mark.parametrize("encoder", ["bevformer", "simplebev"])
def test_vidar_trains_on_a_real_batch(root, encoder):
    from navis.models.vidar import build_vidar

    from ..vidar.conftest import tiny_config

    torch.manual_seed(0)
    ds = make(root)
    batch = collate_sequences([ds[9], ds[10]])
    model = build_vidar(tiny_config(future=1, encoder=encoder))
    losses = model(batch)
    assert torch.isfinite(losses["loss"])
    losses["loss"].backward()


def test_quaternion_helpers():
    q = fake.matrix_to_quaternion(fake.cam2ego("CAM_BACK_LEFT")[:3, :3])
    assert np.allclose(quaternion_to_matrix(q), fake.cam2ego("CAM_BACK_LEFT")[:3, :3])
    assert np.allclose(quaternion_to_matrix([2.0, 0, 0, 0]), np.eye(3))  # normalized first
    m = transform_matrix([1.0, 2.0, 3.0], q)
    assert np.allclose(m[:3, 3], [1, 2, 3]) and np.allclose(m[3], [0, 0, 0, 1])


def test_shrunk_images_match_the_on_the_fly_resize(tmp_path):
    from PIL import Image

    from navis.data.nuscenes_vidar import FULL_IMAGE_WH, load_image, shrink_image

    w, h = FULL_IMAGE_WH
    yy, xx = np.mgrid[0:h, 0:w]
    img = np.stack([xx * 255 // w, yy * 255 // h, (xx + yy) * 255 // (w + h)], -1).astype(np.uint8)
    path = str(tmp_path / "cam.jpg")
    Image.fromarray(img).save(path, quality=95)

    direct, s = load_image(path, 0.5)  # resized while loading
    assert shrink_image(path, 0.5) is True
    assert shrink_image(path, 0.5) is False  # already shrunk: nothing to do
    small, s2 = load_image(path, 0.5, preshrunk=True)

    assert small.shape == direct.shape == (450, 800, 3)
    assert s == s2 == 0.5
    assert np.abs(small - direct).mean() < 1.0  # only JPEG re-encoding differs
    with pytest.raises(ValueError):
        load_image(path, 0.25, preshrunk=True)  # wrong size for this scale
