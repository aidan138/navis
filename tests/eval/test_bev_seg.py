"""BEV vehicle segmentation eval: labels against fake_nuscenes ground truth, raster, metrics."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from navis.data import NuScenesViDARDataset
from navis.eval import (
    BEVSegHead,
    LinearBEVProbe,
    SegAccumulator,
    SegLabels,
    VehicleBoxes,
    VehicleSegEvalDataset,
    box_masks,
    collate_seg,
    current_bev,
    points_in_boxes,
    rasterize,
)
from navis.models.vidar import build_vidar

from ..data import fake_nuscenes as fake
from ..vidar.conftest import tiny_config

N_SCENES, SAMPLES, HW, Q = 3, 8, (90, 160), 4
SCENES = [f"scene-{i:04d}" for i in range(N_SCENES)]
PC = (-51.2, -51.2, -5.0, 51.2, 51.2, 3.0)
GRID = (100, 100)  # 1.024 m cells


def vb(rows, vis=None) -> VehicleBoxes:
    rows = np.asarray(rows, dtype=np.float64).reshape(-1, 7)
    n = len(rows)
    return VehicleBoxes(
        rows, ["car"] * n, np.asarray(vis if vis is not None else [4] * n), np.zeros(n), ["i"] * n
    )


@pytest.fixture(scope="module")
def root(tmp_path_factory):
    d = tmp_path_factory.mktemp("nusc")
    fake.write_fake_nuscenes(str(d), N_SCENES, SAMPLES, HW)
    return str(d)


@pytest.fixture(scope="module")
def seg_ds(root):
    ds = NuScenesViDARDataset(root, SCENES, train=False, future_length=0, image_scale=0.5)
    return VehicleSegEvalDataset(ds, (32, 32))


# ------------------------------------------------------------------------------------ raster
def test_axis_aligned_box_fills_expected_cells():
    # 4.096 m long along x (yaw 0), 2.048 m wide, centred on a cell corner: 4 x 2 cells
    m = box_masks(vb([[2.048, 4.096, 0, 2.048, 4.096, 1.5, 0.0]]).boxes, GRID, PC)[0]
    rows, cols = np.nonzero(m)
    assert m.sum() == 8
    assert sorted(set(cols.tolist())) == [50, 51, 52, 53]  # x in [0, 4.096]
    assert sorted(set(rows.tolist())) == [53, 54]  # y in [3.072, 5.12]


def test_rotated_box_swaps_extent():
    a = box_masks(vb([[0.3, 0.3, 0, 2.0, 8.0, 1.5, 0.0]]).boxes, GRID, PC)[0]
    b = box_masks(vb([[0.3, 0.3, 0, 2.0, 8.0, 1.5, math.pi / 2]]).boxes, GRID, PC)[0]
    assert np.array_equal(a, b.T)  # x <-> y on a square grid
    assert np.ptp(np.nonzero(a)[1]) > np.ptp(np.nonzero(a)[0])  # long along x


def test_hidden_vehicles_are_ignored_not_negative():
    boxes = vb([[10, 0, 0, 2, 4, 1.5, 0], [-10, 0, 0, 2, 4, 1.5, 0]], vis=[3, 1])
    target, ignore = rasterize(boxes, GRID, PC, min_visibility=2)
    masks = box_masks(boxes.boxes, GRID, PC)
    assert np.array_equal(target, masks[0]) and np.array_equal(ignore, masks[1])


def test_points_in_boxes():
    boxes = vb([[5, 5, 0, 2, 4, 2, math.pi / 2]]).boxes  # long along y after rotation
    pts = np.array([[5, 6.9, 0], [5.9, 5, 0.9], [6.5, 5, 0], [5, 5, 1.5]])
    assert points_in_boxes(pts, boxes).tolist() == [2]


# ------------------------------------------------------------------------------------ labels
def test_vehicle_boxes_match_fake_ground_truth(seg_ds):
    for idx in (0, len(seg_ds) - 1):
        token = seg_ds.sample_token(idx)
        sc, k = (int(v) for v in token[1:].split("_"))
        boxes = seg_ds.annotations.vehicle_boxes(token)
        # fake: 4 cars + a bus in odd scenes; pedestrians and the stroller are not vehicles
        assert len(boxes) == 4 + sc % 2
        assert set(boxes.cls) == ({"car", "bus"} if sc % 2 else {"car"})
        t = fake.scene_start(sc) + 1_000_000 + k * fake.KEYFRAME_US
        l2g = fake.ego_pose(sc, t) @ fake.lidar2ego()
        for o in range(4):  # the cars (the bus comes after the pedestrians)
            ego = np.array([6.0, 3.0 * o, 0.8, 1.0])
            want = np.linalg.inv(fake.lidar2ego()) @ ego  # boxes are fixed in the ego frame
            np.testing.assert_allclose(boxes.boxes[o, :3], want[:3], atol=1e-6)
            r = np.linalg.inv(l2g)[:3, :3]  # identity global rotation
            assert math.isclose(boxes.boxes[o, 6], math.atan2(r[1, 0], r[0, 0]), abs_tol=1e-9)
        np.testing.assert_allclose(boxes.boxes[0, 3:6], [1.9, 4.5, 1.6])


def test_dataset_item_labels(seg_ds):
    _, labels = seg_ds[1]
    assert labels.target.shape == (32, 32) and labels.target.dtype == torch.bool
    assert labels.target.any() and not labels.ignore.any()  # fake visibility is unknown -> visible
    batch, lbs = collate_seg([seg_ds[0], seg_ds[1]])
    assert batch.batch_size == 2 and len(lbs) == 2
    assert batch.images.shape[1] == Q + 1


# ------------------------------------------------------------------------------------ metrics
def _labels(target, ignore=None, boxes=None) -> SegLabels:
    t = torch.as_tensor(target)
    ig = torch.zeros_like(t) if ignore is None else torch.as_tensor(ignore)
    return SegLabels(t, ig, boxes if boxes is not None else vb([]), "tok", "scene")


def test_accumulator_perfect_and_empty():
    boxes = vb([[10, 10, 0, 2, 4.5, 1.5, 0.3], [-30, 20, 0, 2, 4.5, 1.5, 1.0]])
    target, _ = rasterize(boxes, GRID, PC)
    acc = SegAccumulator(GRID, PC)
    acc.update(torch.from_numpy(target), _labels(target, boxes=boxes))
    s = acc.summary()
    assert s["cell_metrics"]["iou"] == 1.0
    assert s["object_recall"]["all"]["visible"] == {"objects": 2, "found": 2, "recall": 1.0}
    acc2 = SegAccumulator(GRID, PC)
    acc2.update(np.zeros(GRID, bool), _labels(target, boxes=boxes))
    s2 = acc2.summary()
    assert s2["cell_metrics"]["recall"] == 0.0 and s2["cell_metrics"]["iou"] == 0.0
    assert s2["object_recall"]["all"]["visible"]["recall"] == 0.0


def test_accumulator_maps_sum_to_totals_and_ignore():
    rng = np.random.default_rng(0)
    acc = SegAccumulator(GRID, PC)
    for _ in range(3):
        t, p, ig = (rng.random(GRID) < f for f in (0.1, 0.2, 0.05))
        ig &= ~t
        acc.update(p, _labels(t, ig))
    s = acc.summary()
    c = s["cell_metrics"]
    for k in ("tp", "fp", "fn"):
        assert np.asarray(s["maps"][k]).sum() == c[k]
        assert sum(r[k] for r in s["cell_metrics_by_range"].values()) == c[k]
    assert len(s["per_sample"]) == 3
    # a prediction on an ignored cell is not a false positive
    acc3 = SegAccumulator(GRID, PC)
    ig = np.zeros(GRID, bool)
    ig[0, 0] = True
    acc3.update(ig, _labels(np.zeros(GRID, bool), ig))
    assert acc3.summary()["cell_metrics"]["fp"] == 0


# ------------------------------------------------------------------------------------ end to end
def test_random_init_model_end_to_end(seg_ds):
    cfg = tiny_config(encoder="simplebev")
    model = build_vidar(cfg).eval()
    head = BEVSegHead(cfg.embed_dims, model.bev_hw).eval()
    ds = VehicleSegEvalDataset(seg_ds.vidar_ds, model.bev_hw)
    batch, labels = collate_seg([ds[0], ds[1]])
    with torch.no_grad():
        prob = head(current_bev(model, batch)).sigmoid()
    assert prob.shape == (2, *model.bev_hw) and torch.isfinite(prob).all()
    acc = SegAccumulator(model.bev_hw)
    for p, lb in zip(prob, labels, strict=True):
        acc.update(p >= 0.5, lb)
    assert acc.summary()["num_samples"] == 2


def test_linear_probe_is_one_shared_affine_map():
    probe = LinearBEVProbe(4, (2, 3))
    mean, std = torch.tensor([1.0, -2.0, 0.5, 0.0]), torch.tensor([2.0, 1.0, 4.0, 0.5])
    probe.set_standardization(mean, std)
    with torch.no_grad():
        probe.linear.weight.copy_(torch.tensor([[0.5, -1.0, 2.0, 1.0]]))
        probe.linear.bias.fill_(0.25)
    bev = torch.randn(2, 6, 4)
    want = ((bev - mean) / std) @ probe.linear.weight[0] + 0.25  # same weights for every cell
    out = probe(bev)
    assert out.shape == (2, 2, 3)
    torch.testing.assert_close(out.reshape(2, 6), want)
    # row-major cells: cell (row 1, column 0) is BEV index 3
    torch.testing.assert_close(out[:, 1, 0], want[:, 3])
    with pytest.raises(ValueError):
        probe(torch.randn(1, 5, 4))
    # mean / std are buffers: saved with the probe, not trained
    assert set(probe.state_dict()) == {"mean", "std", "linear.weight", "linear.bias"}
    assert [n for n, _ in probe.named_parameters()] == ["linear.weight", "linear.bias"]
