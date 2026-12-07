"""BEV vehicle segmentation on nuScenes: labels, a seg head, and metrics with spatial error maps.

Protocol (Simple-BEV style): every ``vehicle.*`` annotation of the current keyframe is a box in the
LiDAR frame; a BEV cell is a vehicle cell if its centre lies inside a box. Boxes with visibility below
``min_visibility`` (nuScenes level 1 = 0-40% visible) are neither positives nor negatives: their cells
are ignored. Metrics are accumulated over the whole split (IoU = sum TP / sum (TP + FP + FN)).

Grid convention (``navis.models.vidar.ops.geometry.bev_grid_3d``): the BEV map ``[B, H*W, C]`` is
row-major with row = LiDAR y (forward), column = LiDAR x (right), covering ``pc_range``.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn
from torch.utils.data import Dataset

from navis.data.nuscenes import NUSCENES_PC_RANGE, detection_class
from navis.data.nuscenes_db import NuScenesDB, quaternion_to_matrix
from navis.data.nuscenes_slice.scenes import Row, load_table
from navis.data.nuscenes_vidar import NuScenesViDARDataset
from navis.data.sequence import SurroundViewSequence, collate_sequences
from navis.models.vidar.model import ViDAR

VEHICLE_PREFIX = "vehicle."
ANNOTATION_TABLES = ("sample_annotation", "instance", "category", "visibility")
RANGE_BINS = (
    (0.0, 20.0),
    (20.0, 35.0),
    (35.0, math.inf),
)  # metres from the LiDAR, in the BEV plane
VISIBILITY_LABELS = {1: "0-40%", 2: "40-60%", 3: "60-80%", 4: "80-100%"}
OBJECT_HIT_FRACTION = 0.5  # an object is found if at least this share of its cells is predicted


def range_label(lo: float, hi: float) -> str:
    return f"{lo:g}+ m" if math.isinf(hi) else f"{lo:g}-{hi:g} m"


# ----------------------------------------------------------------------------------- labels
@dataclass
class VehicleBoxes:
    """Vehicle boxes of one keyframe in its LiDAR frame.

    ``boxes`` ``[N, 7]``: x, y, z (centre), w, l, h, yaw (rad, of the box's length axis from LiDAR +x).
    ``visibility``: nuScenes level 1-4, 0 if unknown (treated as visible).
    """

    boxes: np.ndarray
    cls: list[str]
    visibility: np.ndarray
    num_lidar_pts: np.ndarray
    instance: list[str]

    def __len__(self) -> int:
        return len(self.boxes)

    def visible(self, min_visibility: int) -> np.ndarray:
        return (self.visibility == 0) | (self.visibility >= min_visibility)


class NuScenesAnnotations:
    """Vehicle annotations of a nuScenes root (or slice), indexed by sample token."""

    def __init__(self, db: NuScenesDB) -> None:
        self.db = db
        tables = {t: load_table(db.dataroot, db.version, t) for t in ANNOTATION_TABLES}
        self.category = {c["token"]: c["name"] for c in tables["category"]}
        self.instance_category = {
            i["token"]: self.category[i["category_token"]] for i in tables["instance"]
        }
        self.visibility_level = {v["token"]: _visibility_level(v) for v in tables["visibility"]}
        self.by_sample: dict[str, list[Row]] = {}
        for a in tables["sample_annotation"]:
            self.by_sample.setdefault(a["sample_token"], []).append(a)

    def category_of(self, ann: Row) -> str:
        return self.instance_category[ann["instance_token"]]

    def lidar2global(self, sample_token: str) -> np.ndarray:
        return self.db.sensor2global(self.db.get(sample_token, "LIDAR_TOP"))

    def vehicle_boxes(self, sample_token: str) -> VehicleBoxes:
        """All ``vehicle.*`` boxes of a keyframe, moved into its LiDAR frame."""
        global2lidar = np.linalg.inv(self.lidar2global(sample_token))
        rows, cls, vis, npts, inst = [], [], [], [], []
        for a in self.by_sample.get(sample_token, []):
            cat = self.category_of(a)
            if not cat.startswith(VEHICLE_PREFIX):
                continue
            centre = global2lidar[:3, :3] @ np.asarray(a["translation"]) + global2lidar[:3, 3]
            rot = global2lidar[:3, :3] @ quaternion_to_matrix(a["rotation"])
            yaw = math.atan2(rot[1, 0], rot[0, 0])
            w, length, h = a["size"]
            rows.append([*centre, w, length, h, yaw])
            cls.append(detection_class(cat) or cat.split(".")[1])  # e.g. "emergency"
            vis.append(self.visibility_level.get(a.get("visibility_token", ""), 0))
            npts.append(a.get("num_lidar_pts", -1))
            inst.append(a["instance_token"])
        return VehicleBoxes(
            np.asarray(rows, dtype=np.float64).reshape(-1, 7),
            cls,
            np.asarray(vis, dtype=np.int64),
            np.asarray(npts, dtype=np.int64),
            inst,
        )


def _visibility_level(v: Row) -> int:
    """nuScenes visibility tokens are "1".."4" (level ``v1`` .. ``v4``); 0 if unknown."""
    for key in ("token", "level"):
        s = str(v.get(key, ""))
        digits = "".join(ch for ch in s if ch.isdigit())
        if digits:
            return int(digits)
    return 0


def bev_cell_centres(
    bev_hw: tuple[int, int], pc_range: Sequence[float] = NUSCENES_PC_RANGE
) -> np.ndarray:
    """``[H, W, 2]`` metric (x, y) of each BEV cell centre (row = y, column = x)."""
    h, w = bev_hw
    xs = pc_range[0] + (np.arange(w) + 0.5) * (pc_range[3] - pc_range[0]) / w
    ys = pc_range[1] + (np.arange(h) + 0.5) * (pc_range[4] - pc_range[1]) / h
    gx, gy = np.meshgrid(xs, ys)
    return np.stack([gx, gy], -1)


def box_masks(
    boxes: np.ndarray, bev_hw: tuple[int, int], pc_range: Sequence[float] = NUSCENES_PC_RANGE
) -> np.ndarray:
    """``[N, H, W]`` bool: which cell centres lie inside each box's BEV footprint."""
    h, w = bev_hw
    if len(boxes) == 0:
        return np.zeros((0, h, w), dtype=bool)
    c = bev_cell_centres(bev_hw, pc_range).reshape(1, -1, 2)
    d = c - boxes[:, None, :2]
    cos, sin = np.cos(boxes[:, 6])[:, None], np.sin(boxes[:, 6])[:, None]
    along = d[..., 0] * cos + d[..., 1] * sin  # along the box length
    across = -d[..., 0] * sin + d[..., 1] * cos
    inside = (np.abs(along) <= boxes[:, 4:5] / 2) & (np.abs(across) <= boxes[:, 3:4] / 2)
    return inside.reshape(-1, h, w)


def rasterize(
    vb: VehicleBoxes,
    bev_hw: tuple[int, int],
    pc_range: Sequence[float] = NUSCENES_PC_RANGE,
    min_visibility: int = 2,
) -> tuple[np.ndarray, np.ndarray]:
    """``(target, ignore)`` ``[H, W]`` bool: cells of visible vehicles; cells of only-hidden ones."""
    masks = box_masks(vb.boxes, bev_hw, pc_range)
    vis = vb.visible(min_visibility)
    target = masks[vis].any(0) if vis.any() else np.zeros(bev_hw, dtype=bool)
    hidden = masks[~vis].any(0) if (~vis).any() else np.zeros(bev_hw, dtype=bool)
    return target, hidden & ~target


def points_in_boxes(points: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """Number of ``points`` ``[P, >=3]`` inside each 3D box ``[N, 7]`` (label alignment check)."""
    if len(boxes) == 0:
        return np.zeros(0, dtype=np.int64)
    d = points[None, :, :3] - boxes[:, None, :3]
    cos, sin = np.cos(boxes[:, 6])[:, None], np.sin(boxes[:, 6])[:, None]
    along = d[..., 0] * cos + d[..., 1] * sin
    across = -d[..., 0] * sin + d[..., 1] * cos
    inside = (
        (np.abs(along) <= boxes[:, 4:5] / 2)
        & (np.abs(across) <= boxes[:, 3:4] / 2)
        & (np.abs(d[..., 2]) <= boxes[:, 5:6] / 2)
    )
    return inside.sum(1)


# ----------------------------------------------------------------------------------- dataset
@dataclass
class SegLabels:
    target: Tensor  # [H, W] bool
    ignore: Tensor  # [H, W] bool
    boxes: VehicleBoxes
    sample_token: str
    scene: str


class VehicleSegEvalDataset(Dataset[tuple[SurroundViewSequence, SegLabels]]):
    """A :class:`NuScenesViDARDataset` item plus the BEV vehicle labels of its current frame."""

    def __init__(
        self,
        vidar_ds: NuScenesViDARDataset,
        bev_hw: tuple[int, int],
        pc_range: Sequence[float] = NUSCENES_PC_RANGE,
        min_visibility: int = 2,
        annotations: NuScenesAnnotations | None = None,
    ) -> None:
        self.vidar_ds = vidar_ds
        self.bev_hw: tuple[int, int] = (int(bev_hw[0]), int(bev_hw[1]))
        self.pc_range = tuple(pc_range)
        self.min_visibility = min_visibility
        self.annotations = annotations or NuScenesAnnotations(vidar_ds.db)

    def __len__(self) -> int:
        return len(self.vidar_ds)

    def sample_token(self, idx: int) -> str:
        ds = self.vidar_ds
        return ds.frames[ds.usable[idx]]["token"]

    def labels(self, idx: int) -> SegLabels:
        token = self.sample_token(idx)
        vb = self.annotations.vehicle_boxes(token)
        target, ignore = rasterize(vb, self.bev_hw, self.pc_range, self.min_visibility)
        return SegLabels(
            torch.from_numpy(target),
            torch.from_numpy(ignore),
            vb,
            token,
            self.vidar_ds.scene_name(idx),
        )

    def __getitem__(self, idx: int) -> tuple[SurroundViewSequence, SegLabels]:
        return self.vidar_ds[idx], self.labels(idx)


def collate_seg(
    items: Sequence[tuple[SurroundViewSequence, SegLabels]],
) -> tuple[SurroundViewSequence, list[SegLabels]]:
    return collate_sequences([s for s, _ in items]), [lb for _, lb in items]


# ----------------------------------------------------------------------------------- model
class BEVSegHead(nn.Module):
    """BEV features ``[B, H*W, C]`` -> vehicle logits ``[B, H, W]``."""

    def __init__(self, embed_dims: int, bev_hw: tuple[int, int], hidden: int = 64) -> None:
        super().__init__()
        self.bev_hw: tuple[int, int] = (int(bev_hw[0]), int(bev_hw[1]))
        self.net = nn.Sequential(
            nn.Conv2d(embed_dims, hidden, 3, padding=1, bias=False),
            nn.BatchNorm2d(hidden),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, 1, 1),
        )

    def forward(self, bev: Tensor) -> Tensor:
        b, length, c = bev.shape
        h, w = self.bev_hw
        if length != h * w:
            raise ValueError(f"BEV has {length} cells, head expects {h}x{w}")
        x = bev.transpose(1, 2).reshape(b, c, h, w)
        return self.net(x)[:, 0]


class LinearBEVProbe(nn.Module):
    """Linear probe: one shared affine classifier on every BEV feature vector, ``[B, H*W, C]`` ->
    vehicle logits ``[B, H, W]``.

    Each cell is classified from its own ``C``-d feature only (no spatial context, no position).
    Features are standardized with per-channel statistics of the probe's training features; that
    keeps the classifier affine (it folds into ``linear``) and only conditions the optimization.
    """

    def __init__(self, embed_dims: int, bev_hw: tuple[int, int]) -> None:
        super().__init__()
        self.bev_hw: tuple[int, int] = (int(bev_hw[0]), int(bev_hw[1]))
        self.register_buffer("mean", torch.zeros(embed_dims))
        self.register_buffer("std", torch.ones(embed_dims))
        self.linear = nn.Linear(embed_dims, 1)
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)

    mean: Tensor
    std: Tensor

    @torch.no_grad()
    def set_standardization(self, mean: Tensor, std: Tensor, eps: float = 1e-6) -> None:
        self.mean.copy_(mean)
        self.std.copy_(std.clamp_min(eps))

    def cell_logits(self, feats: Tensor) -> Tensor:
        """``[..., C]`` -> ``[...]`` logits (any leading shape)."""
        x = (feats.float() - self.mean) / self.std
        return self.linear(x)[..., 0]

    def forward(self, bev: Tensor) -> Tensor:
        b, length, _ = bev.shape
        h, w = self.bev_hw
        if length != h * w:
            raise ValueError(f"BEV has {length} cells, probe expects {h}x{w}")
        return self.cell_logits(bev).view(b, h, w)


@torch.no_grad()
def current_bev(model: ViDAR, batch: SurroundViewSequence) -> Tensor:
    """BEV map of the current frame ``[B, H*W, C]`` from a ViDAR model (history, then current)."""
    prev = model.encode_history(batch)
    return model.encode_frame(batch, batch.queue_length, prev)


# ----------------------------------------------------------------------------------- metrics
def _ratio(a: float, b: float) -> float | None:
    return float(a / b) if b else None


@dataclass
class _Counts:
    tp: int = 0
    fp: int = 0
    fn: int = 0

    def add(self, tp: int, fp: int, fn: int) -> None:
        self.tp, self.fp, self.fn = self.tp + tp, self.fp + fp, self.fn + fn

    def summary(self) -> dict[str, Any]:
        return {
            "iou": _ratio(self.tp, self.tp + self.fp + self.fn),
            "precision": _ratio(self.tp, self.tp + self.fp),
            "recall": _ratio(self.tp, self.tp + self.fn),
            "tp": self.tp,
            "fp": self.fp,
            "fn": self.fn,
        }


@dataclass
class SegAccumulator:
    """Split-level BEV segmentation metrics, plus where the errors are on the grid."""

    bev_hw: tuple[int, int]
    pc_range: Sequence[float] = NUSCENES_PC_RANGE
    min_visibility: int = 2
    total: _Counts = field(default_factory=_Counts)
    by_range: dict[str, _Counts] = field(default_factory=dict)
    objects: Counter = field(default_factory=Counter)  # (group, value, "n"|"hit") -> count
    samples: list[dict[str, Any]] = field(default_factory=list)

    def __post_init__(self) -> None:
        h, w = self.bev_hw
        self.tp_map = np.zeros((h, w), dtype=np.int64)
        self.fp_map = np.zeros((h, w), dtype=np.int64)
        self.fn_map = np.zeros((h, w), dtype=np.int64)
        self.ignore_map = np.zeros((h, w), dtype=np.int64)
        centres = bev_cell_centres(self.bev_hw, self.pc_range)
        self.cell_range = np.linalg.norm(centres, axis=-1)
        self.range_masks = {range_label(lo, hi): (self.cell_range >= lo) & (self.cell_range < hi)
                            for lo, hi in RANGE_BINS}  # fmt: skip
        self.by_range = {k: _Counts() for k in self.range_masks}

    def update(self, pred: Tensor | np.ndarray, labels: SegLabels) -> None:
        """``pred``: ``[H, W]`` bool prediction for one sample."""
        p = _np_bool(pred)
        t, ign = _np_bool(labels.target), _np_bool(labels.ignore)
        valid = ~ign
        tp, fp, fn = p & t, p & ~t & valid, ~p & t
        self.tp_map += tp
        self.fp_map += fp
        self.fn_map += fn
        self.ignore_map += ign
        self.total.add(int(tp.sum()), int(fp.sum()), int(fn.sum()))
        for k, m in self.range_masks.items():
            self.by_range[k].add(int(tp[m].sum()), int(fp[m].sum()), int(fn[m].sum()))
        n_tp, n_fp, n_fn = int(tp.sum()), int(fp.sum()), int(fn.sum())
        self.samples.append(
            {
                "sample_token": labels.sample_token,
                "scene": labels.scene,
                "iou": _ratio(n_tp, n_tp + n_fp + n_fn),
                "gt_cells": int(t.sum()),
                "tp": n_tp,
                "fp": n_fp,
                "fn": n_fn,
            }
        )
        self._update_objects(p, labels.boxes)

    def _update_objects(self, p: np.ndarray, vb: VehicleBoxes) -> None:
        masks = box_masks(vb.boxes, self.bev_hw, self.pc_range)
        for i in range(len(vb)):
            cells = int(masks[i].sum())
            if cells == 0:  # outside the grid, or smaller than a cell
                self.objects[("all", "no cells", "n")] += 1
                continue
            hit = p[masks[i]].sum() >= OBJECT_HIT_FRACTION * cells
            dist = float(np.hypot(*vb.boxes[i, :2]))
            rng = next(range_label(lo, hi) for lo, hi in RANGE_BINS if lo <= dist < hi)
            vis = VISIBILITY_LABELS.get(int(vb.visibility[i]), "unknown")
            groups = [("class", vb.cls[i]), ("visibility", vis)]
            if vb.visible(self.min_visibility)[i]:  # the protocol's objects: visible only
                groups += [("all", "visible"), ("range", rng)]
            for g in groups:
                self.objects[(*g, "n")] += 1
                self.objects[(*g, "hit")] += int(hit)

    @property
    def num_samples(self) -> int:
        return len(self.samples)

    def object_recall(self) -> dict[str, dict[str, dict[str, Any]]]:
        out: dict[str, dict[str, dict[str, Any]]] = {}
        for (group, value, kind), n in self.objects.items():
            if kind != "n":
                continue
            hit = self.objects.get((group, value, "hit"), 0)
            out.setdefault(group, {})[value] = {"objects": n, "found": hit,
                                                "recall": _ratio(hit, n) if value != "no cells" else None}  # fmt: skip
        return out

    def summary(self, include_maps: bool = True) -> dict[str, Any]:
        out: dict[str, Any] = {
            "num_samples": self.num_samples,
            "bev_hw": list(self.bev_hw),
            "pc_range": list(self.pc_range),
            "min_visibility": self.min_visibility,
            "object_hit_fraction": OBJECT_HIT_FRACTION,
            "cell_metrics": self.total.summary(),
            "cell_metrics_by_range": {k: c.summary() for k, c in self.by_range.items()},
            "object_recall": self.object_recall(),
            "per_sample": self.samples,
        }
        if include_maps:  # row = y (forward), column = x (right)
            out["maps"] = {
                "tp": self.tp_map.tolist(),
                "fp": self.fp_map.tolist(),
                "fn": self.fn_map.tolist(),
                "ignore": self.ignore_map.tolist(),
            }
        return out


def _np_bool(x: Tensor | np.ndarray) -> np.ndarray:
    if isinstance(x, Tensor):
        x = x.detach().cpu().numpy()
    return np.asarray(x, dtype=bool)
