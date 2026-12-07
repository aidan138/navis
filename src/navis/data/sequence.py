"""A batched multi-camera driving sequence with the geometry BEV models need.

Model-agnostic: anything producing it (nuScenes loader, synthetic generator, view masking) can feed
any model consuming it (e.g. :class:`navis.models.vidar.ViDAR`). The fields replace the mmdet
``img`` + ``img_metas`` dicts of the ViDAR codebase.

Shapes for the nuScenes ViDAR pre-training setting (``queue_length=4``, ``future_length=F``):

======================  =========================  ==============================================
field                   shape                      ViDAR source
======================  =========================  ==============================================
images                  [B, 5, 6, 3, 928, 1600]    ``img`` (900x1600, padded to a multiple of 32)
lidar2img               [B, 5, 6, 4, 4]            ``img_metas[t]['lidar2img']``
can_bus                 [B, 5, 18]                 ``img_metas[t]['can_bus']`` (deltas)
lidar2global_rotation   [B, 5, 3, 3]               ``img_metas[t]['lidar2global_rotation']``
prev_bev_exists         [B, 5]                     ``img_metas[t]['prev_bev_exists']``
future_can_bus          [B, F+1, 18]               ``img_metas[cur]['future_can_bus']``
cur2ref / ref2cur       [B, 5+F, 4, 4]             ``total_cur2ref/ref2cur_lidar_transform``
points                  B x [P, 5]                 ``gt_points``: x, y, z, intensity, frame index
flipped                 [B]                        ``aug_param['CropResizeFlipImage_param'][-1]``
======================  =========================  ==============================================

Frame index convention: ``0..Q-1`` history, ``Q`` current (reference), ``Q+1..Q+F`` future.
Transforms are row-vector (``p_ref = [x, y, z, 1] @ cur2ref[t]``) as written by the ViDAR dataset.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, fields, replace
from typing import Any

import torch
from torch import Tensor


@dataclass
class SurroundViewSequence:
    images: Tensor
    lidar2img: Tensor
    can_bus: Tensor
    lidar2global_rotation: Tensor
    prev_bev_exists: Tensor
    future_can_bus: Tensor
    cur2ref: Tensor
    ref2cur: Tensor
    points: list[Tensor]
    flipped: Tensor | None = None
    cam_ids: Tensor | None = None  # rows of the camera embedding for each image (camera subsets)

    def __post_init__(self) -> None:
        bs, num_frames, num_cams = self.images.shape[:3]
        expect = {
            "lidar2img": (bs, num_frames, num_cams, 4, 4),
            "can_bus": (bs, num_frames, 18),
            "lidar2global_rotation": (bs, num_frames, 3, 3),
            "prev_bev_exists": (bs, num_frames),
        }
        for name, shape in expect.items():
            got = tuple(getattr(self, name).shape)
            if got != shape:
                raise ValueError(f"{name}: expected shape {shape}, got {got}")
        if self.cur2ref.shape[1] < num_frames or self.cur2ref.shape != self.ref2cur.shape:
            raise ValueError("cur2ref / ref2cur must be [B, T + F, 4, 4] with T = images.shape[1]")
        if len(self.points) != bs:
            raise ValueError(f"points: expected {bs} tensors, got {len(self.points)}")

    @property
    def batch_size(self) -> int:
        return self.images.shape[0]

    @property
    def queue_length(self) -> int:
        """History frames before the current one."""
        return self.images.shape[1] - 1

    @property
    def num_future(self) -> int:
        return self.future_can_bus.shape[1] - 1

    @property
    def image_hw(self) -> tuple[int, int]:
        return (self.images.shape[-2], self.images.shape[-1])

    def _map(self, fn: Any) -> SurroundViewSequence:
        changes: dict[str, Any] = {}
        for f in fields(self):
            value = getattr(self, f.name)
            if isinstance(value, Tensor):
                changes[f.name] = fn(value)
            elif isinstance(value, list):
                changes[f.name] = [fn(v) for v in value]
        return replace(self, **changes)

    def to(self, device: torch.device | str, non_blocking: bool = False) -> SurroundViewSequence:
        return self._map(lambda t: t.to(device, non_blocking=non_blocking))

    def pin_memory(self) -> SurroundViewSequence:
        """Page-locked copy; ``DataLoader(pin_memory=True)`` calls this on every batch."""
        return self._map(lambda t: t.pin_memory())


def collate_sequences(items: Sequence[SurroundViewSequence]) -> SurroundViewSequence:
    """Concatenate sequences along the batch dimension (a ``DataLoader`` ``collate_fn``).

    All items must share frame count, cameras and image size; ``cam_ids`` is taken from the first.
    """
    if not items:
        raise ValueError("nothing to collate")
    first = items[0]
    changes: dict[str, Any] = {}
    for f in fields(first):
        values = [getattr(s, f.name) for s in items]
        if f.name == "points":
            changes[f.name] = [p for v in values for p in v]
        elif f.name == "cam_ids":
            if any(v is not None and not torch.equal(v, values[0]) for v in values):
                raise ValueError("cannot collate sequences with different camera sets")
            changes[f.name] = values[0]
        elif values[0] is None:
            changes[f.name] = None
        else:
            changes[f.name] = torch.cat(values)
    return replace(first, **changes)
