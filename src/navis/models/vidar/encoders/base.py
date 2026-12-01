"""Interface shared by ViDAR History Encoders (paper Sec. 3.1 (a): "it can be any visual BEV encoder").

A History Encoder turns one frame of multi-camera image features into a BEV map, conditioned on the
BEV map of the previous frame. :class:`navis.models.vidar.ViDAR` runs it recurrently over the
history queue, so any subclass of :class:`BEVEncoder` can be swapped in.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass

from torch import Tensor, nn

from navis.data.sequence import SurroundViewSequence


@dataclass
class FrameGeometry:
    """Per-frame sensor geometry, sliced from a :class:`SurroundViewSequence`.

    Encoders use the parts they need: BEVFormer aligns history with ``can_bus`` +
    ``lidar2global_rotation``; Simple-BEV uses ``lidar2img`` and ``cur_to_prev``.
    """

    lidar2img: Tensor  # [B, N, 4, 4]
    img_hw: tuple[int, int]  # (padded) input image size, normalizes pixel coordinates
    can_bus: Tensor  # [B, 18]
    lidar2global_rotation: Tensor  # [B, 3, 3]
    cur_to_prev: Tensor | None = None  # [B, 4, 4] row-vector: this frame -> previous frame
    cam_ids: Tensor | None = None  # [N] which nuScenes camera each image is

    @classmethod
    def from_sequence(cls, seq: SurroundViewSequence, t: int) -> FrameGeometry:
        cur_to_prev = seq.cur2ref[:, t] @ seq.ref2cur[:, t - 1] if t > 0 else None
        return cls(
            lidar2img=seq.lidar2img[:, t],
            img_hw=seq.image_hw,
            can_bus=seq.can_bus[:, t],
            lidar2global_rotation=seq.lidar2global_rotation[:, t],
            cur_to_prev=cur_to_prev,
            cam_ids=seq.cam_ids,
        )


class BEVEncoder(nn.Module, ABC):
    """Base class for History Encoders. Subclasses set ``embed_dims`` and ``bev_hw``."""

    embed_dims: int
    bev_hw: tuple[int, int]

    @abstractmethod
    def forward(
        self,
        mlvl_feats: Sequence[Tensor],
        frame: FrameGeometry,
        prev_bev: Tensor | None = None,
        has_prev: Tensor | None = None,
    ) -> Tensor:
        """
        Args:
            mlvl_feats: neck outputs, per level ``[B, N, C, h, w]``.
            frame: geometry of the frame being encoded.
            prev_bev: ``[B, bev_h * bev_w, embed_dims]`` BEV of the previous frame.
            has_prev: ``[B]`` bool, which samples' ``prev_bev`` is valid (same scene).
                Defaults to all when ``prev_bev`` is given.

        Returns:
            ``[B, bev_h * bev_w, embed_dims]``.
        """
