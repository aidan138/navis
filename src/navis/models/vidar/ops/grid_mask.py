"""GridMask image augmentation (port of ``projects/mmdet3d_plugin/models/utils/grid_mask.py``).

ViDAR always uses ``rotate=1`` (i.e. no rotation), so the PIL rotation path is dropped. Uses the torch
RNG instead of numpy so ``torch.manual_seed`` makes it reproducible.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn


def _randint(low: int, high: int) -> int:
    return int(torch.randint(low, high, ()).item())


class GridMask(nn.Module):
    def __init__(
        self,
        use_h: bool = True,
        use_w: bool = True,
        ratio: float = 0.5,
        mode: int = 1,
        prob: float = 0.7,
        offset: bool = False,
    ) -> None:
        super().__init__()
        self.use_h = use_h
        self.use_w = use_w
        self.ratio = ratio
        self.mode = mode
        self.prob = prob
        self.offset = offset

    def forward(self, x: Tensor) -> Tensor:
        """``x``: ``[N, C, H, W]``. Identity in eval mode or with probability ``1 - prob``."""
        if not self.training or torch.rand(()).item() > self.prob:
            return x
        _, _, h, w = x.shape
        hh, ww = int(1.5 * h), int(1.5 * w)
        d = _randint(2, h)
        length = min(max(int(d * self.ratio + 0.5), 1), d - 1)
        mask = torch.ones((hh, ww), dtype=x.dtype, device=x.device)
        st_h, st_w = _randint(0, d), _randint(0, d)
        if self.use_h:
            for i in range(hh // d):
                s = d * i + st_h
                mask[s : min(s + length, hh), :] = 0
        if self.use_w:
            for i in range(ww // d):
                s = d * i + st_w
                mask[:, s : min(s + length, ww)] = 0
        top, left = (hh - h) // 2, (ww - w) // 2
        mask = mask[top : top + h, left : left + w]
        if self.mode == 1:
            mask = 1 - mask
        if self.offset:
            noise = 2 * (torch.rand((h, w), dtype=x.dtype, device=x.device) - 0.5)
            return x * mask + noise * (1 - mask)
        return x * mask
