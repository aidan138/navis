"""Feature pyramid neck (mmdet ``FPN`` without ``ConvModule``).

Checkpoint note: mmdet names the convs ``lateral_convs.i.conv`` / ``fpn_convs.i.conv``; here they are
plain ``nn.Conv2d`` (``lateral_convs.i`` / ``fpn_convs.i``), so drop the ``.conv`` when loading.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import torch.nn.functional as F
from torch import Tensor, nn

ExtraConvs = Literal["on_input", "on_lateral", "on_output"] | None


class FPN(nn.Module):
    def __init__(
        self,
        in_channels: Sequence[int],
        out_channels: int,
        num_outs: int,
        add_extra_convs: ExtraConvs = "on_output",
        relu_before_extra_convs: bool = True,
    ) -> None:
        super().__init__()
        self.in_channels = list(in_channels)
        self.out_channels = out_channels
        self.num_outs = num_outs
        self.add_extra_convs = add_extra_convs
        self.relu_before_extra_convs = relu_before_extra_convs

        self.lateral_convs = nn.ModuleList(nn.Conv2d(c, out_channels, 1) for c in self.in_channels)
        self.fpn_convs = nn.ModuleList(
            nn.Conv2d(out_channels, out_channels, 3, padding=1) for _ in self.in_channels
        )
        num_extra = num_outs - len(self.in_channels)
        if add_extra_convs is not None:
            for i in range(num_extra):
                cin = (
                    self.in_channels[-1]
                    if i == 0 and add_extra_convs == "on_input"
                    else out_channels
                )
                self.fpn_convs.append(nn.Conv2d(cin, out_channels, 3, stride=2, padding=1))

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, feats: Sequence[Tensor]) -> list[Tensor]:
        laterals = [conv(f) for conv, f in zip(self.lateral_convs, feats, strict=True)]
        for i in range(len(laterals) - 1, 0, -1):
            laterals[i - 1] = laterals[i - 1] + F.interpolate(
                laterals[i], size=laterals[i - 1].shape[2:], mode="nearest"
            )
        n = len(laterals)
        outs = [self.fpn_convs[i](laterals[i]) for i in range(n)]
        if self.num_outs > n:
            if self.add_extra_convs is None:
                for _ in range(self.num_outs - n):
                    outs.append(F.max_pool2d(outs[-1], 1, stride=2))
            else:
                source = {"on_input": feats[-1], "on_lateral": laterals[-1], "on_output": outs[-1]}[
                    self.add_extra_convs
                ]
                outs.append(self.fpn_convs[n](source))
                for i in range(n + 1, self.num_outs):
                    x = F.relu(outs[-1]) if self.relu_before_extra_convs else outs[-1]
                    outs.append(self.fpn_convs[i](x))
        return outs
