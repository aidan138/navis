"""Image backbone: mmdet ``ResNet`` (caffe/pytorch style, optional DCNv2), no mmcv dependency.

ViDAR's History Encoder uses ResNet101-DCN (caffe style, DCNv2 in stages 3-4, frozen stem + stage 1,
frozen BatchNorm). Parameter names match mmdet (``conv1``, ``layer3.0.conv2.conv_offset`` ...), so an
mmdet/ViDAR checkpoint's ``img_backbone.*`` weights load directly.

Any module returning a list of ``[N, C_i, H_i, W_i]`` maps and exposing ``out_channels`` can replace it.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Literal

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torchvision.ops import deform_conv2d

Style = Literal["pytorch", "caffe"]


class ModulatedDeformConv2d(nn.Module):
    """DCNv2 with its own offset/mask predictor (mmcv ``ModulatedDeformConv2dPack``)."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        padding: int = 0,
        dilation: int = 1,
        deform_groups: int = 1,
        bias: bool = False,
    ) -> None:
        super().__init__()
        self.stride, self.padding, self.dilation = stride, padding, dilation
        self.weight = nn.Parameter(torch.empty(out_channels, in_channels, kernel_size, kernel_size))
        self.bias = nn.Parameter(torch.zeros(out_channels)) if bias else None
        self.conv_offset = nn.Conv2d(
            in_channels,
            deform_groups * 3 * kernel_size * kernel_size,
            kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            bias=True,
        )
        stdv = 1.0 / math.sqrt(in_channels * kernel_size * kernel_size)
        nn.init.uniform_(self.weight, -stdv, stdv)
        nn.init.zeros_(self.conv_offset.weight)
        nn.init.zeros_(self.conv_offset.bias)  # type: ignore[arg-type]  # bias=True

    def forward(self, x: Tensor) -> Tensor:
        o1, o2, mask = torch.chunk(self.conv_offset(x), 3, dim=1)
        offset = torch.cat((o1, o2), dim=1)
        return deform_conv2d(
            x,
            offset,
            self.weight,
            self.bias,
            stride=self.stride,
            padding=self.padding,
            dilation=self.dilation,
            mask=torch.sigmoid(mask),
        )


def _conv3x3(cin: int, cout: int, stride: int, dcn: bool) -> nn.Module:
    if dcn:
        return ModulatedDeformConv2d(cin, cout, 3, stride=stride, padding=1)
    return nn.Conv2d(cin, cout, 3, stride=stride, padding=1, bias=False)


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(
        self,
        inplanes: int,
        planes: int,
        stride: int = 1,
        downsample: nn.Module | None = None,
        style: Style = "pytorch",
        dcn: bool = False,
    ) -> None:
        super().__init__()
        if dcn:
            raise ValueError("DCN is not supported in BasicBlock (same as mmdet)")
        self.conv1 = nn.Conv2d(inplanes, planes, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.downsample = downsample

    @property
    def last_norm(self) -> nn.BatchNorm2d:
        return self.bn2

    def forward(self, x: Tensor) -> Tensor:
        identity = x if self.downsample is None else self.downsample(x)
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = self.bn2(self.conv2(out))
        return F.relu(out + identity, inplace=True)


class Bottleneck(nn.Module):
    expansion = 4

    def __init__(
        self,
        inplanes: int,
        planes: int,
        stride: int = 1,
        downsample: nn.Module | None = None,
        style: Style = "pytorch",
        dcn: bool = False,
    ) -> None:
        super().__init__()
        # caffe style strides in the first 1x1 conv, pytorch style in the 3x3 conv.
        conv1_stride, conv2_stride = (stride, 1) if style == "caffe" else (1, stride)
        self.conv1 = nn.Conv2d(inplanes, planes, 1, stride=conv1_stride, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = _conv3x3(planes, planes, conv2_stride, dcn)
        self.bn2 = nn.BatchNorm2d(planes)
        self.conv3 = nn.Conv2d(planes, planes * self.expansion, 1, bias=False)
        self.bn3 = nn.BatchNorm2d(planes * self.expansion)
        self.downsample = downsample

    @property
    def last_norm(self) -> nn.BatchNorm2d:
        return self.bn3

    def forward(self, x: Tensor) -> Tensor:
        identity = x if self.downsample is None else self.downsample(x)
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = F.relu(self.bn2(self.conv2(out)), inplace=True)
        out = self.bn3(self.conv3(out))
        return F.relu(out + identity, inplace=True)


ARCH: dict[int, tuple[type[BasicBlock] | type[Bottleneck], tuple[int, ...]]] = {
    18: (BasicBlock, (2, 2, 2, 2)),
    34: (BasicBlock, (3, 4, 6, 3)),
    50: (Bottleneck, (3, 4, 6, 3)),
    101: (Bottleneck, (3, 4, 23, 3)),
    152: (Bottleneck, (3, 8, 36, 3)),
}


class ResNet(nn.Module):
    """mmdet ResNet. Returns the feature maps of ``out_indices`` (0-based stage indices).

    Args:
        frozen_stages: stem + this many stages get ``requires_grad=False`` and stay in eval mode.
        norm_eval: keep every BatchNorm in eval mode during training (ViDAR: True).
        norm_requires_grad: train BatchNorm affine params (ViDAR: False).
        dcn_stages: per-stage flag for DCNv2 in the 3x3 conv (ViDAR: stages 3 and 4).

    Stages after the last of ``out_indices`` are not built (Simple-BEV uses stages 2-3 only), so
    loading a full ResNet checkpoint then needs ``strict=False``.
    """

    def __init__(
        self,
        depth: int = 101,
        in_channels: int = 3,
        base_channels: int = 64,
        out_indices: Sequence[int] = (1, 2, 3),
        frozen_stages: int = 1,
        norm_eval: bool = True,
        norm_requires_grad: bool = False,
        style: Style = "caffe",
        dcn_stages: Sequence[bool] = (False, False, True, True),
    ) -> None:
        super().__init__()
        block, stage_blocks = ARCH[depth]
        self.out_indices = tuple(out_indices)
        self.frozen_stages = frozen_stages
        self.norm_eval = norm_eval

        self.conv1 = nn.Conv2d(in_channels, base_channels, 7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(base_channels)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        inplanes = base_channels
        self.stage_channels: list[int] = []
        self.layer_names: list[str] = []
        for i, num_blocks in enumerate(stage_blocks[: max(self.out_indices) + 1]):
            planes = base_channels * 2**i
            stride = 1 if i == 0 else 2
            downsample: nn.Module | None = None
            if stride != 1 or inplanes != planes * block.expansion:
                downsample = nn.Sequential(
                    nn.Conv2d(inplanes, planes * block.expansion, 1, stride=stride, bias=False),
                    nn.BatchNorm2d(planes * block.expansion),
                )
            blocks: list[nn.Module] = [
                block(inplanes, planes, stride, downsample, style=style, dcn=dcn_stages[i])
            ]
            inplanes = planes * block.expansion
            blocks += [
                block(inplanes, planes, style=style, dcn=dcn_stages[i])
                for _ in range(1, num_blocks)
            ]
            name = f"layer{i + 1}"
            self.add_module(name, nn.Sequential(*blocks))
            self.layer_names.append(name)
            self.stage_channels.append(inplanes)

        self._init_weights()
        for m in self.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.requires_grad_(norm_requires_grad)
        self._freeze_stages()

    @property
    def out_channels(self) -> list[int]:
        return [self.stage_channels[i] for i in self.out_indices]

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
        for m in self.modules():
            if isinstance(m, ModulatedDeformConv2d):
                nn.init.zeros_(m.conv_offset.weight)
                nn.init.zeros_(m.conv_offset.bias)  # type: ignore[arg-type]  # bias=True
            if isinstance(m, BasicBlock | Bottleneck):  # mmdet zero_init_residual=True
                nn.init.zeros_(m.last_norm.weight)

    def _frozen_modules(self) -> list[nn.Module]:
        if self.frozen_stages < 0:
            return []
        mods: list[nn.Module] = [self.conv1, self.bn1]
        mods += [getattr(self, n) for n in self.layer_names[: self.frozen_stages]]
        return mods

    def _freeze_stages(self) -> None:
        for m in self._frozen_modules():
            m.eval()
            m.requires_grad_(False)

    def train(self, mode: bool = True) -> ResNet:
        super().train(mode)
        self._freeze_stages()
        if mode and self.norm_eval:
            for m in self.modules():
                if isinstance(m, nn.BatchNorm2d):
                    m.eval()
        return self

    def forward(self, x: Tensor) -> list[Tensor]:
        x = self.maxpool(F.relu(self.bn1(self.conv1(x)), inplace=True))
        outs = []
        for i, name in enumerate(self.layer_names):
            x = getattr(self, name)(x)
            if i in self.out_indices:
                outs.append(x)
        return outs
