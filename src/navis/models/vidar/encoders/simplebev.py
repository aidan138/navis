"""Simple-BEV History Encoder: parameter-free bilinear lifting instead of BEVFormer attention.

Follows Harley et al., "Simple-BEV: What Really Matters for Multi-Sensor BEV Perception?" (ICRA 2023),
Sec. III-B / Fig. 1 (right), with module structure modelled on the authors' release (``segnet.py``):

1. Image features (:class:`SimpleBEVNeck`): upsample ResNet stage-3 output, concatenate with
   stage-2 output, two 3x3 conv + InstanceNorm + ReLU, 1x1 conv -> ``C x H/8 x W/8``.
2. Lifting (:func:`lift_bilinear`): project every voxel center of a ``Z x H x W`` volume into every
   camera, bilinearly sample a sub-pixel feature, average over the cameras that see it.
3. Reduce (:class:`SimpleBEVHistoryEncoder`): fold height into channels and compress with a
   3x3 conv + InstanceNorm + GELU: ``(C*Z) x H x W -> C' x H x W``.
4. BEV ResNet (:class:`BEVResNet`): three ResNet-18 stages + additive skip upsampling.

ViDAR-specific additions (Simple-BEV itself is single-frame):

* Temporal fusion: the previous BEV map is warped into the current frame with the ego motion and
  concatenated with the current one (3x3 conv + InstanceNorm + GELU). Without a previous frame
  the current map stands in for it, like BEVFormer's temporal self-attention.
* Latent Rendering (ViDAR Sec. 3.2): by default right after lifting ("pre"). Bilinear-sampling
  lifting copies one pixel's feature along its whole ray, which is exactly the "ray-shaped
  feature" problem Latent Rendering was designed to fix.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from navis.models.vidar.backbone import BasicBlock
from navis.models.vidar.encoders.base import BEVEncoder, FrameGeometry
from navis.models.vidar.latent_rendering import LatentRenderBlock
from navis.models.vidar.ops.geometry import (
    PointCloudRange,
    bev_grid_2d,
    bev_grid_3d,
    metric_to_signed_grid,
    normalized_to_metric,
)

LatentRenderPosition = Literal["pre", "post"]


class UpsamplingConcat(nn.Module):
    """Upsample ``x_low`` to ``x``'s size, concatenate, then two conv-IN-ReLU blocks."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.InstanceNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.InstanceNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x_low: Tensor, x: Tensor) -> Tensor:
        up = F.interpolate(x_low, size=x.shape[-2:], mode="bilinear", align_corners=False)
        return self.conv(torch.cat([x, up], dim=1))


class UpsamplingAdd(nn.Module):
    """Upsample to the skip's size, 1x1 conv + InstanceNorm, add the skip."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 1, bias=False), nn.InstanceNorm2d(out_channels)
        )

    def forward(self, x: Tensor, skip: Tensor) -> Tensor:
        up = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.conv(up) + skip


class SimpleBEVNeck(nn.Module):
    """Stride-8 image features from (stride-8, stride-16) backbone outputs. Returns one level.

    With :class:`navis.models.vidar.backbone.ResNet` use ``out_indices=(1, 2)`` (stages 2 and 3).
    """

    def __init__(self, in_channels: Sequence[int], out_channels: int, mid_channels: int = 512):
        super().__init__()
        if len(in_channels) != 2:
            raise ValueError(f"expects (stride-8, stride-16) features, got {list(in_channels)}")
        self.out_channels = out_channels
        self.upsampling = UpsamplingConcat(in_channels[0] + in_channels[1], mid_channels)
        self.out_conv = nn.Conv2d(mid_channels, out_channels, 1)

    def forward(self, feats: Sequence[Tensor]) -> list[Tensor]:
        return [self.out_conv(self.upsampling(feats[1], feats[0]))]


def lift_bilinear(
    feats: Tensor, lidar2img: Tensor, img_hw: tuple[int, int], points: Tensor, eps: float = 1e-5
) -> tuple[Tensor, Tensor]:
    """Sample image features at the projection of 3D points, averaged over the cameras seeing them.

    Args:
        feats: ``[B, N, C, h, w]`` features covering the (padded) ``img_hw`` input.
        lidar2img: ``[B, N, 4, 4]`` column-vector LiDAR -> pixel projections.
        points: ``[P, 3]`` metric LiDAR-frame points.

    Returns:
        ``[B, C, P]`` valid-weighted mean and ``[B, 1, P]`` number of cameras seeing each point.
    """
    bs, num_cams, channels = feats.shape[:3]
    homo = torch.cat([points, torch.ones_like(points[:, :1])], -1).float()
    scale = homo.new_tensor([img_hw[1], img_hw[0]])
    total = feats.new_zeros(bs, channels, points.shape[0])
    count = feats.new_zeros(bs, 1, points.shape[0])
    for cam in range(num_cams):  # one camera at a time bounds peak memory
        proj = torch.einsum("bij,pj->bpi", lidar2img[:, cam].float(), homo)  # B, P, 4
        depth = proj[..., 2]
        grid = proj[..., :2] / depth.clamp(min=eps)[..., None] / scale * 2 - 1
        valid = ((depth > eps) & (grid.abs() < 1).all(-1)).to(feats.dtype)[:, None]  # B, 1, P
        sampled = F.grid_sample(
            feats[:, cam], grid[:, None].to(feats.dtype), mode="bilinear", align_corners=False
        )[:, :, 0]
        total = total + sampled * valid
        count = count + valid
    return total / (count + 1e-6), count


def warp_bev(bev: Tensor, cur_to_prev: Tensor, pc_range: PointCloudRange) -> Tensor:
    """Resample a previous frame's BEV map ``[B, C, H, W]`` on the current frame's grid.

    ``cur_to_prev`` is the row-vector current -> previous LiDAR transform. Cells that come from
    outside the previous map are zero.
    """
    bs, _, height, width = bev.shape
    grid = bev_grid_2d(height, width, bs, device=bev.device, dtype=bev.dtype)
    xy = normalized_to_metric(grid, pc_range)
    homo = torch.cat([xy, torch.zeros_like(xy[..., :1]), torch.ones_like(xy[..., :1])], -1)
    prev_xy = (homo @ cur_to_prev.to(bev.dtype))[..., :2]
    signed, _ = metric_to_signed_grid(prev_xy, height, width, pc_range)
    return F.grid_sample(
        bev, signed.view(bs, height, width, 2), mode="bilinear", align_corners=False
    )


def _basic_stage(inplanes: int, planes: int, stride: int) -> nn.Sequential:
    """Two ResNet BasicBlocks (a ResNet-18 stage)."""
    downsample = None
    if stride != 1 or inplanes != planes:
        downsample = nn.Sequential(
            nn.Conv2d(inplanes, planes, 1, stride=stride, bias=False), nn.BatchNorm2d(planes)
        )
    return nn.Sequential(
        BasicBlock(inplanes, planes, stride, downsample), BasicBlock(planes, planes)
    )


class BEVResNet(nn.Module):
    """Simple-BEV's BEV network: ResNet-18 stages 1-3 (from scratch) + additive skip upsampling
    back to the input resolution, then a conv head. ``[B, C, H, W] -> [B, C, H, W]``.

    ``width`` is the first stage's channels (stages: width, 2x, 4x). 64 is torchvision's ResNet-18,
    as in Simple-BEV; parameter names match ``torchvision.models.resnet18`` layers.
    """

    def __init__(self, channels: int, width: int = 64) -> None:
        super().__init__()
        self.first_conv = nn.Conv2d(channels, width, 7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(width)
        self.relu = nn.ReLU(inplace=True)
        self.layer1 = _basic_stage(width, width, 1)
        self.layer2 = _basic_stage(width, 2 * width, 2)
        self.layer3 = _basic_stage(2 * width, 4 * width, 2)
        for stage in (self.layer1, self.layer2, self.layer3):  # torchvision ResNet init
            for m in stage.modules():
                if isinstance(m, nn.Conv2d):
                    nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            for block in stage.modules():
                if isinstance(block, BasicBlock):
                    nn.init.zeros_(block.bn2.weight)  # zero_init_residual=True
        self.up3_skip = UpsamplingAdd(4 * width, 2 * width)
        self.up2_skip = UpsamplingAdd(2 * width, width)
        self.up1_skip = UpsamplingAdd(width, channels)
        self.feat_head = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.InstanceNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, 1),
        )

    def forward(self, x: Tensor) -> Tensor:
        skip1 = x
        x = self.layer1(self.relu(self.bn1(self.first_conv(x))))
        skip2 = x
        x = self.layer2(x)
        skip3 = x
        x = self.layer3(x)
        x = self.up3_skip(x, skip3)
        x = self.up2_skip(x, skip2)
        x = self.up1_skip(x, skip1)
        return self.feat_head(x)


def _conv_in_gelu(cin: int, cout: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.InstanceNorm2d(cout), nn.GELU()
    )


class SimpleBEVHistoryEncoder(BEVEncoder):
    """
    Args:
        image_channels: channels of the lifted image features (Simple-BEV: 128).
        num_z: vertical voxels over the point cloud range's z extent (Simple-BEV: 8).
        bev_width: first-stage width of the BEV ResNet (Simple-BEV: 64).
        temporal_fusion: warp + fuse the previous BEV map (ViDAR's history recurrence).
        latent_render: optional Latent Rendering block, applied ``latent_render_position``
            ("pre": after lifting/fusion, before the BEV ResNet; "post": on the output).
    """

    def __init__(
        self,
        embed_dims: int,
        bev_hw: tuple[int, int],
        pc_range: PointCloudRange,
        image_channels: int = 128,
        num_z: int = 8,
        temporal_fusion: bool = True,
        latent_render: LatentRenderBlock | None = None,
        latent_render_position: LatentRenderPosition = "pre",
        bev_width: int = 64,
    ) -> None:
        super().__init__()
        self.embed_dims, self.bev_hw = embed_dims, bev_hw
        self.pc_range = tuple(pc_range)
        self.image_channels, self.num_z = image_channels, num_z
        self.compressor = _conv_in_gelu(image_channels * num_z, embed_dims)
        self.temporal_fuser = _conv_in_gelu(2 * embed_dims, embed_dims) if temporal_fusion else None
        self.latent_render = latent_render
        self.latent_render_position = latent_render_position
        self.bev_net = BEVResNet(embed_dims, bev_width)

        grid = bev_grid_3d(bev_hw[0], bev_hw[1], num_z, num_z)[0]  # Z, H*W, 3 in [0, 1]
        self.register_buffer(
            "voxel_centers",
            normalized_to_metric(grid, self.pc_range).reshape(-1, 3),
            persistent=False,
        )
        self.voxel_centers: Tensor

    def _render(self, x: Tensor) -> Tensor:
        assert self.latent_render is not None
        return self.latent_render(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)

    def forward(
        self,
        mlvl_feats: Sequence[Tensor],
        frame: FrameGeometry,
        prev_bev: Tensor | None = None,
        has_prev: Tensor | None = None,
    ) -> Tensor:
        """See :meth:`BEVEncoder.forward`. Uses the first feature level only."""
        feats = mlvl_feats[0]
        bs, _, channels = feats.shape[:3]
        if channels != self.image_channels:
            raise ValueError(f"expected {self.image_channels}-channel features, got {channels}")
        bev_h, bev_w = self.bev_hw

        lifted, _ = lift_bilinear(feats, frame.lidar2img, frame.img_hw, self.voxel_centers)
        x = self.compressor(lifted.view(bs, channels * self.num_z, bev_h, bev_w))

        if self.temporal_fuser is not None:
            prev_map = x
            if prev_bev is not None:
                if frame.cur_to_prev is None:
                    raise ValueError("temporal fusion needs frame.cur_to_prev with a prev_bev")
                prev = prev_bev.transpose(1, 2).reshape(bs, self.embed_dims, bev_h, bev_w)
                warped = warp_bev(prev, frame.cur_to_prev, self.pc_range)
                if has_prev is None:
                    prev_map = warped
                else:
                    prev_map = torch.where(has_prev.view(bs, 1, 1, 1), warped, x)
            x = self.temporal_fuser(torch.cat([x, prev_map], dim=1))

        if self.latent_render is not None and self.latent_render_position == "pre":
            x = self._render(x)
        x = self.bev_net(x)
        if self.latent_render is not None and self.latent_render_position == "post":
            x = self._render(x)
        return x.flatten(2).transpose(1, 2)
