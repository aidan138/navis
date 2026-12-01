"""Projection to occupancy volumes (paper Eq. 1 ``Projection``; ViDAR ``ViDARHeadV1.forward_head``).

Each BEV map is projected to ``num_height`` occupancy logits per cell, not only for its own frame but
for ``pred_history`` earlier and ``pred_future`` later frames as auxiliary targets ("V1.multiframe").
Those extra frames are predicted as residuals on top of the frame's own prediction.
"""

from __future__ import annotations

import copy

import torch
from torch import Tensor, nn


class OccupancyHead(nn.Module):
    """One MLP per decoder layer: ``[..., C] -> [..., num_height * num_channels]``.

    Args:
        num_layers: decoder layers with auxiliary supervision (ViDAR: Future Decoder depth).
        pred_history: earlier frames predicted from each BEV map (ViDAR: 3).
        pred_future: later frames predicted from each BEV map (ViDAR: 1).
    """

    def __init__(
        self,
        embed_dims: int,
        num_layers: int,
        num_height: int = 16,
        num_pred_fcs: int = 0,
        pred_history: int = 3,
        pred_future: int = 1,
    ) -> None:
        super().__init__()
        self.num_height = num_height
        self.pred_history, self.pred_future = pred_history, pred_future
        self.num_channels = 1 + pred_history + pred_future
        branch: list[nn.Module] = []
        for _ in range(num_pred_fcs):
            branch += [nn.Linear(embed_dims, embed_dims), nn.LayerNorm(embed_dims), nn.ReLU(True)]
        branch.append(nn.Linear(embed_dims, self.num_channels * num_height))
        head = nn.Sequential(*branch)
        self.bev_pred_head = nn.ModuleList(copy.deepcopy(head) for _ in range(num_layers))

    @property
    def num_layers(self) -> int:
        return len(self.bev_pred_head)

    @property
    def current_channel(self) -> int:
        """Channel holding each BEV map's prediction of its own frame."""
        return self.pred_history

    def forward(self, bev_feats: Tensor) -> Tensor:
        """``[frames, layers, B, L, C]`` -> ``[frames, layers, channels, B, L, num_height]`` logits."""
        preds = []
        for lvl in range(bev_feats.shape[1]):
            pred = self.bev_pred_head[lvl](bev_feats[:, lvl])
            pred = pred.view(*pred.shape[:-1], self.num_height, self.num_channels)
            base = pred[..., self.pred_history : self.pred_history + 1]
            pred = torch.cat(
                [
                    pred[..., : self.pred_history] + base,
                    base,
                    pred[..., self.pred_history + 1 :] + base,
                ],
                -1,
            )
            preds.append(pred.permute(0, 4, 1, 2, 3))
        return torch.stack(preds, 1).contiguous()
