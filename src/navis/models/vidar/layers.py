"""Small building blocks ViDAR took from mmcv/mmdet: FFN and learned BEV positional encoding."""

from __future__ import annotations

import torch
from torch import Tensor, nn


class FFN(nn.Module):
    """mmcv ``FFN`` (``num_fcs=2``, ReLU, ``add_identity=True``): ``x + fc2(drop(relu(fc1(x))))``.

    Submodule names mirror mmcv (``layers.0.0`` / ``layers.1``) so checkpoints map one-to-one.
    """

    def __init__(self, embed_dims: int, feedforward_channels: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Sequential(
                nn.Linear(embed_dims, feedforward_channels),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout),
            ),
            nn.Linear(feedforward_channels, embed_dims),
            nn.Dropout(dropout),
        )

    def forward(self, x: Tensor) -> Tensor:
        return x + self.layers(x)


class LearnedPositionalEncoding(nn.Module):
    """mmdet ``LearnedPositionalEncoding``: concat(col_embed[x], row_embed[y]) per BEV cell."""

    def __init__(self, num_feats: int, row_num_embed: int, col_num_embed: int) -> None:
        super().__init__()
        self.num_feats = num_feats
        self.row_embed = nn.Embedding(row_num_embed, num_feats)
        self.col_embed = nn.Embedding(col_num_embed, num_feats)
        nn.init.uniform_(self.row_embed.weight)  # mmdet init_cfg=Uniform(layer='Embedding')
        nn.init.uniform_(self.col_embed.weight)

    def forward(self, bs: int, h: int, w: int) -> Tensor:
        """Returns ``[bs, 2 * num_feats, h, w]``."""
        device = self.row_embed.weight.device
        x_embed = self.col_embed(torch.arange(w, device=device))  # [w, F]
        y_embed = self.row_embed(torch.arange(h, device=device))  # [h, F]
        pos = torch.cat((x_embed[None].expand(h, w, -1), y_embed[:, None].expand(h, w, -1)), dim=-1)
        return pos.permute(2, 0, 1)[None].expand(bs, -1, -1, -1)


def xavier_init_(module: nn.Module, bias: float = 0.0) -> None:
    """mmcv ``xavier_init(module, distribution='uniform', bias=0)`` applied to every Linear/Conv."""
    for m in module.modules():
        if isinstance(m, nn.Linear | nn.Conv2d):
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.constant_(m.bias, bias)
