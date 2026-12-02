"""Base class for multi-view models with an internal memory."""

from __future__ import annotations

from torch import nn

from navis.registry import Registry

MODELS: Registry[nn.Module] = Registry("model")
