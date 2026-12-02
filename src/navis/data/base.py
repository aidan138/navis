"""Dataset-agnostic base class for multi-camera sequence data."""

from __future__ import annotations

from torch.utils.data import Dataset

from navis.registry import Registry

DATASETS: Registry[Dataset] = Registry("dataset")
