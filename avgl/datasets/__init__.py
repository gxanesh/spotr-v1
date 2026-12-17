"""AVGL++ datasets (SPOT-R release subset): University-1652 and SUES-200."""

from .base_dataset import BaseCrossViewDataset, CrossViewTripletDataset
from .university1652 import University1652Dataset
from .sues200 import SUES200Dataset
from .transforms import build_transforms

__all__ = [
    "BaseCrossViewDataset",
    "CrossViewTripletDataset",
    "University1652Dataset",
    "SUES200Dataset",
    "build_transforms",
]
