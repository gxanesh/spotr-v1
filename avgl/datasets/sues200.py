"""
SUES-200 Dataset Loader for AVGL++
Multi-height drone to satellite matching (200 locations, 4 altitudes).
"""

from pathlib import Path
from typing import Optional, Callable, List

from .base_dataset import BaseCrossViewDataset


class SUES200Dataset(BaseCrossViewDataset):
    """
    SUES-200 Dataset

    Multi-height multi-scene cross-view benchmark with drone images
    captured at 150m, 200m, 250m, and 300m altitudes.

    Dataset structure:
        SUES-200/
        ├── drone-view/
        │   ├── 0001/
        │   │   ├── 150/    (50 images: 0.jpg - 49.jpg)
        │   │   ├── 200/
        │   │   ├── 250/
        │   │   └── 300/
        │   └── ...
        └── satellite-view/
            ├── 0001/
            │   └── 0.png
            └── ...

    Split: locations 0001-0120 = train, 0121-0200 = test (120/80)

    Reference:
        Zhu et al., "SUES-200: A Multi-height Multi-scene Cross-view
        Image Benchmark Across Drone and Satellite", 2022
    """

    DOMAIN_ID = 3  # SUES-200 domain identifier

    # Default train/test split by location ID
    TRAIN_LOCATIONS = list(range(1, 121))   # 0001-0120
    TEST_LOCATIONS = list(range(121, 201))  # 0121-0200

    ALL_HEIGHTS = [150, 200, 250, 300]

    def __init__(
        self,
        root: str,
        split: str = 'train',
        heights: Optional[List[int]] = None,
        transform: Optional[Callable] = None,
        query_transform: Optional[Callable] = None,
        reference_transform: Optional[Callable] = None,
        images_per_location: int = -1,
        **kwargs
    ):
        """
        Initialize SUES-200 dataset.

        Args:
            root: Path to SUES-200 dataset
            split: 'train' or 'test'
            heights: List of drone heights to include (default: all 4)
            transform: Transform for both images
            query_transform: Transform for query (drone) images
            reference_transform: Transform for reference (satellite) images
            images_per_location: Max drone images per location per height (-1 for all)
        """
        self.heights = heights or self.ALL_HEIGHTS
        self.images_per_location = images_per_location

        super().__init__(
            root=root,
            split=split,
            transform=transform,
            query_transform=query_transform,
            reference_transform=reference_transform,
            **kwargs
        )

    def _load_samples(self):
        """Load SUES-200 samples based on split and heights.

        Adds a contiguous 0..N-1 ``class_idx`` (and ``num_classes_train``
        attribute) on the dataset so the Sub-center ArcFace head can size
        itself from the dataset — same convention as ``University1652Dataset``.
        """
        if self.split == 'train':
            locations = self.TRAIN_LOCATIONS
        else:
            locations = self.TEST_LOCATIONS

        # Class map: ALWAYS keyed off TRAIN_LOCATIONS so the ArcFace head's
        # indices are stable across train/test reloads. Sorted by location
        # id for cross-rank determinism.
        sorted_train = sorted(self.TRAIN_LOCATIONS)
        self.class_map = {loc: idx for idx, loc in enumerate(sorted_train)}
        self.num_classes_train = len(self.class_map)

        drone_dir = self.root / 'drone-view'
        sat_dir = self.root / 'satellite-view'

        for loc_id in locations:
            loc_str = f'{loc_id:04d}'
            sat_img = sat_dir / loc_str / '0.png'

            if not sat_img.exists():
                continue

            class_idx = self.class_map.get(loc_id, -1)

            for height in self.heights:
                height_dir = drone_dir / loc_str / str(height)
                if not height_dir.exists():
                    continue

                drone_images = sorted(height_dir.glob('*.jpg'))

                if self.images_per_location > 0:
                    drone_images = drone_images[:self.images_per_location]

                for drone_img in drone_images:
                    self.samples.append({
                        'query_path': str(drone_img),
                        'reference_path': str(sat_img),
                        'domain': self.DOMAIN_ID,
                        'building_id': loc_str,
                        'class_idx': class_idx,
                        'label': loc_id,
                        'height': height,
                    })

        print(f"SUES-200 ({self.split}): {len(self.samples)} samples "
              f"({len(locations)} locations, heights={self.heights}, "
              f"train_classes={self.num_classes_train})")
