"""
University-1652 Dataset Loader for AVGL++
Drone to satellite matching for university buildings.
"""

import json
from pathlib import Path
from typing import Dict, List, Optional, Callable

from .base_dataset import BaseCrossViewDataset


# Persisted class map: sorted train-split folder name → contiguous 0..N-1 index.
# Required by Sub-center ArcFace (Phase 1) since raw int(folder_name) labels are
# sparse (train folders start at 0839) and disjoint from the test split.
_CLASS_MAP_PATH = Path(__file__).resolve().parents[2] / 'data' / 'u1652_class_map.json'


class University1652Dataset(BaseCrossViewDataset):
    """
    University-1652 Dataset
    
    Multi-view multi-source geo-localization dataset containing
    1652 university buildings from around the world with drone,
    satellite, and ground views.
    
    Dataset structure:
        University-1652/
        ├── train/
        │   ├── drone/
        │   │   ├── 0839/
        │   │   │   ├── image-01.jpeg
        │   │   │   ├── image-02.jpeg
        │   │   │   └── ...
        │   │   └── ...
        │   ├── satellite/
        │   │   ├── 0839/
        │   │   │   └── 0839.jpg
        │   │   └── ...
        │   ├── google/            # Ground-level from Google Street View
        │   └── street/            # Street-level images
        └── test/
            ├── query_drone/
            ├── query_satellite/
            ├── query_street/
            ├── gallery_drone/
            ├── gallery_satellite/
            └── gallery_street/
    
    Reference:
        Zheng et al., "University-1652: A Multi-view Multi-source Benchmark", ACM MM 2020
    """
    
    DOMAIN_ID = 2  # University-1652 domain identifier
    
    # Supported image extensions
    IMAGE_EXTENSIONS = ['*.jpeg', '*.jpg', '*.png', '*.JPEG', '*.JPG', '*.PNG']
    
    def __init__(
        self,
        root: str,
        split: str = 'train',
        query_view: str = 'drone',
        gallery_view: str = 'satellite',
        transform: Optional[Callable] = None,
        query_transform: Optional[Callable] = None,
        reference_transform: Optional[Callable] = None,
        images_per_building: int = 1,
        **kwargs
    ):
        """
        Initialize University-1652 dataset.
        
        Args:
            root: Path to University-1652 dataset
            split: 'train' or 'test'
            query_view: View for query ('drone', 'satellite', 'google', 'street')
            gallery_view: View for reference ('drone', 'satellite', 'google', 'street')
            transform: Transform for both images
            query_transform: Transform for query images
            reference_transform: Transform for reference images
            images_per_building: Number of query images to use per building (-1 for all)
        """
        self.query_view = query_view
        self.gallery_view = gallery_view
        self.images_per_building = images_per_building
        
        super().__init__(
            root=root,
            split=split,
            transform=transform,
            query_transform=query_transform,
            reference_transform=reference_transform,
            **kwargs
        )
    
    def _load_samples(self):
        """Load University-1652 samples."""
        # Load class map (sorted train folder name → contiguous 0..N-1 index).
        # Built lazily from train/drone folders the first time it's needed;
        # cached to data/u1652_class_map.json for cross-rank determinism in DDP.
        self.class_map: Dict[str, int] = self._load_or_build_class_map()
        self.num_classes_train = len(self.class_map)

        if self.split == 'train':
            self._load_train_samples()
        else:
            self._load_test_samples()

        print(f"University-1652: Loaded {len(self.samples)} samples "
              f"(query: {self.query_view}, gallery: {self.gallery_view}, "
              f"train_classes={self.num_classes_train})")

    def _load_or_build_class_map(self) -> Dict[str, int]:
        """Load persisted class map from data/u1652_class_map.json, or build it.

        The mapping is built once from sorted ``train/drone`` folder names so
        every rank in a DDP job sees identical class indices.
        """
        if _CLASS_MAP_PATH.exists():
            with open(_CLASS_MAP_PATH, 'r') as f:
                return json.load(f)

        train_drone = self.root / 'train' / 'drone'
        if not train_drone.exists():
            print(f"  Warning: {train_drone} not found; class map will be empty")
            return {}
        folder_names = sorted(d.name for d in train_drone.iterdir() if d.is_dir())
        class_map = {name: idx for idx, name in enumerate(folder_names)}
        _CLASS_MAP_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(_CLASS_MAP_PATH, 'w') as f:
            json.dump(class_map, f, indent=2)
        print(f"  Built U-1652 class map ({len(class_map)} classes) → {_CLASS_MAP_PATH}")
        return class_map
    
    def _get_images_in_folder(self, folder: Path) -> List[Path]:
        """Get all image files in a folder with any supported extension."""
        images = []
        for ext in self.IMAGE_EXTENSIONS:
            images.extend(folder.glob(ext))
        return sorted(images)
    
    def _load_train_samples(self):
        """Load training samples."""
        train_dir = self.root / 'train'
        
        query_dir = train_dir / self.query_view
        gallery_dir = train_dir / self.gallery_view
        
        if not query_dir.exists():
            print(f"Warning: Query directory not found: {query_dir}")
            return
        
        if not gallery_dir.exists():
            print(f"Warning: Gallery directory not found: {gallery_dir}")
            return
        
        # Get all building IDs (folders)
        building_ids = sorted([d.name for d in query_dir.iterdir() if d.is_dir()])
        
        for building_id in building_ids:
            query_building_dir = query_dir / building_id
            gallery_building_dir = gallery_dir / building_id
            
            if not gallery_building_dir.exists():
                continue
            
            # Get query images
            query_images = self._get_images_in_folder(query_building_dir)
            
            if self.images_per_building > 0:
                query_images = query_images[:self.images_per_building]
            
            # Get gallery images
            # Satellite images are named as building_id.jpg (e.g., 0839.jpg)
            gallery_images = self._get_images_in_folder(gallery_building_dir)
            
            if not gallery_images:
                # Try finding image named after building ID
                for ext in ['.jpg', '.jpeg', '.png', '.JPG', '.JPEG']:
                    gallery_path = gallery_building_dir / f"{building_id}{ext}"
                    if gallery_path.exists():
                        gallery_images = [gallery_path]
                        break
            
            if not gallery_images:
                continue
            
            # Use first gallery image as reference
            gallery_image = gallery_images[0]
            
            # Create samples. ``class_idx`` is the contiguous 0..N-1 label used
            # by the Sub-center ArcFace head; ``label`` keeps its historical
            # meaning (int(folder_name)) so existing in-batch label-aware InfoNCE,
            # PKSampler, and gallery eval are unchanged.
            class_idx = self.class_map.get(building_id, -1)
            for query_image in query_images:
                self.samples.append({
                    'query_path': str(query_image),
                    'reference_path': str(gallery_image),
                    'domain': self.DOMAIN_ID,
                    'building_id': building_id,
                    'class_idx': class_idx,
                    'label': int(building_id) if building_id.isdigit() else hash(building_id) % 10000
                })
    
    def _load_test_samples(self):
        """Load test samples."""
        test_dir = self.root / 'test'
        
        if not test_dir.exists():
            print(f"Warning: Test directory not found: {test_dir}")
            return
        
        # Determine query and gallery directories
        # Test folder structure: query_drone, gallery_satellite, etc.
        query_dir = test_dir / f'query_{self.query_view}'
        gallery_dir = test_dir / f'gallery_{self.gallery_view}'
        
        # Fallback to direct view names if query_/gallery_ prefix not found
        if not query_dir.exists():
            query_dir = test_dir / self.query_view
        if not gallery_dir.exists():
            gallery_dir = test_dir / self.gallery_view
        
        if not query_dir.exists():
            print(f"Warning: Query directory not found: {query_dir}")
            print(f"Available directories: {[d.name for d in test_dir.iterdir() if d.is_dir()]}")
            return
        
        if not gallery_dir.exists():
            print(f"Warning: Gallery directory not found: {gallery_dir}")
            return
        
        # Check if organized by building or flat
        first_item = next(query_dir.iterdir(), None)
        
        if first_item and first_item.is_dir():
            # Organized by building
            self._load_test_by_building(query_dir, gallery_dir)
        else:
            # Flat structure
            self._load_test_flat(query_dir, gallery_dir)
    
    def _load_test_by_building(self, query_dir: Path, gallery_dir: Path):
        """Load test samples organized by building."""
        building_ids = sorted([d.name for d in query_dir.iterdir() if d.is_dir()])
        
        for building_id in building_ids:
            query_building_dir = query_dir / building_id
            gallery_building_dir = gallery_dir / building_id
            
            if not gallery_building_dir.exists():
                continue
            
            query_images = self._get_images_in_folder(query_building_dir)
            gallery_images = self._get_images_in_folder(gallery_building_dir)
            
            if not gallery_images:
                # Try finding image named after building ID
                for ext in ['.jpg', '.jpeg', '.png', '.JPG', '.JPEG']:
                    gallery_path = gallery_building_dir / f"{building_id}{ext}"
                    if gallery_path.exists():
                        gallery_images = [gallery_path]
                        break
            
            if not gallery_images:
                continue
            
            gallery_image = gallery_images[0]
            
            for query_image in query_images:
                self.samples.append({
                    'query_path': str(query_image),
                    'reference_path': str(gallery_image),
                    'domain': self.DOMAIN_ID,
                    'building_id': building_id,
                    'label': int(building_id) if building_id.isdigit() else hash(building_id) % 10000
                })
    
    def _load_test_flat(self, query_dir: Path, gallery_dir: Path):
        """Load test samples from flat directory structure."""
        query_images = self._get_images_in_folder(query_dir)
        
        for query_image in query_images:
            # Try to find matching gallery image by name
            gallery_image = None
            
            # Try same name
            for ext in ['.jpg', '.jpeg', '.png']:
                candidate = gallery_dir / f"{query_image.stem}{ext}"
                if candidate.exists():
                    gallery_image = candidate
                    break
            
            # Try building ID from filename
            if gallery_image is None:
                building_id = query_image.stem.split('-')[0].split('_')[0]
                for ext in ['.jpg', '.jpeg', '.png']:
                    candidate = gallery_dir / f"{building_id}{ext}"
                    if candidate.exists():
                        gallery_image = candidate
                        break
            
            if gallery_image is None:
                continue
            
            self.samples.append({
            'query_path': str(query_image),
            'reference_path': str(gallery_image),
            'domain': self.DOMAIN_ID,
            'building_id': building_id,  # ADDED: Store building ID for test samples
            'label': int(building_id) if building_id.isdigit() else hash(building_id) % 10000  # FIXED THIS
        })