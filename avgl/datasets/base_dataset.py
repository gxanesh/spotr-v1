"""
    Base Dataset Class for AVGL++
    Abstract base class for all cross-view localization datasets.
"""

import os
from pathlib import Path
from typing import Dict, Optional, Callable, List, Tuple, Any
from abc import ABC, abstractmethod

import torch
from torch.utils.data import Dataset
from PIL import Image
import numpy as np


class BaseCrossViewDataset(ABC, Dataset):
    """
    Abstract base class for cross-view localization datasets.
    
    All cross-view datasets should inherit from this class and implement
    the _load_samples method.
    
    Attributes:
        root: Path to dataset root directory
        split: Dataset split ('train', 'val', 'test')
        transform: Transform applied to both query and reference
        query_transform: Transform applied only to query images
        reference_transform: Transform applied only to reference images
    """
    
    # Domain ID for domain-balanced sampling
    DOMAIN_ID: int = 0
    
    def __init__(
        self,
        root: str,
        split: str = 'train',
        transform: Optional[Callable] = None,
        query_transform: Optional[Callable] = None,
        reference_transform: Optional[Callable] = None,
        return_paths: bool = False
    ):
        """
        Initialize dataset.
        
        Args:
            root: Path to dataset root directory
            split: Dataset split ('train', 'val', 'test')
            transform: Transform applied to both images
            query_transform: Transform applied only to query images
            reference_transform: Transform applied only to reference images
            return_paths: Whether to return file paths in output
        """
        self.root = Path(root)
        self.split = split
        self.transform = transform
        self.query_transform = query_transform or transform
        self.reference_transform = reference_transform or transform
        self.return_paths = return_paths
        
        # Sample list to be populated by _load_samples
        self.samples: List[Dict[str, Any]] = []
        
        # Load samples
        self._load_samples()
        
        if len(self.samples) == 0:
            raise RuntimeError(
                f"No samples found in {self.root} for split '{self.split}'. "
                f"Please check the dataset path and structure."
            )
    
    @abstractmethod
    def _load_samples(self) -> None:
        """
        Load dataset samples.
        
        Should populate self.samples with dictionaries containing at least:
        - 'query_path': Path to query image
        - 'reference_path': Path to reference image
        
        Optional keys:
        - 'domain': Domain ID for domain-balanced sampling
        - 'geo': Geographic information (lat, lon, etc.)
        - 'label': Class label for classification
        """
        pass
    
    def __len__(self) -> int:
        """Return number of samples."""
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        Get a sample.
        
        Args:
            idx: Sample index
            
        Returns:
            Dictionary containing:
            - 'query': Query image tensor
            - 'reference': Reference image tensor
            - 'idx': Sample index
            - 'domain': Domain ID (if available)
            - 'geo': Geographic info (if available)
        """
        sample = self.samples[idx]
        
        # Load images
        query_img = self._load_image(sample['query_path'])
        ref_img = self._load_image(sample['reference_path'])
        
        # Apply transforms
        if self.query_transform is not None:
            query_img = self.query_transform(query_img)
        if self.reference_transform is not None:
            ref_img = self.reference_transform(ref_img)
        
        output = {
            'query': query_img,
            'reference': ref_img,
            'idx': idx
        }
        
        # Add optional metadata
        if 'domain' in sample:
            output['domain'] = sample['domain']
        else:
            output['domain'] = self.DOMAIN_ID
        
        if 'geo' in sample:
            output['geo'] = sample['geo']
        
        if 'label' in sample:
            output['label'] = sample['label']

        # Propagate stable per-class index and raw building id when present.
        # ``class_idx`` (0..N-1) is consumed by the Sub-center ArcFace head;
        # ``building_id`` (string) is kept for debugging/logging.
        if 'class_idx' in sample:
            output['class_idx'] = sample['class_idx']
        if 'building_id' in sample:
            output['building_id'] = sample['building_id']

        if self.return_paths:
            output['query_path'] = sample['query_path']
            output['reference_path'] = sample['reference_path']
        
        return output
    
    def _load_image(self, path: str) -> Image.Image:
        """Load image from path."""
        try:
            img = Image.open(path).convert('RGB')
            return img
        except Exception as e:
            raise RuntimeError(f"Failed to load image {path}: {e}")
    
    def get_sample_info(self, idx: int) -> Dict[str, Any]:
        """Get metadata for a sample without loading images."""
        return self.samples[idx].copy()
    
    def get_all_query_paths(self) -> List[str]:
        """Get list of all query image paths."""
        return [s['query_path'] for s in self.samples]
    
    def get_all_reference_paths(self) -> List[str]:
        """Get list of all reference image paths."""
        return [s['reference_path'] for s in self.samples]
    
    @property
    def num_classes(self) -> int:
        """Number of unique classes/locations."""
        labels = set()
        for s in self.samples:
            if 'label' in s:
                labels.add(s['label'])
        return len(labels) if labels else len(self.samples)
    
    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}(\n"
            f"  root={self.root},\n"
            f"  split={self.split},\n"
            f"  samples={len(self.samples)}\n"
            f")"
        )


class CrossViewTripletDataset(BaseCrossViewDataset):
    """
    Dataset that returns triplets (query, positive, negative) for metric learning.
    """
    
    def __init__(self, *args, hard_negative_mining: bool = False, **kwargs):
        super().__init__(*args, **kwargs)
        self.hard_negative_mining = hard_negative_mining
        
        # Build index for negative sampling
        self._build_negative_index()
    
    def _build_negative_index(self):
        """Build index for efficient negative sampling."""
        # Group samples by location/class
        self.class_to_indices = {}
        
        for i, sample in enumerate(self.samples):
            label = sample.get('label', i)
            if label not in self.class_to_indices:
                self.class_to_indices[label] = []
            self.class_to_indices[label].append(i)
        
        self.all_indices = list(range(len(self.samples)))
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """Get triplet sample."""
        output = super().__getitem__(idx)
        
        # Sample negative
        sample = self.samples[idx]
        label = sample.get('label', idx)
        
        # Get negative from different class
        negative_idx = self._sample_negative(label)
        negative_sample = self.samples[negative_idx]
        
        negative_img = self._load_image(negative_sample['reference_path'])
        if self.reference_transform is not None:
            negative_img = self.reference_transform(negative_img)
        
        output['negative'] = negative_img
        output['negative_idx'] = negative_idx
        
        return output
    
    def _sample_negative(self, positive_label: int) -> int:
        """Sample a negative index from different class."""
        # Get indices not in positive class
        positive_indices = set(self.class_to_indices.get(positive_label, []))
        negative_pool = [i for i in self.all_indices if i not in positive_indices]
        
        if not negative_pool:
            # Fallback to random
            negative_pool = self.all_indices
        
        return np.random.choice(negative_pool)
