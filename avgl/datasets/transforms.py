"""
Data Transforms for AVGL++
Augmentations for cross-view localization training.

Key insight: Heavy augmentation causes train/val gap in geo-localization.
Use 'light' augmentation to maintain feature consistency.
"""

import torch
import torch.nn.functional as F
import torchvision.transforms as T
import torchvision.transforms.functional as TF
from typing import Tuple, Optional, List, Dict, Any
import random
import numpy as np
from PIL import Image, ImageFilter, ImageEnhance


class CrossViewTransform:
    """
    Base transform for cross-view image pairs.
    Ensures consistent transformations where needed.
    """
    
    def __init__(
        self,
        query_size: Tuple[int, int] = (384, 384),
        reference_size: Tuple[int, int] = (512, 512),
        normalize: bool = True
    ):
        self.query_size = query_size
        self.reference_size = reference_size
        self.normalize = normalize
        
        # ImageNet normalization
        self.mean = [0.485, 0.456, 0.406]
        self.std = [0.229, 0.224, 0.225]
    
    def __call__(self, query: Image.Image, reference: Image.Image) -> Tuple[torch.Tensor, torch.Tensor]:
        """Apply transforms to query and reference images."""
        query = self._process_image(query, self.query_size)
        reference = self._process_image(reference, self.reference_size)
        return query, reference
    
    def _process_image(self, img: Image.Image, size: Tuple[int, int]) -> torch.Tensor:
        """Process single image."""
        img = TF.resize(img, size)
        img = TF.to_tensor(img)
        if self.normalize:
            img = TF.normalize(img, self.mean, self.std)
        return img


class TrainTransform(CrossViewTransform):
    """
    Training transforms with augmentation.
    """
    
    def __init__(
        self,
        query_size: Tuple[int, int] = (384, 384),
        reference_size: Tuple[int, int] = (512, 512),
        # Geometric
        random_rotation: bool = True,
        rotation_range: Tuple[float, float] = (0, 360),
        random_crop_scale: Tuple[float, float] = (0.8, 1.0),
        random_flip: bool = True,
        # Color
        color_jitter: bool = True,
        brightness: float = 0.2,
        contrast: float = 0.2,
        saturation: float = 0.2,
        hue: float = 0.1,
        # Domain augmentation
        seasonal_augment: bool = True,
        hue_shift_range: Tuple[float, float] = (-15, 15),
        weather_augment: bool = True,
        fog_probability: float = 0.1,
        rain_probability: float = 0.1,
        **kwargs
    ):
        super().__init__(query_size, reference_size, **kwargs)
        
        # Geometric augmentation settings
        self.random_rotation = random_rotation
        self.rotation_range = rotation_range
        self.random_crop_scale = random_crop_scale
        self.random_flip = random_flip
        
        # Color augmentation settings
        self.color_jitter = color_jitter
        if color_jitter:
            self.jitter = T.ColorJitter(
                brightness=brightness,
                contrast=contrast,
                saturation=saturation,
                hue=hue
            )
        
        # Domain augmentation settings
        self.seasonal_augment = seasonal_augment
        self.hue_shift_range = hue_shift_range
        self.weather_augment = weather_augment
        self.fog_probability = fog_probability
        self.rain_probability = rain_probability
    
    def __call__(self, query: Image.Image, reference: Image.Image) -> Tuple[torch.Tensor, torch.Tensor]:
        """Apply training transforms."""
        # Random rotation (applied consistently to both)
        rotation_angle = 0
        if self.random_rotation:
            rotation_angle = random.uniform(*self.rotation_range)
            reference = TF.rotate(reference, rotation_angle, expand=False, fill=0)
        
        # Random crop
        if self.random_crop_scale[0] < 1.0:
            query = self._random_resized_crop(query, self.query_size)
            reference = self._random_resized_crop(reference, self.reference_size)
        else:
            query = TF.resize(query, self.query_size)
            reference = TF.resize(reference, self.reference_size)
        
        # Random flip
        if self.random_flip and random.random() > 0.5:
            query = TF.hflip(query)
            reference = TF.hflip(reference)
        
        # Color jitter (applied independently)
        if self.color_jitter:
            query = self.jitter(query)
            reference = self.jitter(reference)
        
        # Seasonal augmentation
        if self.seasonal_augment and random.random() > 0.5:
            hue_shift = random.uniform(*self.hue_shift_range) / 360.0
            query = self._shift_hue(query, hue_shift)
        
        # Weather augmentation
        if self.weather_augment:
            if random.random() < self.fog_probability:
                query = self._add_fog(query)
            if random.random() < self.rain_probability:
                query = self._add_rain(query)
        
        # To tensor and normalize
        query = TF.to_tensor(query)
        reference = TF.to_tensor(reference)
        
        if self.normalize:
            query = TF.normalize(query, self.mean, self.std)
            reference = TF.normalize(reference, self.mean, self.std)
        
        return query, reference
    
    def _random_resized_crop(self, img: Image.Image, size: Tuple[int, int]) -> Image.Image:
        """Random resized crop."""
        scale = random.uniform(*self.random_crop_scale)
        w, h = img.size
        new_w, new_h = int(w * scale), int(h * scale)
        
        left = random.randint(0, w - new_w)
        top = random.randint(0, h - new_h)
        
        img = TF.crop(img, top, left, new_h, new_w)
        img = TF.resize(img, size)
        return img
    
    def _shift_hue(self, img: Image.Image, hue_shift: float) -> Image.Image:
        """Shift image hue for seasonal variation."""
        img_hsv = img.convert('HSV')
        h, s, v = img_hsv.split()
        
        h_np = np.array(h, dtype=np.float32)
        h_np = (h_np + hue_shift * 255) % 256
        h = Image.fromarray(h_np.astype(np.uint8), mode='L')
        
        img_hsv = Image.merge('HSV', (h, s, v))
        return img_hsv.convert('RGB')
    
    def _add_fog(self, img: Image.Image, intensity: float = None) -> Image.Image:
        """Add fog effect."""
        if intensity is None:
            intensity = random.uniform(0.1, 0.4)
        
        fog_color = Image.new('RGB', img.size, (200, 200, 200))
        return Image.blend(img, fog_color, intensity)
    
    def _add_rain(self, img: Image.Image, intensity: float = None) -> Image.Image:
        """Add rain effect (blur + darken)."""
        if intensity is None:
            intensity = random.uniform(0.1, 0.3)
        
        # Slight blur
        img = img.filter(ImageFilter.GaussianBlur(radius=1))
        
        # Darken
        enhancer = ImageEnhance.Brightness(img)
        img = enhancer.enhance(1.0 - intensity * 0.3)
        
        return img


class ValTransform(CrossViewTransform):
    """
    Validation/test transforms (no augmentation).
    """
    
    def __call__(self, query: Image.Image, reference: Image.Image) -> Tuple[torch.Tensor, torch.Tensor]:
        """Apply validation transforms."""
        query = TF.resize(query, self.query_size)
        query = TF.center_crop(query, self.query_size)
        
        reference = TF.resize(reference, self.reference_size)
        reference = TF.center_crop(reference, self.reference_size)
        
        query = TF.to_tensor(query)
        reference = TF.to_tensor(reference)
        
        if self.normalize:
            query = TF.normalize(query, self.mean, self.std)
            reference = TF.normalize(reference, self.mean, self.std)
        
        return query, reference


class SingleImageTransform:
    """
    Transform for single images (used in separate query/reference transforms).
    
    Augmentation levels:
    - 'none': No augmentation (same as validation)
    - 'light': Only horizontal flip (RECOMMENDED for geo-localization)
    - 'medium': Flip + mild color jitter
    - 'heavy': Crop + flip + color jitter (causes train/val gap!)
    """
    
    def __init__(
        self,
        size: Tuple[int, int] = (384, 384),
        augment: bool = False,
        normalize: bool = True,
        augment_level: str = 'light'  # 'none', 'light', 'medium', 'heavy'
    ):
        self.size = size
        self.augment = augment
        self.normalize = normalize
        
        self.mean = [0.485, 0.456, 0.406]
        self.std = [0.229, 0.224, 0.225]
        
        if augment:
            if augment_level == 'light':
                # Light augmentation - RECOMMENDED for geo-localization
                # Keeps features consistent between train/val
                self.transform = T.Compose([
                    T.Resize(size),
                    T.CenterCrop(size),  # Same as validation!
                    T.RandomHorizontalFlip(p=0.5),
                    T.ToTensor(),
                    T.Normalize(self.mean, self.std) if normalize else T.Lambda(lambda x: x)
                ])
            elif augment_level == 'medium':
                # Medium augmentation - rotation + scale + color for drone-satellite matching
                self.transform = T.Compose([
                    T.RandomResizedCrop(size, scale=(0.85, 1.0), ratio=(0.95, 1.05)),
                    T.RandomRotation(degrees=15),
                    T.RandomHorizontalFlip(p=0.5),
                    T.ColorJitter(0.15, 0.15, 0.1, 0.05),
                    T.ToTensor(),
                    T.Normalize(self.mean, self.std) if normalize else T.Lambda(lambda x: x)
                ])
            elif augment_level == 'heavy':
                # Heavy augmentation - original (NOT recommended - causes overfitting!)
                self.transform = T.Compose([
                    T.Resize(size),
                    T.RandomResizedCrop(size, scale=(0.8, 1.0)),
                    T.RandomHorizontalFlip(),
                    T.ColorJitter(0.2, 0.2, 0.2, 0.1),
                    T.ToTensor(),
                    T.Normalize(self.mean, self.std) if normalize else T.Lambda(lambda x: x)
                ])
            else:  # 'none'
                self.transform = T.Compose([
                    T.Resize(size),
                    T.CenterCrop(size),
                    T.ToTensor(),
                    T.Normalize(self.mean, self.std) if normalize else T.Lambda(lambda x: x)
                ])
        else:
            # Validation transform
            self.transform = T.Compose([
                T.Resize(size),
                T.CenterCrop(size),
                T.ToTensor(),
                T.Normalize(self.mean, self.std) if normalize else T.Lambda(lambda x: x)
            ])
    
    def __call__(self, img: Image.Image) -> torch.Tensor:
        return self.transform(img)


_IMAGENET_MEAN = [0.485, 0.456, 0.406]
_IMAGENET_STD = [0.229, 0.224, 0.225]


class DroneAugTransform:
    """Heavy augmentation for drone (oblique aerial) imagery — Phase 1 §1.5.

    Drone images have wide lighting / seasonal / altitude variance, so we
    train with aggressive photometric + spatial perturbations. Compose
    matches the plan's exact recipe; ``__call__`` API mirrors
    ``SingleImageTransform`` so it slots into ``University1652Dataset``'s
    ``query_transform`` arg with no further wiring.
    """

    def __init__(self, size: Tuple[int, int] = (392, 392)):
        self.size = size
        self.transform = T.Compose([
            T.RandomResizedCrop(size, scale=(0.7, 1.0)),
            T.RandomHorizontalFlip(p=0.5),
            T.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.1),
            T.RandomGrayscale(p=0.1),
            T.RandomApply([T.GaussianBlur(kernel_size=5, sigma=(0.1, 2.0))], p=0.3),
            T.ToTensor(),
            T.Normalize(_IMAGENET_MEAN, _IMAGENET_STD),
            T.RandomErasing(p=0.5, scale=(0.02, 0.2)),
        ])

    def __call__(self, img: Image.Image) -> torch.Tensor:
        return self.transform(img)


class SatelliteAugTransform:
    """Light augmentation for satellite imagery — Phase 1 §1.5.

    Satellites don't have the same variance; aggressive photometric aug
    would regularize the wrong branch. Just crop / flip / small rotation.
    """

    def __init__(self, size: Tuple[int, int] = (392, 392)):
        self.size = size
        self.transform = T.Compose([
            T.RandomResizedCrop(size, scale=(0.9, 1.0)),
            T.RandomHorizontalFlip(p=0.5),
            T.RandomRotation(degrees=15),
            T.ToTensor(),
            T.Normalize(_IMAGENET_MEAN, _IMAGENET_STD),
        ])

    def __call__(self, img: Image.Image) -> torch.Tensor:
        return self.transform(img)


def build_transforms(cfg: Dict[str, Any], split: str = 'train') -> Tuple:
    """Build (query_transform, reference_transform) from config.

    Backward-compatible: when ``datasets.view_specific_aug`` is unset or False
    both transforms are ``SingleImageTransform`` with the same ``augment_level``
    (existing behavior). When True at train split, returns
    ``(DroneAugTransform, SatelliteAugTransform)`` per plan §1.5.
    """
    query_size = tuple(cfg['datasets']['input_size']['query'])
    ref_size = tuple(cfg['datasets']['input_size']['reference'])

    augment = split == 'train'
    augment_level = cfg.get('datasets', {}).get('augment_level', 'light')
    view_specific = bool(cfg.get('datasets', {}).get('view_specific_aug', False))

    if augment and view_specific:
        return DroneAugTransform(size=query_size), SatelliteAugTransform(size=ref_size)

    query_transform = SingleImageTransform(
        size=query_size, augment=augment, normalize=True, augment_level=augment_level,
    )
    reference_transform = SingleImageTransform(
        size=ref_size, augment=augment, normalize=True, augment_level=augment_level,
    )
    return query_transform, reference_transform