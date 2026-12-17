"""
Samplers for AVGL++
Domain-balanced and hard negative mining samplers.
"""

import torch
from torch.utils.data import Sampler, Dataset
import numpy as np
from typing import Iterator, List, Optional, Dict, Tuple
from collections import defaultdict


class DomainBalancedSampler(Sampler):
    """
    Sampler that ensures balanced domain representation in each batch.
    
    Critical for domain adversarial training to work effectively.
    Each batch contains equal samples from each domain.
    """
    
    def __init__(
        self,
        dataset: Dataset,
        batch_size: int,
        num_domains: int = 4,
        drop_last: bool = True
    ):
        """
        Initialize domain-balanced sampler.
        
        Args:
            dataset: Dataset with domain labels
            batch_size: Batch size
            num_domains: Number of domains
            drop_last: Whether to drop incomplete batches
        """
        self.dataset = dataset
        self.batch_size = batch_size
        self.num_domains = num_domains
        self.drop_last = drop_last
        
        # Group samples by domain
        self.domain_indices = self._build_domain_index()
        
        # Samples per domain per batch
        self.samples_per_domain = batch_size // num_domains
        
        # Calculate length
        min_domain_size = min(len(indices) for indices in self.domain_indices.values()) if self.domain_indices else 0
        self.num_batches = min_domain_size // self.samples_per_domain if self.samples_per_domain > 0 else 0
    
    def _build_domain_index(self) -> Dict[int, List[int]]:
        """Build index of samples by domain."""
        domain_indices = defaultdict(list)
        
        for i in range(len(self.dataset)):
            sample = self.dataset.get_sample_info(i) if hasattr(self.dataset, 'get_sample_info') else self.dataset[i]
            
            if isinstance(sample, dict):
                domain = sample.get('domain', 0)
            else:
                domain = 0
            
            domain_indices[domain].append(i)
        
        return dict(domain_indices)
    
    def __iter__(self) -> Iterator[int]:
        """Iterate over balanced batches."""
        # Shuffle indices within each domain
        shuffled = {
            d: np.random.permutation(indices).tolist()
            for d, indices in self.domain_indices.items()
        }
        
        for batch_idx in range(self.num_batches):
            batch = []
            
            for domain in range(self.num_domains):
                if domain in shuffled:
                    start = batch_idx * self.samples_per_domain
                    end = start + self.samples_per_domain
                    batch.extend(shuffled[domain][start:end])
            
            # Shuffle batch
            np.random.shuffle(batch)
            
            yield from batch
    
    def __len__(self) -> int:
        """Return number of samples per epoch."""
        return self.num_batches * self.batch_size


class HardNegativeSampler(Sampler):
    """
    Sampler for hard negative mining.
    
    Maintains a cache of similarity scores and samples hard negatives
    (high similarity but different class).
    """
    
    def __init__(
        self,
        dataset: Dataset,
        batch_size: int,
        negatives_per_positive: int = 1,
        similarity_cache: Optional[torch.Tensor] = None,
        refresh_frequency: int = 5
    ):
        """
        Initialize hard negative sampler.
        
        Args:
            dataset: Dataset with class labels
            batch_size: Batch size
            negatives_per_positive: Number of negatives per positive sample
            similarity_cache: Cached similarity matrix
            refresh_frequency: How often to refresh the cache (epochs)
        """
        self.dataset = dataset
        self.batch_size = batch_size
        self.negatives_per_positive = negatives_per_positive
        self.similarity_cache = similarity_cache
        self.refresh_frequency = refresh_frequency
        
        # Build class index
        self.class_indices = self._build_class_index()
        self.all_indices = list(range(len(dataset)))
        
        self.epoch = 0
    
    def _build_class_index(self) -> Dict[int, List[int]]:
        """Build index of samples by class."""
        class_indices = defaultdict(list)
        
        for i in range(len(self.dataset)):
            sample = self.dataset.get_sample_info(i) if hasattr(self.dataset, 'get_sample_info') else {}
            label = sample.get('label', i)
            class_indices[label].append(i)
        
        return dict(class_indices)
    
    def __iter__(self) -> Iterator[int]:
        """Iterate over samples with hard negatives."""
        indices = np.random.permutation(self.all_indices).tolist()
        
        for i in range(0, len(indices) - self.batch_size + 1, self.batch_size):
            batch_indices = indices[i:i + self.batch_size // (1 + self.negatives_per_positive)]
            
            # Add hard negatives for each sample
            final_batch = []
            for idx in batch_indices:
                final_batch.append(idx)
                
                # Add negatives
                negatives = self._sample_negatives(idx)
                final_batch.extend(negatives)
            
            np.random.shuffle(final_batch)
            yield from final_batch
    
    def _sample_negatives(self, anchor_idx: int) -> List[int]:
        """Sample hard negatives for an anchor."""
        sample = self.dataset.get_sample_info(anchor_idx) if hasattr(self.dataset, 'get_sample_info') else {}
        anchor_label = sample.get('label', anchor_idx)
        
        # Get indices from different classes
        negative_pool = []
        for label, indices in self.class_indices.items():
            if label != anchor_label:
                negative_pool.extend(indices)
        
        if not negative_pool:
            negative_pool = self.all_indices
        
        # If we have similarity cache, sample hard negatives
        if self.similarity_cache is not None and anchor_idx < self.similarity_cache.shape[0]:
            similarities = self.similarity_cache[anchor_idx]
            
            # Get similarities for negative pool
            pool_sims = similarities[negative_pool]
            
            # Sample top-k hardest
            k = min(self.negatives_per_positive * 10, len(pool_sims))
            _, hard_indices = torch.topk(pool_sims, k)
            
            selected = np.random.choice(
                hard_indices.cpu().numpy(),
                size=min(self.negatives_per_positive, len(hard_indices)),
                replace=False
            )
            return [negative_pool[i] for i in selected]
        else:
            # Random sampling
            return list(np.random.choice(
                negative_pool,
                size=min(self.negatives_per_positive, len(negative_pool)),
                replace=False
            ))
    
    def update_similarity_cache(self, similarity_matrix: torch.Tensor):
        """Update the similarity cache."""
        self.similarity_cache = similarity_matrix
    
    def set_epoch(self, epoch: int):
        """Set current epoch (for cache refresh)."""
        self.epoch = epoch
    
    def __len__(self) -> int:
        """Return approximate number of samples per epoch."""
        return len(self.all_indices)


class PKSampler(Sampler):
    """
    PK Sampler for metric learning.

    Each batch contains exactly P randomly chosen classes with K randomly
    chosen images per class, yielding batches of size P*K.
    Guarantees diverse negatives in every batch.

    The optional ``view_ratio=(n_drone, n_sat)`` argument is the plan §1.6
    interface for asymmetric drone:satellite per-class sampling. The
    University-1652 dataset is currently structured as paired (drone, sat)
    samples with exactly one satellite reference per building, so a single
    paired sample carries 1 unique drone + 1 unique sat. The effective K is
    therefore ``n_drone`` (e.g. view_ratio=(3, 1) -> K=3 paired samples,
    giving 3 unique drones + 1 unique sat per class). ``n_sat != 1`` triggers
    a warning since the paired-sample structure cannot honor it.
    """

    def __init__(
        self,
        dataset: Dataset,
        P: int = 16,
        K: int = 4,
        seed: Optional[int] = None,
        view_ratio: Optional[Tuple[int, int]] = None,
    ):
        self.dataset = dataset
        self.P = P
        if view_ratio is not None:
            n_drone, n_sat = view_ratio
            if n_drone <= 0:
                raise ValueError(f"view_ratio drone count must be > 0, got {n_drone}")
            if n_sat != 1:
                import warnings
                warnings.warn(
                    f"PKSampler.view_ratio=({n_drone}, {n_sat}): University-1652 has "
                    f"a single satellite reference per building, so n_sat is ignored. "
                    f"Effective K = n_drone = {n_drone}.",
                    stacklevel=2,
                )
            K = n_drone
        self.K = K
        self.view_ratio = view_ratio
        self.epoch = 0
        self.seed = seed or 42

        # Build class index: label -> [dataset indices]
        self.class_indices = self._build_class_index()
        self.class_labels = list(self.class_indices.keys())

        if len(self.class_labels) < P:
            raise ValueError(
                f"PKSampler requires at least P={P} classes, "
                f"but dataset has {len(self.class_labels)}"
            )

        # Number of full batches per epoch
        self.num_batches = len(self.class_labels) // P

    def _build_class_index(self) -> Dict[int, List[int]]:
        """Build index mapping class labels to dataset indices."""
        class_indices = defaultdict(list)
        for i in range(len(self.dataset)):
            if hasattr(self.dataset, 'get_sample_info'):
                sample = self.dataset.get_sample_info(i)
            elif hasattr(self.dataset, 'samples'):
                sample = self.dataset.samples[i]
            else:
                sample = {}
            label = sample.get('label', i)
            class_indices[label].append(i)
        return dict(class_indices)

    def __iter__(self) -> Iterator[int]:
        g = torch.Generator()
        g.manual_seed(self.epoch + self.seed)

        # Shuffle class order each epoch
        class_perm = torch.randperm(len(self.class_labels), generator=g).tolist()

        for batch_idx in range(self.num_batches):
            batch = []
            start = batch_idx * self.P
            selected_classes = [self.class_labels[class_perm[start + j]] for j in range(self.P)]

            for cls in selected_classes:
                indices = self.class_indices[cls]
                if len(indices) >= self.K:
                    sel = torch.randperm(len(indices), generator=g)[:self.K].tolist()
                else:
                    sel = torch.randint(len(indices), (self.K,), generator=g).tolist()
                batch.extend(indices[s] for s in sel)

            # Shuffle within batch
            perm = torch.randperm(len(batch), generator=g).tolist()
            batch = [batch[i] for i in perm]
            yield from batch

    def __len__(self) -> int:
        return self.num_batches * self.P * self.K

    def set_epoch(self, epoch: int):
        self.epoch = epoch


class DistributedDomainBalancedSampler(Sampler):
    """
    Distributed version of DomainBalancedSampler for multi-GPU training.
    """
    
    def __init__(
        self,
        dataset: Dataset,
        batch_size: int,
        num_domains: int = 4,
        num_replicas: Optional[int] = None,
        rank: Optional[int] = None,
        shuffle: bool = True,
        drop_last: bool = True
    ):
        import torch.distributed as dist
        
        if num_replicas is None:
            if not dist.is_available():
                raise RuntimeError("Requires distributed package")
            num_replicas = dist.get_world_size()
        
        if rank is None:
            if not dist.is_available():
                raise RuntimeError("Requires distributed package")
            rank = dist.get_rank()
        
        self.dataset = dataset
        self.batch_size = batch_size
        self.num_domains = num_domains
        self.num_replicas = num_replicas
        self.rank = rank
        self.shuffle = shuffle
        self.drop_last = drop_last
        self.epoch = 0
        
        # Build domain index
        self.domain_indices = self._build_domain_index()
        
        # Calculate per-replica size
        self.samples_per_domain = batch_size // num_domains
        min_domain_size = min(len(indices) for indices in self.domain_indices.values()) if self.domain_indices else 0
        total_batches = min_domain_size // self.samples_per_domain
        
        self.num_batches = total_batches // num_replicas
        self.total_size = self.num_batches * batch_size
    
    def _build_domain_index(self) -> Dict[int, List[int]]:
        """Build index of samples by domain."""
        domain_indices = defaultdict(list)
        
        for i in range(len(self.dataset)):
            try:
                sample = self.dataset.get_sample_info(i)
                domain = sample.get('domain', 0)
            except:
                domain = 0
            domain_indices[domain].append(i)
        
        return dict(domain_indices)
    
    def __iter__(self) -> Iterator[int]:
        """Iterate over balanced batches for this replica."""
        g = torch.Generator()
        g.manual_seed(self.epoch)
        
        # Shuffle indices within each domain
        shuffled = {
            d: torch.randperm(len(indices), generator=g).tolist()
            for d, indices in self.domain_indices.items()
        }
        shuffled = {
            d: [self.domain_indices[d][i] for i in order]
            for d, order in shuffled.items()
        }
        
        # Generate batches for this replica
        for batch_idx in range(self.rank * self.num_batches, (self.rank + 1) * self.num_batches):
            batch = []
            
            for domain in range(self.num_domains):
                if domain in shuffled:
                    start = batch_idx * self.samples_per_domain
                    end = start + self.samples_per_domain
                    if end <= len(shuffled[domain]):
                        batch.extend(shuffled[domain][start:end])
            
            if batch:
                perm = torch.randperm(len(batch), generator=g).tolist()
                batch = [batch[i] for i in perm]
                yield from batch
    
    def __len__(self) -> int:
        return self.total_size
    
    def set_epoch(self, epoch: int):
        self.epoch = epoch
