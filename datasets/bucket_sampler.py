import math
import random
from typing import Dict, Iterable, List, Sequence

from torch.utils.data import Sampler


class BucketBatchSampler(Sampler[List[int]]):
    def __init__(
        self,
        obj_counts: Sequence[int],
        batch_size: int,
        buckets: Iterable[int],
        drop_last: bool = True,
        shuffle: bool = True,
        seed: int = 0,
    ) -> None:
        if batch_size <= 0:
            raise ValueError("batch_size must be > 0")
        self.obj_counts = list(obj_counts)
        self.batch_size = int(batch_size)
        self.drop_last = bool(drop_last)
        self.shuffle = bool(shuffle)
        self.seed = int(seed)
        self.epoch = 0

        self.buckets = sorted({int(b) for b in buckets})
        if not self.buckets:
            raise ValueError("buckets must be non-empty")
        self._bucketed_indices = self._build_buckets()

    def _build_buckets(self) -> Dict[int, List[int]]:
        bucketed = {b: [] for b in self.buckets}
        min_bucket = self.buckets[0]
        max_bucket = self.buckets[-1]
        for idx, n in enumerate(self.obj_counts):
            n = int(n)
            if n < min_bucket:
                key = min_bucket
            elif n > max_bucket:
                key = max_bucket
            else:
                key = n
                if key not in bucketed:
                    key = max_bucket
            bucketed[key].append(idx)
        return bucketed

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        all_batches: List[List[int]] = []
        for _, idxs in self._bucketed_indices.items():
            if not idxs:
                continue
            batch_idxs = list(idxs)
            if self.shuffle:
                rng.shuffle(batch_idxs)
            for start in range(0, len(batch_idxs), self.batch_size):
                batch = batch_idxs[start : start + self.batch_size]
                if len(batch) < self.batch_size and self.drop_last:
                    continue
                all_batches.append(batch)
        if self.shuffle:
            rng.shuffle(all_batches)
        return iter(all_batches)

    def __len__(self) -> int:
        total = 0
        for idxs in self._bucketed_indices.values():
            if not idxs:
                continue
            if self.drop_last:
                total += len(idxs) // self.batch_size
            else:
                total += int(math.ceil(len(idxs) / self.batch_size))
        return total
