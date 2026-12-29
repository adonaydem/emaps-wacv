from typing import Iterable, List, Optional

import torch


class MixedDataLoader:
    def __init__(
        self,
        dataloaders: List[Iterable],
        mixing_prob: Optional[torch.FloatTensor] = None,
        seed: int = 42,
    ) -> None:
        if not dataloaders:
            raise ValueError("dataloaders must be non-empty")
        self.dataloaders = dataloaders
        if mixing_prob is None:
            mixing_prob = torch.ones(len(dataloaders), dtype=torch.float32)
        mixing_prob = mixing_prob.to(dtype=torch.float32)
        mixing_prob = mixing_prob / mixing_prob.sum()
        self.mixing_prob = mixing_prob
        self._iter_dls = None
        self._iter_mixing_prob = None
        self.random_generator = torch.Generator()
        self.seed = int(seed)
        self.epoch = 0

    def __len__(self) -> int:
        return sum(len(d) for d in self.dataloaders)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)
        for loader in self.dataloaders:
            batch_sampler = getattr(loader, "batch_sampler", None)
            if hasattr(batch_sampler, "set_epoch"):
                batch_sampler.set_epoch(epoch)

    def __iter__(self):
        self.random_generator.manual_seed(self.seed + self.epoch)
        self._iter_dls = [iter(loader) for loader in self.dataloaders]
        self._iter_mixing_prob = self.mixing_prob.clone()
        return self

    def __next__(self):
        if self._iter_dls is None:
            raise TypeError(f"{type(self).__name__} object is not an iterator")

        while self._iter_mixing_prob.any():
            dataset_idx = self._iter_mixing_prob.multinomial(
                1, generator=self.random_generator
            ).item()
            try:
                return next(self._iter_dls[dataset_idx])
            except StopIteration:
                self._iter_mixing_prob[dataset_idx] = 0
            except Exception:
                raise
        raise StopIteration
