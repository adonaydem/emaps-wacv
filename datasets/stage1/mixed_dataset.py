import numpy as np
from torch.utils.data import Dataset
import random


class MixedDataset(Dataset):
    """
    Randomly sample from multiple datasets based on weights.
    """

    def __init__(self, datasets, weights):
        self.datasets = datasets
        w = np.array(weights, dtype=np.float64)
        self.weights = w / (w.sum() + 1e-12)
        self.length = sum(len(d) for d in self.datasets)

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        ds_idx = np.random.choice(len(self.datasets), p=self.weights)
        ds = self.datasets[ds_idx]
        inner_idx = random.randint(0, len(ds) - 1)
        return ds[inner_idx]
