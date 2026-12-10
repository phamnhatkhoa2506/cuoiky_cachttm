"""CIFAR-10/100 as uint8 tensors (N, 3, 32, 32) + int64 labels, plus a fixed train/val split."""
from __future__ import annotations

import os

import numpy as np
import torch

N_CLASSES = {"cifar10": 10, "cifar100": 100, "fake": 10}


def load(name: str, root: str) -> dict[str, torch.Tensor]:
    """Returns dict with x_train, y_train, x_test, y_test (CPU tensors)."""
    if name == "fake":  # tiny random dataset for smoke tests
        g = torch.Generator().manual_seed(0)
        return {
            "x_train": torch.randint(0, 256, (256, 3, 32, 32), dtype=torch.uint8, generator=g),
            "y_train": torch.randint(0, 10, (256,), generator=g),
            "x_test": torch.randint(0, 256, (128, 3, 32, 32), dtype=torch.uint8, generator=g),
            "y_test": torch.randint(0, 10, (128,), generator=g),
        }
    from torchvision import datasets

    cls = {"cifar10": datasets.CIFAR10, "cifar100": datasets.CIFAR100}[name]
    os.makedirs(root, exist_ok=True)
    out = {}
    for split, train in (("train", True), ("test", False)):
        ds = cls(root=root, train=train, download=True)
        x = torch.from_numpy(np.asarray(ds.data)).permute(0, 3, 1, 2).contiguous()  # uint8 NCHW
        out[f"x_{split}"] = x
        out[f"y_{split}"] = torch.as_tensor(ds.targets, dtype=torch.long)
    return out


def train_val_indices(n: int, n_val: int = 5000, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """Fixed split used only to select probe / lambda hyper-parameters (never the test set)."""
    n_val = min(n_val, n // 5)
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(seed))
    return perm[n_val:], perm[:n_val]
