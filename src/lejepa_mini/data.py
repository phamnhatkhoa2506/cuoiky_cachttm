"""CIFAR-10/100 as uint8 tensors (N, 3, 32, 32) + int64 labels, plus a fixed train/val split."""
from __future__ import annotations

import os

import numpy as np
import torch

N_CLASSES = {"cifar10": 10, "cifar100": 100, "fake": 10}

# torchvision folder name -> files that must be present (python pickle format)
_FOLDERS = {"cifar10": ("cifar-10-batches-py", ("data_batch_1", "data_batch_5", "test_batch", "batches.meta")),
            "cifar100": ("cifar-100-python", ("train", "test", "meta"))}


def _stage_from_kaggle_input(name: str, root: str, search_root: str = "/kaggle/input") -> bool:
    """If an attached Kaggle dataset holds the pickled CIFAR files, copy them to root/<folder> (fast, no download).
    torchvision then verifies the md5 sums and skips the download."""
    import shutil

    folder, markers = _FOLDERS[name]
    dst = os.path.join(root, folder)
    if os.path.isdir(dst) or not os.path.isdir(search_root):
        return False
    for dirpath, _, files in os.walk(search_root):
        if all(m in files for m in markers):
            os.makedirs(dst, exist_ok=True)
            for f in files:
                shutil.copy(os.path.join(dirpath, f), os.path.join(dst, f))
            print(f"[data] staged {name} from {dirpath}")
            return True
    return False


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
    _stage_from_kaggle_input(name, root)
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
