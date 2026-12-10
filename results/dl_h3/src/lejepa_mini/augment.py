"""Batched, on-device SimCLR-style augmentations for 32x32 images.

All randomness is per-sample; everything runs on the tensor's device so that the GPU is
not starved by CPU data loading on Kaggle/Colab (2-4 CPU cores).

Pipeline (CIFAR SimCLR defaults): RandomResizedCrop(32, scale=(0.2, 1)) + horizontal flip,
ColorJitter(0.4, 0.4, 0.4, 0.1) with p=0.8, RandomGrayscale(p=0.2), Normalize.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR_STD = (0.2470, 0.2435, 0.2616)
_LUMA = (0.299, 0.587, 0.114)


def _u(n: int, lo: float, hi: float, device, g=None) -> torch.Tensor:
    return torch.rand(n, device=device, generator=g) * (hi - lo) + lo


def random_resized_crop_flip(x: torch.Tensor, scale=(0.2, 1.0), ratio=(3 / 4, 4 / 3), g=None) -> torch.Tensor:
    b, dev = x.size(0), x.device
    area = _u(b, *scale, dev, g)
    log_r = _u(b, math.log(ratio[0]), math.log(ratio[1]), dev, g)
    r = torch.exp(log_r)
    w = torch.sqrt(area * r).clamp(max=1.0)  # fraction of the width
    h = torch.sqrt(area / r).clamp(max=1.0)
    cx = (torch.rand(b, device=dev, generator=g) * 2 - 1) * (1 - w)
    cy = (torch.rand(b, device=dev, generator=g) * 2 - 1) * (1 - h)
    flip = torch.where(torch.rand(b, device=dev, generator=g) < 0.5, -1.0, 1.0)
    theta = torch.zeros(b, 2, 3, device=dev, dtype=x.dtype)
    theta[:, 0, 0] = w * flip
    theta[:, 0, 2] = cx
    theta[:, 1, 1] = h
    theta[:, 1, 2] = cy
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    return F.grid_sample(x, grid, mode="bilinear", padding_mode="reflection", align_corners=False)


def _gray(x: torch.Tensor) -> torch.Tensor:
    w = torch.tensor(_LUMA, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
    return (x * w).sum(1, keepdim=True)


def _hue_shift(x: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
    """Rotate chroma in YIQ space by angle 2*pi*h (per-sample)."""
    rgb2yiq = torch.tensor([[0.299, 0.587, 0.114], [0.596, -0.274, -0.322], [0.211, -0.523, 0.312]],
                           device=x.device, dtype=x.dtype)
    yiq2rgb = torch.linalg.inv(rgb2yiq)
    yiq = torch.einsum("ij,bjhw->bihw", rgb2yiq, x)
    ang = 2 * math.pi * h
    cos, sin = torch.cos(ang).view(-1, 1, 1), torch.sin(ang).view(-1, 1, 1)
    i, q = yiq[:, 1], yiq[:, 2]
    yiq = torch.stack([yiq[:, 0], cos * i - sin * q, sin * i + cos * q], dim=1)
    return torch.einsum("ij,bjhw->bihw", yiq2rgb, yiq)


def color_jitter(x: torch.Tensor, b=0.4, c=0.4, s=0.4, hue=0.1, p=0.8, g=None) -> torch.Tensor:
    n, dev = x.size(0), x.device
    apply = (torch.rand(n, device=dev, generator=g) < p).view(-1, 1, 1, 1)
    y = x * _u(n, 1 - b, 1 + b, dev, g).view(-1, 1, 1, 1)
    y = y.clamp(0, 1)
    m = _gray(y).mean(dim=(1, 2, 3), keepdim=True)
    y = ((y - m) * _u(n, 1 - c, 1 + c, dev, g).view(-1, 1, 1, 1) + m).clamp(0, 1)
    gr = _gray(y)
    y = ((y - gr) * _u(n, 1 - s, 1 + s, dev, g).view(-1, 1, 1, 1) + gr).clamp(0, 1)
    y = _hue_shift(y, _u(n, -hue, hue, dev, g)).clamp(0, 1)
    return torch.where(apply, y, x)


def random_grayscale(x: torch.Tensor, p=0.2, g=None) -> torch.Tensor:
    apply = (torch.rand(x.size(0), device=x.device, generator=g) < p).view(-1, 1, 1, 1)
    return torch.where(apply, _gray(x).expand_as(x), x)


def normalize(x: torch.Tensor) -> torch.Tensor:
    mean = torch.tensor(CIFAR_MEAN, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
    std = torch.tensor(CIFAR_STD, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
    return (x - mean) / std


def to_float(x_uint8: torch.Tensor) -> torch.Tensor:
    return x_uint8.float().div_(255.0)


def augment(x_uint8: torch.Tensor, crop_scale=(0.2, 1.0), g=None) -> torch.Tensor:
    """One random view per image. uint8 (B,3,H,W) -> normalized float (B,3,H,W)."""
    x = to_float(x_uint8)
    x = random_resized_crop_flip(x, scale=crop_scale, g=g)
    x = color_jitter(x, g=g)
    x = random_grayscale(x, g=g)
    return normalize(x)


def clean(x_uint8: torch.Tensor) -> torch.Tensor:
    """Evaluation transform: no augmentation, just normalization."""
    return normalize(to_float(x_uint8))
