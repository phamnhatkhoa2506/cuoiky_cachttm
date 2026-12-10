"""Backbones + projector. ResNet-18 with the usual CIFAR stem (3x3 conv, no max-pool)."""
from __future__ import annotations

import torch
from torch import nn
from torchvision.models import resnet18, resnet34
from torchvision.ops import MLP


def cifar_resnet(name: str = "resnet18") -> tuple[nn.Module, int]:
    net = {"resnet18": resnet18, "resnet34": resnet34}[name](weights=None)
    net.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    net.maxpool = nn.Identity()
    feat_dim = net.fc.in_features
    net.fc = nn.Identity()
    return net, feat_dim


def vit_tiny(img_size: int = 32) -> tuple[nn.Module, int]:
    import timm  # optional dependency (only for the ViT extension)

    net = timm.create_model("vit_tiny_patch16_224", pretrained=False, num_classes=0,
                            img_size=img_size, patch_size=4, drop_path_rate=0.1)
    return net, net.num_features


class Encoder(nn.Module):
    """Backbone f and projector g. ``forward`` returns (backbone feats, projector embeddings)."""

    def __init__(self, backbone: str = "resnet18", proj_dim: int = 64, proj_hidden: int = 2048):
        super().__init__()
        if backbone.startswith("resnet"):
            self.backbone, self.feat_dim = cifar_resnet(backbone)
        elif backbone == "vit_tiny":
            self.backbone, self.feat_dim = vit_tiny()
        else:
            raise ValueError(backbone)
        self.proj = MLP(self.feat_dim, [proj_hidden, proj_hidden, proj_dim], norm_layer=nn.BatchNorm1d)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.backbone(x)
        return h, self.proj(h)
