"""Augmentation, model, probes and an end-to-end CPU smoke run on fake data."""
import json
import os

import torch

from lejepa_mini import augment, configs, diagnostics, evaluate
from lejepa_mini.model import Encoder
from lejepa_mini.train import train


def test_augment_shapes_and_values():
    x = torch.randint(0, 256, (16, 3, 32, 32), dtype=torch.uint8)
    v = augment.augment(x)
    assert v.shape == (16, 3, 32, 32) and v.dtype == torch.float32 and torch.isfinite(v).all()
    raw = augment.random_resized_crop_flip(augment.to_float(x))
    assert raw.min() >= -1e-5 and raw.max() <= 1 + 1e-5
    v2 = augment.augment(x)
    assert not torch.allclose(v, v2)  # stochastic


def test_identity_crop_is_identity():
    x = torch.rand(2, 3, 32, 32)
    theta = torch.tensor([[1.0, 0, 0], [0, 1.0, 0]]).expand(2, 2, 3)
    grid = torch.nn.functional.affine_grid(theta, [2, 3, 32, 32], align_corners=False)
    y = torch.nn.functional.grid_sample(x, grid, align_corners=False)
    assert torch.allclose(x, y, atol=1e-5)


def test_encoder_shapes():
    m = Encoder("resnet18", proj_dim=16, proj_hidden=64)
    h, z = m(torch.randn(4, 3, 32, 32))
    assert h.shape == (4, 512) and z.shape == (4, 16)


def test_probes_on_separable_data():
    torch.manual_seed(0)
    means = torch.randn(3, 8) * 4
    y = torch.randint(0, 3, (600,))
    x = means[y] + torch.randn(600, 8)
    xtr, ytr, xte, yte = x[:500], y[:500], x[500:], y[500:]
    val = torch.arange(400, 500)
    assert evaluate.linear_probe(xtr, ytr, xte, yte, 3, val, epochs=20)["test_acc"] > 0.9
    assert evaluate.knn_probe(xtr, ytr, xte, yte, 3, 10, "cosine")["test_acc"] > 0.8
    assert evaluate.knn_probe(xtr, ytr, xte, yte, 3, 10, "euclidean")["test_acc"] > 0.9
    assert evaluate.kernel_probe(xtr, ytr, xte, yte, 3, val, k_max=50)["test_acc"] > 0.9


def test_diagnostics_gaussian_vs_not():
    torch.manual_seed(0)
    g = torch.randn(5000, 16)
    aniso = g * torch.linspace(0.1, 3, 16)
    s_iso, s_an = diagnostics.spectrum(g), diagnostics.spectrum(aniso)
    assert s_iso["eff_rank"] > 15 and s_an["eff_rank"] < s_iso["eff_rank"]
    rad = (torch.randint(0, 2, (5000, 16)) * 2 - 1).float()
    dg = diagnostics.directional_gaussianity(g, 64)["ep_dist"]["mean"]
    dr = diagnostics.directional_gaussianity(diagnostics.whiten(rad), 64)["abs_excess_kurt"]["mean"]
    assert abs(dg) < 1e-3
    assert dr > 0.05  # projections of a hypercube are platykurtic


def test_smoke_train_end_to_end(tmp_path):
    cfg = configs.get("smoke")
    res = train(cfg, str(tmp_path), data_root=str(tmp_path / "data"))
    assert res["status"] == "done"
    run = tmp_path / "smoke"
    m = json.load(open(run / "metrics.json"))
    assert {"probes", "diag"} <= set(m)
    assert 0 <= m["probes"]["backbone"]["linear_std"]["test_acc"] <= 1
    lines = [json.loads(l) for l in open(run / "log.jsonl")]
    assert len(lines) == cfg["epochs"] and "online_acc" in lines[-1]
    assert not os.path.exists(run / "ckpt.pt")
    assert train(cfg, str(tmp_path))["status"] == "done"  # second call is skipped (idempotent)
