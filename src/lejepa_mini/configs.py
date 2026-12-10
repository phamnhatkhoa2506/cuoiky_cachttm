"""Run registry. Every experiment in the plan (notes/02_ke_hoach_nghien_cuu.md) is a named config.

``get(name)`` returns the full config dict; ``list_runs(prefix)`` lists registered names.
Values decided after the pilot / lambda sweep live in ``DECISIONS`` so that one edit
propagates to every downstream run.
"""
from __future__ import annotations

import copy

BASE = dict(
    dataset="cifar10",
    backbone="resnet18",
    proj_dim=64,
    proj_hidden=2048,
    V=4,                 # views (all "global" for ResNet, as in the paper)
    batch=256,
    epochs=100,
    lr=1e-3,
    wd=5e-2,
    warmup_epochs=5,
    min_lr_frac=0.01,
    lamb=0.05,
    test="ep",           # ep | 2m | ejb
    estimator="V",       # V (paper) | U (unbiased)
    chunk=None,          # SIGReg sub-sample size (None = whole batch)
    num_slices=512,
    t_max=3.0,
    n_points=17,
    crop_scale=(0.2, 1.0),
    seed=0,
    amp=True,
    eval_every=10,       # online-probe / diagnostics cadence (epochs) -- also feeds H4
    final_eval=True,
    save_features=False,
    keep_ckpt=False,
)

# Filled in after pilot (day 2) and lambda sweep (days 3-4).
# Pilot (20 ep, CIFAR-10, T4, ~52 s/epoch): backbone linear 72.3 / 75.0 / 77.6 % for lr 5e-4 / 1e-3 / 2e-3
# -> lr = 2e-3 (also the official MINIMAL recipe). lambda=0 collapses (z_std 1e-3, backbone eff. rank 1.1).
# Lambda sweep (50 ep, val linear acc): EP 0.01/0.02/0.05/0.1/0.2 -> 84.7/85.1/83.3/80.2/75.8;
# 2M -> 83.06/83.06/81.9/78.4/73.2 (tie at 0.01/0.02) -> 0.02 for both (same lambda = cleanest H2 comparison).
DECISIONS = dict(
    lr=2e-3,
    lamb_ep=0.02,
    lamb_2m=0.02,
    lamb_ejb=0.02,  # not swept; follows EP/2M
)

_REGISTRY: dict[str, dict] = {}


def _reg(name: str, **over):
    cfg = copy.deepcopy(BASE)
    cfg.update(lr=DECISIONS["lr"])
    cfg.update(over)
    cfg["name"] = name
    _REGISTRY[name] = cfg


def _build():
    _REGISTRY.clear()
    # ---- Smoke test (CPU, fake data) -----------------------------------------------------
    _reg("smoke", dataset="fake", batch=32, epochs=2, V=2, proj_hidden=128, num_slices=64,
         eval_every=1, amp=False, warmup_epochs=1)
    # ---- Pilot: timing, lr, collapse check -------------------------------------------------
    for lr in (5e-4, 1e-3, 2e-3):
        _reg(f"pilot_lr{lr:g}", epochs=20, lr=lr, eval_every=5)
    _reg("pilot_collapse_l0", epochs=10, lamb=0.0, eval_every=2)
    # ---- H2 lambda sweep (50 ep, seed 0) ---------------------------------------------------
    for test in ("ep", "2m"):
        for lamb in (0.01, 0.02, 0.05, 0.1, 0.2):  # 0.01 added after 0.02 won at the grid edge (day 4)
            _reg(f"h2s_{test}_l{lamb:g}", test=test, lamb=lamb, epochs=50)
    # ---- H2 main (100 ep, 3 seeds) + CIFAR-100 replication + EJB option ------------------
    for test in ("ep", "2m"):
        lamb = DECISIONS[f"lamb_{test}"]
        for seed in range(3):
            _reg(f"h2m_{test}_s{seed}", test=test, lamb=lamb, seed=seed, save_features=True)
        _reg(f"h2r_c100_{test}", dataset="cifar100", test=test, lamb=lamb, save_features=True)
    _reg("h2o_ejb", test="ejb", lamb=DECISIONS["lamb_ejb"], epochs=50)
    # ---- H3: SIGReg sample size n x estimator (optimizer batch fixed at 256) --------------
    # lambda fixed at the paper default 0.05 (independent of the H2 sweep, so H3 can run in parallel).
    # h3_V_n256 has the same config as h2s_ep_l0.05 -> doubles as a run-to-run noise estimate.
    for est in ("V", "U"):
        for n in (8, 16, 32, 64, 256):
            _reg(f"h3_{est}_n{n}", estimator=est, chunk=None if n == 256 else n, epochs=50, lamb=0.05)
        for seed in (1, 2):
            _reg(f"h3_{est}_n16_s{seed}", estimator=est, chunk=16, epochs=50, seed=seed, lamb=0.05)
    # ---- Optional ViT-Tiny extension of H2 -------------------------------------------------
    for test in ("ep", "2m"):
        _reg(f"vit_{test}", backbone="vit_tiny", test=test, lamb=DECISIONS[f"lamb_{test}"],
             lr=5e-4, save_features=True)


_build()


def get(name: str) -> dict:
    if name not in _REGISTRY:
        raise KeyError(f"unknown run {name!r}; known: {sorted(_REGISTRY)}")
    return copy.deepcopy(_REGISTRY[name])


def list_runs(prefix: str = "") -> list[str]:
    return sorted(k for k in _REGISTRY if k.startswith(prefix))
