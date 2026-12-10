"""H3 (synthetic, CPU): minibatch bias of SIGReg shrinks embeddings; the U-statistic removes it.

Part A  theory curve: argmin_s E[SIGReg_V] over N(0, s^2) for the official quadrature
        (t in [0,3], 17 knots) and the exact integral, vs. the prediction 1 - 1/n.
Part B  pure SIGReg (lamb = 1) on a linear encoder, SIGReg on sub-samples of size n
        -> final per-direction std, V vs U, as a function of n (isolates the estimator bias).
        (part_b, free per-point embeddings as in Fig. 6, is kept for reference but not used: with
        tiny minibatches each point is updated too rarely to converge in a fixed budget.)
Part C  linear encoder z = W x with augmentation noise + invariance term (a toy LeJEPA):
        total shrinkage = estimator bias (removed by U) + invariance pull (not removed).

Outputs: results/synthetic/h3_{A,B,C}.json
    python experiments/h3_synthetic.py [--quick]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch
from scipy.optimize import minimize_scalar

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from lejepa_mini.sigreg import EppsPulley, SIGReg  # noqa: E402

OUT = os.path.join(ROOT, "results", "synthetic")


def part_a(ns=(4, 8, 16, 32, 64, 128, 256, 1024)):
    res = {"n": list(ns), "official_quadrature": [], "exact_integral": [], "prediction": [1 - 1 / n for n in ns]}
    ep = EppsPulley()  # official [0,3], 17 knots
    t_fine = np.linspace(0, 12, 20001)
    w_fine = np.exp(-t_fine ** 2 / 2)

    def expected_v(s, n, t, w_eff):
        phi = np.exp(-(s * t) ** 2 / 2)
        psi = np.exp(-t ** 2 / 2)
        return np.sum(w_eff * ((phi - psi) ** 2 + (1 - phi ** 2) / n))

    t_q, w_q = ep.t.numpy().astype(float), ep.weights.numpy().astype(float)
    dt = t_fine[1] - t_fine[0]
    w_e = 2 * w_fine * dt
    w_e[0] /= 2
    for n in ns:
        for key, (t, w) in {"official_quadrature": (t_q, w_q), "exact_integral": (t_fine, w_e)}.items():
            r = minimize_scalar(lambda s: expected_v(s, n, t, w), bounds=(0.3, 1.5), method="bounded",
                                options={"xatol": 1e-7})
            res[key].append(r.x)
    return res


def part_b(ns, seeds, steps, P=4096, D=32, M=256, lr=0.01):
    rows = []
    for est in ("V", "U"):
        for n in ns:
            for seed in seeds:
                torch.manual_seed(seed)
                z = torch.nn.Parameter(torch.randn(P, D) * 1.5)  # start too wide
                reg = SIGReg("ep", M, est, seed_offset=seed * 7919)
                opt = torch.optim.Adam([z], lr=lr)
                g = torch.Generator().manual_seed(seed)
                for it in range(steps):
                    idx = torch.randint(0, P, (n,), generator=g)
                    loss = reg(z[idx])
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                with torch.no_grad():
                    a = torch.randn(D, 2048, generator=g)
                    a /= a.norm(dim=0)
                    proj = z @ a
                    std = proj.std(0)
                    dist = EppsPulley(estimator="U").distance(proj)
                rows.append(dict(est=est, n=n, seed=seed, std_mean=std.mean().item(), std_sd=std.std().item(),
                                 ep_dist=dist.mean().item()))
                print(f"B {est} n={n:4d} seed={seed} std={rows[-1]['std_mean']:.4f} ep={rows[-1]['ep_dist']:.2e}",
                      flush=True)
    return rows


def part_c(ns, lambdas, seeds, steps, D=32, K=16, noise=0.5, M=256, lr=0.01, B=256):
    """x ~ N(0, I_D); 2 views x + noise*eps; z = W x; loss = (1-l) inv + l SIGReg (chunked to n)."""
    rows = []
    for est in ("V", "U"):
        for lamb in lambdas:
            for n in ns:
                for seed in seeds:
                    torch.manual_seed(seed)
                    W = torch.nn.Parameter(torch.randn(D, K) / D ** 0.5)
                    reg = SIGReg("ep", M, est, chunk=None if n >= B else n, seed_offset=seed * 7919)
                    opt = torch.optim.Adam([W], lr=lr)
                    for it in range(steps):
                        x = torch.randn(B, D)
                        v = torch.stack([x + noise * torch.randn(B, D) for _ in range(2)])  # (2,B,D)
                        zv = v @ W
                        inv = (zv.mean(0, keepdim=True) - zv).square().mean()
                        loss = (1 - lamb) * inv + lamb * reg(zv)
                        opt.zero_grad()
                        loss.backward()
                        opt.step()
                    with torch.no_grad():
                        x = torch.randn(20000, D)
                        z = (x + noise * torch.randn_like(x)) @ W
                        a = torch.randn(K, 1024)
                        a /= a.norm(dim=0)
                        std = (z @ a).std(0).mean().item()
                    rows.append(dict(est=est, lamb=lamb, n=n, seed=seed, std_mean=std))
                    print(f"C {est} lamb={lamb:<5} n={n:4d} seed={seed} std={std:.4f}", flush=True)
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--quick", action="store_true")
    p.add_argument("--parts", default="ABC")
    a = p.parse_args()
    os.makedirs(OUT, exist_ok=True)
    torch.set_num_threads(max(1, (os.cpu_count() or 2) - 1))
    t0 = time.time()
    if "A" in a.parts:
        ra = part_a()
        json.dump(ra, open(os.path.join(OUT, "h3_A.json"), "w"), indent=1)
        for n, q, e in zip(ra["n"], ra["official_quadrature"], ra["exact_integral"]):
            print(f"A n={n:5d}  s*_quad={q:.4f}  s*_exact={e:.4f}  1-1/n={1 - 1 / n:.4f}")
    if "B" in a.parts:
        # Pure SIGReg (lamb=1) on a linear encoder: every parameter is updated at every step, unlike
        # free per-point embeddings with tiny minibatches (which barely move in a fixed budget).
        ns = (8, 32, 128) if a.quick else (4, 8, 16, 32, 64, 128, 256)
        rb = part_c(ns, (1.0,), (0,) if a.quick else (0, 1), 300 if a.quick else 2000)
        json.dump(rb, open(os.path.join(OUT, "h3_B.json"), "w"), indent=1)
    if "C" in a.parts:
        ns = (8, 256) if a.quick else (8, 16, 32, 64, 256)
        lambdas = (0.05,) if a.quick else (0.02, 0.05, 0.2)
        rc = part_c(ns, lambdas, (0,) if a.quick else (0, 1), 300 if a.quick else 2000)
        json.dump(rc, open(os.path.join(OUT, "h3_C.json"), "w"), indent=1)
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
