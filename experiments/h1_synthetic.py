"""H1 (synthetic, CPU): for linear probes, isotropy only matters through regularization,
and ridge's implicit prior decides whether isotropy helps.

Setup. Latent "isotropic" features z ~ N(0, I_K). Anisotropic features are the same features
re-scaled, z_a = A z with A = diag(sqrt(l_k)), l_k ∝ k^{-gamma}, mean(l_k) = 1 (same trace, same
column span -> same set of linear tasks). Targets y = <beta*, z> + sigma * eps.

Task families (beta* in the isotropic coordinates, ||beta*|| = 1):
    iso   : beta* ~ uniform direction                (isotropic task prior)
    top   : beta* in span of the 8 largest-l_k axes   (label signal on high-variance directions)
    bottom: beta* in span of the 8 smallest-l_k axes  (label signal on low-variance directions)

Exact excess risk of ridge (no test sampling): with b_hat fitted on features F and true coefficient
b_F, risk = (b_hat - b_F)^T Cov(F) (b_hat - b_F).

Predictions (Prop. 1-2):
    * ridge -> 0: risk_aniso == risk_iso exactly (P1.1)
    * tuned ridge: iso-prior tasks -> isotropic features best; 'top' tasks -> anisotropy helps;
      'bottom' tasks -> anisotropy hurts (Lemma 1 of the paper is this worst case).

Output: results/synthetic/h1.json
"""
from __future__ import annotations

import json
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results", "synthetic")

K = 64
SIGMA = 0.5
GAMMAS = (0.0, 0.5, 1.0, 1.5, 2.0)
NS = (32, 64, 128, 512)
LAMBDAS = np.logspace(-6, 3, 37)
REPS = 300


def spectrum(gamma):
    l = np.arange(1, K + 1, dtype=float) ** (-gamma)
    return l / l.mean()


def task_beta(kind, rng):
    b = np.zeros(K)
    if kind == "iso":
        b = rng.standard_normal(K)
    elif kind == "top":
        b[:8] = rng.standard_normal(8)
    elif kind == "bottom":
        b[-8:] = rng.standard_normal(8)
    return b / np.linalg.norm(b)


def ridge_path_risk(F, y, b_true, cov_diag):
    """Excess risk for every lambda in LAMBDAS (ridge on features F, n x K)."""
    U, s, Vt = np.linalg.svd(F, full_matrices=False)
    uty = U.T @ y
    risks = np.empty(len(LAMBDAS))
    for i, lam in enumerate(LAMBDAS):
        b = Vt.T @ (s / (s ** 2 + lam * F.shape[0]) * uty)  # lam scaled by n (sklearn-like)
        d = b - b_true
        risks[i] = np.sum(cov_diag * d * d)
    return risks


def main():
    os.makedirs(OUT, exist_ok=True)
    rng = np.random.default_rng(0)
    res = {"K": K, "sigma": SIGMA, "lambdas": LAMBDAS.tolist(), "results": []}
    for kind in ("iso", "top", "bottom"):
        for n in NS:
            acc = {g: np.zeros(len(LAMBDAS)) for g in GAMMAS}
            for _ in range(REPS):
                beta = task_beta(kind, rng)
                z = rng.standard_normal((n, K))
                y = z @ beta + SIGMA * rng.standard_normal(n)
                for g in GAMMAS:
                    l = spectrum(g)
                    F = z * np.sqrt(l)               # anisotropic features (same span)
                    b_true = beta / np.sqrt(l)       # same function in the new coordinates
                    acc[g] += ridge_path_risk(F, y, b_true, l)
            for g in GAMMAS:
                r = acc[g] / REPS
                res["results"].append(dict(task=kind, n=n, gamma=g, risk=r.tolist(),
                                           risk_min=float(r.min()), lam_best=float(LAMBDAS[r.argmin()]),
                                           risk_lam0=float(r[0])))
            line = "  ".join(f"g={g}: min={acc[g].min() / REPS:.4f} lam0={acc[g][0] / REPS:.4f}" for g in GAMMAS)
            print(f"{kind:6s} n={n:4d}  {line}", flush=True)
    with open(os.path.join(OUT, "h1.json"), "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
