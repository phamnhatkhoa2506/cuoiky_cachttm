"""Sliced univariate goodness-of-fit tests towards N(0, 1) (SIGReg and variants).

The Epps-Pulley (EP) statistic follows the official LeJEPA implementation
(galilai-group/lejepa, ``univariate/epps_pulley.py``): integration on t in [0, t_max]
with doubled trapezoid weights (symmetry of the integrand) and the Gaussian window
w(t) = exp(-t^2 / 2); the statistic is multiplied by the sample size.

Two estimators of |phi_P(t)|^2 are available:

* ``"V"`` (paper / official): plug-in |phi_hat|^2, biased by (1 - |phi_P|^2) / n
  (Thm. 6 of the paper), which rewards concentration.
* ``"U"`` (ours): (n |phi_hat|^2 - 1) / (n - 1), the U-statistic, unbiased and still O(n).

``chunk`` computes the statistic on disjoint sub-samples of size ``chunk`` and averages
them. The multiplier stays the *full* sample size, so that changing ``chunk`` changes only
the estimator's finite-sample bias/variance and not the weight of the population term.

The 2-moment ("VCReg") and Extended Jarque-Bera tests reproduce the official
``univariate/jarque_bera.py`` formulas.
"""
from __future__ import annotations

import torch
from torch import nn


def make_directions(dim: int, num_slices: int, seed: int, device=None) -> torch.Tensor:
    """Unit-norm random directions, shape (dim, num_slices), reproducible from ``seed``."""
    g = torch.Generator(device="cpu")
    g.manual_seed(int(seed))
    a = torch.randn(dim, num_slices, generator=g)
    a = a / a.norm(p=2, dim=0, keepdim=True)
    return a.to(device) if device is not None else a


class EppsPulley(nn.Module):
    """Univariate EP statistic on the second-to-last axis: input (..., n, M) -> (..., M)."""

    def __init__(self, t_max: float = 3.0, n_points: int = 17, estimator: str = "V"):
        super().__init__()
        assert n_points % 2 == 1
        assert estimator in ("V", "U")
        self.estimator = estimator
        t = torch.linspace(0, t_max, n_points, dtype=torch.float32)
        dt = t_max / (n_points - 1)
        weights = torch.full((n_points,), 2 * dt, dtype=torch.float32)
        weights[[0, -1]] = dt
        phi = torch.exp(-0.5 * t.square())
        self.register_buffer("t", t)
        self.register_buffer("phi", phi)
        self.register_buffer("weights", weights * phi)

    def distance(self, x: torch.Tensor) -> torch.Tensor:
        """Estimate of the population distance  int w(t) |phi_P(t) - phi_N(t)|^2 dt  (no n factor)."""
        n = x.size(-2)
        x_t = x.unsqueeze(-1) * self.t  # (..., n, M, T)
        c = torch.cos(x_t).mean(-3)  # (..., M, T)
        s = torch.sin(x_t).mean(-3)
        if self.estimator == "V":
            err = (c - self.phi).square() + s.square()
        else:
            mod2 = (n * (c.square() + s.square()) - 1.0) / (n - 1.0)
            err = mod2 - 2.0 * self.phi * c + self.phi.square()
        return err @ self.weights

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.distance(x) * x.size(-2)


class VCReg(nn.Module):
    """2-moment test (official ``VCReg``): n*mean^2/var + (var-1)^2 / (2/(n-1))."""

    def distance(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward(x) / x.size(-2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n = x.size(-2)
        mean = x.mean(dim=-2)
        var = x.var(dim=-2, unbiased=True)
        return mean.square() / (var / n) + (var - 1.0).square() / (2.0 / (n - 1))


class ExtendedJarqueBera(nn.Module):
    """4-moment test (official ``ExtendedJarqueBera``)."""

    def distance(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward(x) / x.size(-2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n = x.size(-2)
        mean = x.mean(dim=-2, keepdim=True)
        var = x.var(dim=-2, unbiased=True, keepdim=True)
        std = var.sqrt().clamp(min=1e-8)
        zs = (x - mean) / std
        skew = zs.pow(3).mean(dim=-2)
        kurt = zs.pow(4).mean(dim=-2)
        mean, var = mean.squeeze(-2), var.squeeze(-2)
        stat = mean.square() / (var / n) + (var - 1.0).square() / (2.0 / (n - 1))
        return stat + n / 6.0 * (skew.square() + 0.25 * (kurt - 3.0).square())


def build_univariate(test: str, estimator: str = "V", t_max: float = 3.0, n_points: int = 17) -> nn.Module:
    test = test.lower()
    if test in ("ep", "epps_pulley"):
        return EppsPulley(t_max=t_max, n_points=n_points, estimator=estimator)
    if test in ("2m", "vcreg"):
        return VCReg()
    if test in ("ejb", "jarque_bera"):
        return ExtendedJarqueBera()
    raise ValueError(f"unknown test {test!r}")


class SIGReg(nn.Module):
    """Sliced test averaged over random directions, resampled at every call.

    Input ``z`` has shape (..., N, D) (e.g. (V, B, K): SIGReg is applied per view as in
    Alg. 2 of the paper). Returns a scalar (mean over leading dims and slices).
    """

    def __init__(self, test: str = "ep", num_slices: int = 512, estimator: str = "V",
                 chunk: int | None = None, t_max: float = 3.0, n_points: int = 17,
                 seed_offset: int = 0):
        super().__init__()
        self.univariate = build_univariate(test, estimator, t_max, n_points)
        self.num_slices = num_slices
        self.chunk = chunk
        self.seed_offset = seed_offset
        self.register_buffer("step", torch.zeros((), dtype=torch.long))

    def directions(self, dim: int, device) -> torch.Tensor:
        return make_directions(dim, self.num_slices, int(self.step) + self.seed_offset, device)

    def forward(self, z: torch.Tensor, directions: torch.Tensor | None = None) -> torch.Tensor:
        z = z.float()
        if directions is None:
            directions = self.directions(z.size(-1), z.device)
            self.step += 1
        proj = z @ directions  # (..., N, M)
        n_full = proj.size(-2)
        if self.chunk is not None and self.chunk < n_full:
            c = self.chunk
            n_chunks = n_full // c
            proj = proj[..., : n_chunks * c, :]
            proj = proj.reshape(*proj.shape[:-2], n_chunks, c, proj.size(-1))
        stat = self.univariate.distance(proj) * n_full
        return stat.mean()
