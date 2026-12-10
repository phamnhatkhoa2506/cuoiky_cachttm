"""Correctness tests for SIGReg variants (CPU)."""
import math

import numpy as np
import pytest
import torch

from lejepa_mini.sigreg import SIGReg, EppsPulley, VCReg, ExtendedJarqueBera, make_directions


def official_ep(x, t_max=3.0, n_points=17):
    """Verbatim re-statement of galilai-group/lejepa univariate/epps_pulley.py::EppsPulley.forward."""
    t = torch.linspace(0, t_max, n_points, dtype=torch.float32)
    dt = t_max / (n_points - 1)
    weights = torch.full((n_points,), 2 * dt, dtype=torch.float32)
    weights[[0, -1]] = dt
    phi = t.square().mul(0.5).neg().exp()
    weights = weights * phi
    N = x.size(-2)
    x_t = x.unsqueeze(-1) * t
    err = (torch.cos(x_t).mean(-3) - phi).square() + torch.sin(x_t).mean(-3).square()
    return (err @ weights) * N


def official_vcreg(x):
    n = x.shape[0]
    mean, var = x.mean(0), x.var(0, unbiased=True)
    return mean ** 2 / (var / n) + (var - 1) ** 2 / (2 / (n - 1))


def official_ejb(x):
    n = x.shape[0]
    mean, var = x.mean(0), x.var(0, unbiased=True)
    std = var.sqrt().clamp(min=1e-8)
    skew = ((x - mean) / std).pow(3).mean(0)
    kurt = ((x - mean) / std).pow(4).mean(0)
    return mean ** 2 / (var / n) + (var - 1) ** 2 / (2 / (n - 1)) + n / 6 * (skew ** 2 + 0.25 * (kurt - 3) ** 2)


def paper_alg1(x, A, t_lo=-5.0, t_hi=5.0, n_points=17):
    """Algorithm 1 of the paper (complex ECF on a symmetric grid)."""
    t = torch.linspace(t_lo, t_hi, n_points, dtype=torch.float64)
    exp_f = torch.exp(-0.5 * t ** 2)
    x_t = (x.double() @ A.double()).unsqueeze(2) * t
    ecf = (1j * x_t).exp().mean(0)
    err = (ecf - exp_f).abs().square().mul(exp_f)
    return torch.trapz(err, t, dim=1) * x.size(0)


def test_directions_unit_norm_and_reproducible():
    a1, a2 = make_directions(32, 100, 7), make_directions(32, 100, 7)
    assert torch.allclose(a1, a2)
    assert torch.allclose(a1.norm(dim=0), torch.ones(100), atol=1e-6)
    assert not torch.allclose(a1, make_directions(32, 100, 8))


def test_ep_matches_official():
    torch.manual_seed(0)
    z = torch.randn(3, 200, 16) * 1.3 + 0.2  # (V, N, D)
    A = make_directions(16, 64, 0)
    ours = SIGReg("ep", 64, "V")(z, directions=A)
    ref = official_ep(z @ A).mean()
    assert torch.allclose(ours, ref, rtol=1e-5)


def test_symmetric_quadrature_matches_paper_alg1_when_fine():
    """[0, T] with doubled weights == Alg. 1's [-T, T] grid, in the fine-quadrature limit."""
    torch.manual_seed(1)
    x = torch.randn(300, 8) * 0.8
    A = make_directions(8, 10, 3)
    ours = EppsPulley(t_max=6.0, n_points=601)(x @ A).double()
    ref = paper_alg1(x, A, -6.0, 6.0, 1201)
    assert torch.allclose(ours, ref, rtol=1e-3)


def _population_distance(s, t_max=3.0, n_points=17):
    ep = EppsPulley(t_max, n_points)
    phi_p = torch.exp(-0.5 * (s * ep.t) ** 2)
    return ((phi_p - ep.phi).square() @ ep.weights).item(), ((1 - phi_p.square()) @ ep.weights).item()


@pytest.mark.parametrize("n", [8, 32])
def test_u_statistic_unbiased_v_biased(n):
    torch.manual_seed(2)
    s = 0.9
    reps = 40000
    x = torch.randn(reps, n, 1) * s
    pop, bias_int = _population_distance(s)
    du = EppsPulley(estimator="U").distance(x).squeeze(-1)
    dv = EppsPulley(estimator="V").distance(x).squeeze(-1)
    se_u = du.std().item() / math.sqrt(reps)
    se_v = dv.std().item() / math.sqrt(reps)
    assert abs(du.mean().item() - pop) < 4 * se_u
    assert abs(dv.mean().item() - (pop + bias_int / n)) < 4 * se_v  # Thm. 6 of the paper
    assert dv.mean().item() - pop > 10 * se_v                       # the bias is real


def test_chunk_equal_full_batch_is_noop():
    torch.manual_seed(3)
    z = torch.randn(2, 64, 8)
    A = make_directions(8, 16, 0)
    full = SIGReg("ep", 16, "V", chunk=None)(z, directions=A)
    same = SIGReg("ep", 16, "V", chunk=64)(z, directions=A)
    assert torch.allclose(full, same)


def test_chunk_keeps_population_weight():
    """Chunked statistic = mean of per-chunk distances times the FULL sample size."""
    torch.manual_seed(4)
    z = torch.randn(64, 8)
    A = make_directions(8, 16, 0)
    ep = EppsPulley()
    p = z @ A
    manual = torch.stack([ep.distance(p[i:i + 16]) for i in range(0, 64, 16)]).mean() * 64
    assert torch.allclose(SIGReg("ep", 16, "V", chunk=16)(z, directions=A), manual, rtol=1e-5)


def test_vcreg_and_ejb_match_official():
    torch.manual_seed(5)
    x = torch.randn(128, 10) * 1.5 + 0.3
    assert torch.allclose(VCReg()(x), official_vcreg(x), rtol=1e-5)
    assert torch.allclose(ExtendedJarqueBera()(x), official_ejb(x), rtol=1e-4)


def test_vcreg_blind_to_non_gaussianity_ep_is_not():
    """Standardized Rademacher data: mean 0, var 1 -> VCReg ~ 0, while EP clearly rejects."""
    torch.manual_seed(6)
    n = 4000
    rad = (torch.randint(0, 2, (n, 1)) * 2 - 1).float()
    gauss = torch.randn(n, 1)
    assert VCReg()(rad).item() < 5.0
    assert EppsPulley()(rad).item() > 20 * EppsPulley()(gauss).item()


def test_sigreg_gradient_finite_and_step_advances():
    z = torch.randn(2, 32, 8, requires_grad=True)
    reg = SIGReg("ep", 16)
    loss = reg(z)
    loss.backward()
    assert torch.isfinite(z.grad).all()
    assert int(reg.step) == 1


def test_ols_invariance_prop1():
    """Prop. 1: same column span + no regularization => identical OLS predictions."""
    rng = np.random.default_rng(0)
    n, k = 200, 12
    z = rng.standard_normal((n, k))
    a = rng.standard_normal((k, k)) + 3 * np.eye(k)
    y = z @ rng.standard_normal(k) + 0.3 * rng.standard_normal(n)
    zt = rng.standard_normal((50, k))

    def fit(m, lam):
        return np.linalg.solve(m.T @ m + lam * np.eye(k), m.T @ y)

    p_iso = zt @ fit(z, 0.0)
    p_aniso = (zt @ a) @ fit(z @ a, 0.0)
    assert np.allclose(p_iso, p_aniso, atol=1e-8)
    assert not np.allclose(zt @ fit(z, 10.0), (zt @ a) @ fit(z @ a, 10.0), atol=1e-3)
