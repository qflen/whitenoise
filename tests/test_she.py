"""SHE solver tests: R4 exponential-Euler, R5 stationary variance.

All tests start from the stationary spectrum so burn-in is unnecessary.
"""

from __future__ import annotations

import numpy as np
import pytest

from white_noise_atlas._native_fallback import she_step_1d as fallback_step_1d
from white_noise_atlas._numerics import hermitian_sample_1d, k2_1d
from white_noise_atlas.she import (
    SHE1D,
    SHE2D,
    sample_stationary_1d,
    sample_stationary_2d,
    stationary_variance_1d,
    stationary_variance_2d,
)


def _demeaned(trajectory: np.ndarray) -> np.ndarray:
    """Subtract the spatial mean along the last axis; removes the unstable k=0 mode."""
    return trajectory - trajectory.mean(axis=-1, keepdims=True)


def test_stationary_variance_1d():
    """R5: empirical pointwise variance = (1/(2 pi)) sum_{k=1}^{K} 1/k^2 after one step from stationary.

    With N grid points the effective truncation is K = N/2 (Nyquist). Variance
    of the sample mean of u(x)^2 is bounded by 2 Var[u(x)]^2 / M (Gaussian).
    """
    rng = np.random.default_rng(11)
    N, M = 64, 4_000
    K = N // 2
    dt = 0.005
    sigma = 1.0
    target = stationary_variance_1d(K, sigma=sigma)

    solver = SHE1D(N)
    vals_at_point = np.empty(M)
    for i in range(M):
        u0_hat = sample_stationary_1d(N, rng, sigma=sigma)
        res = solver.solve(u0_hat, T=dt, dt=dt, sigma=sigma, rng=rng, store_every=1)
        u_final = _demeaned(res.trajectory[-1:, :])[0]
        vals_at_point[i] = u_final[0]

    emp_var = float(np.var(vals_at_point, ddof=1))
    sigma_band = np.sqrt(2.0 * target ** 2 / M)
    assert abs(emp_var - target) < 5.0 * sigma_band


def test_exponential_euler_preserves_stationary_1d():
    """R5: 200 steps from stationary -> variance unchanged within 5 sigma."""
    rng = np.random.default_rng(12)
    N, M = 64, 2_000
    K = N // 2
    dt = 0.01
    steps = 200
    sigma = 1.0
    target = stationary_variance_1d(K, sigma=sigma)

    solver = SHE1D(N)
    vals = np.empty(M)
    for i in range(M):
        u0_hat = sample_stationary_1d(N, rng, sigma=sigma)
        res = solver.solve(u0_hat, T=steps * dt, dt=dt, sigma=sigma, rng=rng, store_every=steps)
        u_final = _demeaned(res.trajectory[-1:, :])[0]
        vals[i] = u_final[0]

    emp_var = float(np.var(vals, ddof=1))
    sigma_band = np.sqrt(2.0 * target ** 2 / M)
    assert abs(emp_var - target) < 5.0 * sigma_band


def test_linearity_in_noise_strength():
    """Same pre-sampled noise: doubling sigma doubles every mode (pure-Python path: exact).

    We run the Python fallback directly to bypass any C++ rounding and check the
    analytic linearity of the exp-Euler flow in sigma.
    """
    rng = np.random.default_rng(13)
    N = 32
    k2 = k2_1d(N)
    _ = sample_stationary_1d(N, rng, sigma=1.0)  # advance rng for reproducibility
    eta = hermitian_sample_1d(N, rng)

    # From a zero initial state, the noise contribution scales linearly in sigma
    # and the deterministic decay contributes nothing: step(sigma=2, 0, eta) == 2 * step(sigma=1, 0, eta).
    u_a = np.zeros(N, dtype=np.complex128)
    u_b = np.zeros(N, dtype=np.complex128)
    fallback_step_1d(u_a, k2, 0.01, 1.0, eta)
    fallback_step_1d(u_b, k2, 0.01, 2.0, eta)
    diff = np.max(np.abs(u_b - 2.0 * u_a))
    assert diff < 1e-12


def test_determinism():
    """Same seed twice -> bitwise identical output (native path)."""
    N = 64
    dt = 0.002

    def run(seed: int) -> np.ndarray:
        rng = np.random.default_rng(seed)
        u0_hat = sample_stationary_1d(N, rng)
        solver = SHE1D(N)
        return solver.solve(u0_hat, T=0.2, dt=dt, rng=rng, store_every=100).trajectory

    a = run(42)
    b = run(42)
    assert np.array_equal(a, b)


def test_2d_requires_mollifier():
    """SHE2D.solve(mollifier_K=None) must raise with a message about distributional solutions."""
    rng = np.random.default_rng(14)
    N = 16
    solver = SHE2D(N)
    u0_hat = np.zeros((N, N), dtype=np.complex128)
    with pytest.raises(ValueError, match="distributional"):
        solver.solve(u0_hat, T=0.01, dt=0.01, mollifier_K=None, rng=rng)


def test_2d_stationary_variance():
    """R5 (2D): with cutoff K, stationary variance matches the truncated sum within 5 sigma."""
    rng = np.random.default_rng(15)
    N, M = 32, 2_000
    K = 8
    dt = 0.01
    sigma = 1.0
    target = stationary_variance_2d(N, K, sigma=sigma)

    solver = SHE2D(N)
    vals = np.empty(M)
    for i in range(M):
        u0_hat = sample_stationary_2d(N, K, rng, sigma=sigma)
        res = solver.solve(
            u0_hat, T=dt, dt=dt, sigma=sigma, mollifier_K=K, rng=rng, store_every=1
        )
        u = res.trajectory[-1]
        u = u - u.mean()
        vals[i] = u[0, 0]

    emp_var = float(np.var(vals, ddof=1))
    sigma_band = np.sqrt(2.0 * target ** 2 / M)
    assert abs(emp_var - target) < 5.0 * sigma_band


def test_structure_function_spatial_1d():
    """R6 spatial: empirical S_2(h) matches the truncated closed form within 5 sigma.

    Full test lives in test_regularity; this is a sanity check specific to the
    solver path (one step from stationary, compare at several h).
    """
    rng = np.random.default_rng(16)
    N, M = 64, 1_500
    K = N // 2
    dt = 0.005
    sigma = 1.0

    # Closed-form truncated structure function.
    k = np.arange(1, K + 1)
    h_idx = np.array([1, 4, 16, 31])
    xs = 2.0 * np.pi * h_idx / N
    analytic = np.array([(1.0 / np.pi) * float(np.sum((1 - np.cos(k * x)) / (k * k))) for x in xs])

    solver = SHE1D(N)
    accum = np.zeros_like(analytic)
    for _ in range(M):
        u0_hat = sample_stationary_1d(N, rng, sigma=sigma)
        res = solver.solve(u0_hat, T=dt, dt=dt, sigma=sigma, rng=rng, store_every=1)
        u = res.trajectory[-1]
        for i, h in enumerate(h_idx):
            d = np.roll(u, -int(h)) - u
            accum[i] += float(np.mean(d * d))
    accum /= M

    # Variance of (1/(M N)) sum over (i, j) (u_{j+h} - u_j)^2: use a loose Gaussian
    # upper bound Var <= 2 * S_2(h)^2 (variance of chi-square-1 with scale S_2(h)).
    sigma_band = np.sqrt(2.0 * analytic ** 2 / M)
    err = np.abs(accum - analytic)
    assert np.max(err / sigma_band) < 5.5
