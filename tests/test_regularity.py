"""Spatial/temporal structure functions of the 1D SHE and the round-trip to BM.

Targets R6 (closed-form truncated structure functions) and R7 (BM-like spatial
increments of the stationary field).
"""

from __future__ import annotations

import numpy as np

from white_noise_atlas.regularity import (
    analytic_structure_function_space,
    analytic_structure_function_space_2d,
    analytic_structure_function_time,
    structure_function_space,
    structure_function_time,
)
from white_noise_atlas.she import (
    SHE1D,
    _hat_to_real_2d,
    sample_stationary_1d,
    sample_stationary_2d,
)

__all__ = ["SHE1D"]


def _simulate_stationary_fields(M: int, N: int, rng: np.random.Generator) -> np.ndarray:
    """Draw ``M`` independent stationary spectral samples and return real-space fields."""
    from white_noise_atlas.she import _hat_to_real_1d
    out = np.empty((M, N), dtype=np.float64)
    for i in range(M):
        u0_hat = sample_stationary_1d(N, rng, sigma=1.0)
        out[i] = _hat_to_real_1d(u0_hat).real
    return out


def test_structure_function_spatial_closed_form():
    """R6 spatial: empirical S_2(h) across a broad panel of lags matches the truncated closed form."""
    rng = np.random.default_rng(21)
    N, M = 128, 1_500
    K = N // 2
    sigma = 1.0

    u = _simulate_stationary_fields(M, N, rng)
    h_indices = np.array([1, 2, 4, 8, 16, 32, 48, 63], dtype=np.int64)
    xs = 2.0 * np.pi * h_indices / N
    emp = structure_function_space(u, h_indices)
    target = analytic_structure_function_space(xs, K, sigma=sigma)

    # Gaussian upper bound: Var(emp_S_2(h)) <= 2 * S_2(h)^2 / M.
    sigma_band = np.sqrt(2.0 * target ** 2 / M)
    err = np.abs(emp - target)
    assert np.max(err / sigma_band) < 5.5, f"errs = {err}, sigma_band = {sigma_band}"


def test_structure_function_temporal_closed_form():
    """R6 temporal: empirical T_2(tau) at a panel of lags matches the truncated closed form.

    We average across M independent stationary trajectories so the effective
    sample count for the Monte Carlo band is simply M; Var(emp_T_2) <= 2 T_2^2 / M
    by the Gaussian kurtosis bound.
    """
    rng = np.random.default_rng(22)
    N = 64
    K = N // 2
    sigma = 1.0
    dt = 0.002
    M = 600
    tau_indices = np.array([1, 2, 5, 10, 20, 50], dtype=np.int64)
    max_tau = int(tau_indices.max())

    solver = SHE1D(N)

    emp = np.zeros(tau_indices.shape[0])
    for _ in range(M):
        u0_hat = sample_stationary_1d(N, rng, sigma=sigma)
        res = solver.solve(u0_hat, T=max_tau * dt, dt=dt, sigma=sigma, rng=rng, store_every=1)
        u = res.trajectory - res.trajectory.mean(axis=1, keepdims=True)
        for i, tau_idx in enumerate(tau_indices):
            diff = u[int(tau_idx)] - u[0]
            emp[i] += float(np.mean(diff * diff))
    emp /= M

    taus = tau_indices * dt
    target = analytic_structure_function_time(taus, K, sigma=sigma)

    # Each per-trajectory measurement is an average over N spatial sites of
    # (u(tau) - u(0))^2; treating per-trajectory means as independent across M runs,
    # Var(emp[i]) <= 2 * target[i]^2 / M (Gaussian kurtosis upper bound).
    sigma_band = np.sqrt(2.0 * target ** 2 / M)
    err = np.abs(emp - target)
    assert np.max(err / sigma_band) < 5.5, f"emp={emp}, target={target}, band={sigma_band}"
    _ = structure_function_time  # keep the helper exercised elsewhere


def test_structure_function_spatial_2d_closed_form():
    """R6 in 2D: empirical S_2(h) along the x-axis matches the double-sum closed form.

    The mollified stationary field has covariance
    ``C(r) = (sigma^2 / (2 pi)^2) sum_{k != 0, |k|_inf <= K} cos(k . r) / (2 |k|^2)``
    so ``S_2((h, 0)) = (sigma^2 / (2 pi)^2) sum (1 - cos(p h)) / (p^2 + q^2)``.
    """
    rng = np.random.default_rng(24)
    N, M = 32, 3_000
    K = 8
    sigma = 1.0

    fields = np.empty((M, N, N), dtype=np.float64)
    for i in range(M):
        u0_hat = sample_stationary_2d(N, K, rng, sigma=sigma)
        fields[i] = _hat_to_real_2d(u0_hat).real

    h_indices = np.array([1, 2, 4, 8], dtype=np.int64)
    emp = np.empty(h_indices.shape[0])
    for i, h in enumerate(h_indices):
        diff = np.roll(fields, -int(h), axis=1) - fields
        emp[i] = float(np.mean(diff * diff))

    xs = 2.0 * np.pi * h_indices / N
    target = analytic_structure_function_space_2d(xs, K, sigma=sigma)
    sigma_band = np.sqrt(2.0 * target ** 2 / M)
    err = np.abs(emp - target)
    assert np.max(err / sigma_band) < 5.5, f"emp={emp}, target={target}, band={sigma_band}"


def test_round_trip_to_bm():
    """R7: the stationary SHE solution has BM-like spatial increments.

    For u stationary with covariance E[u(x)u(y)] = const - (sigma^2/4)|x-y| + O((x-y)^2),
    the rescaled second moment E[(u(x)-u(0))^2] / |x| converges to sigma^2/2 as x -> 0.
    We verify the ratio is approximately constant across a panel of x values within
    a 5 sigma Gaussian band.
    """
    rng = np.random.default_rng(23)
    N, M = 128, 4_000
    sigma = 1.0

    u = _simulate_stationary_fields(M, N, rng)
    # Five x-values ranging from very small to moderately large.
    h_indices = np.array([1, 2, 4, 8, 16], dtype=np.int64)
    xs = 2.0 * np.pi * h_indices / N

    emp = structure_function_space(u, h_indices)
    ratio = emp / xs  # empirical E[(u(x)-u(0))^2] / x

    # Leading-order target is sigma^2 / 2 = 0.5 for sigma = 1.
    # Analytic value S_2(x) / x from R6 is slightly below 0.5 for larger x
    # (correction -x/(4 pi) on the torus); compare each ratio to its own
    # analytic prediction rather than the idealised constant.
    K = N // 2
    target_S2 = analytic_structure_function_space(xs, K, sigma=sigma)
    target_ratio = target_S2 / xs

    sigma_band = np.sqrt(2.0 * target_S2 ** 2 / M) / xs
    # Assert ratio at each x is within 5 sigma of its analytic target.
    assert np.all(np.abs(ratio - target_ratio) < 5.0 * sigma_band)
    # Also verify that the ratios are *flat in x* at leading order:
    # the analytic target varies by at most |x_max - x_min|/(4 pi) relative
    # to sigma^2/2 in the small-x regime.  This sanity check just asserts that
    # none of the ratios fall outside the bracket [0.3, 0.6].
    assert np.all((ratio > 0.3) & (ratio < 0.6)), ratio
