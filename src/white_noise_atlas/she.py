"""Stochastic heat equation on the torus.

Solves the linear SPDE

.. math::
    \\partial_t u = \\Delta u + \\sigma \\dot W

with periodic boundary conditions.  In Fourier space each mode decouples
into an OU SDE :math:`d \\hat u_k = -|k|^2 \\hat u_k \\, dt + \\sigma \\, dW_k`.
The exponential-Euler update implemented in the native kernel is *exact*
for the linear flow (R4).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import _native, _native_fallback  # type: ignore
from ._numerics import (
    hermitian_sample_1d,
    hermitian_sample_2d,
    k2_1d,
    k2_2d,
    mode_grid_2d,
)

# Per-call overhead in the 1D native kernel dominates until the mode array is
# large enough. Benchmarked crossover on an M-series Mac: NumPy faster below
# N=2048, C++ faster at or above. Parity tests ensure both paths agree to 1e-10.
_SHE1D_NATIVE_THRESHOLD = 2048

# -- 1D SHE ------------------------------------------------------------------

def _hat_to_real_1d(u_hat: np.ndarray) -> np.ndarray:
    """Inverse DFT with the 'sqrt(N)' unitary convention.

    u(x_j) = (1/sqrt(2 pi)) * sum_k u_hat_k * e^{i k x_j}.

    The factor (1/sqrt(2 pi)) matches the L^2 pairing used by the exp-Euler
    scheme (where each mode carries energy 1/(2 |k|^2)).
    """
    N = u_hat.shape[0]
    # np.fft.ifft is (1/N) * sum_k X_k e^{i 2 pi k j / N}.
    # On the torus [0, 2 pi) we want u(x_j) = (1/sqrt(2 pi)) sum_k u_hat_k e^{i k x_j}
    # where x_j = 2 pi j / N.  So u(x_j) = (N / sqrt(2 pi)) * ifft(u_hat)_j.
    return (N / np.sqrt(2.0 * np.pi)) * np.fft.ifft(u_hat)


def _real_to_hat_1d(u_real: np.ndarray) -> np.ndarray:
    N = u_real.shape[0]
    return (np.sqrt(2.0 * np.pi) / N) * np.fft.fft(u_real)


def sample_stationary_1d(N: int, rng: np.random.Generator, sigma: float = 1.0) -> np.ndarray:
    """Draw a Fourier-space stationary sample: u_hat_k ~ CN(0, sigma^2/(2 |k|^2)) for k != 0.

    Uses the Hermitian-symmetric complex Gaussian sampler and rescales per mode.
    The k=0 mode is set to zero (stationary-in-law up to a constant).
    """
    Z = hermitian_sample_1d(N, rng)
    k2 = k2_1d(N)
    u_hat = np.zeros(N, dtype=np.complex128)
    nz = k2 > 0
    u_hat[nz] = sigma * np.sqrt(1.0 / (2.0 * k2[nz])) * Z[nz]
    return u_hat


@dataclass(frozen=True)
class SHE1DResult:
    """Result of a 1D SHE run on the grid [0, 2 pi)."""

    trajectory_hat: np.ndarray  # shape (n_snapshots, N), complex128 Fourier modes
    trajectory: np.ndarray       # shape (n_snapshots, N), real space values
    times: np.ndarray
    x: np.ndarray


class SHE1D:
    """One-dimensional SHE solver using the exponential-Euler spectral kernel."""

    def __init__(self, N: int):
        self.N = N
        self._k2 = k2_1d(N)

    def solve(
        self,
        u0_hat: np.ndarray,
        T: float,
        dt: float,
        *,
        sigma: float = 1.0,
        rng: np.random.Generator,
        store_every: int = 1,
    ) -> SHE1DResult:
        """Advance the spectral state by the exponential-Euler kernel.

        ``u0_hat`` is modified out-of-place (we copy).  Snapshots are stored
        at indices 0, store_every, 2*store_every, ....
        """
        if u0_hat.shape != (self.N,):
            raise ValueError(f"u0_hat shape mismatch: {u0_hat.shape} vs ({self.N},)")
        n_steps = int(np.round(T / dt))
        n_snaps = n_steps // store_every + 1

        u_hat = np.ascontiguousarray(u0_hat.astype(np.complex128, copy=True))
        trajectory_hat = np.empty((n_snaps, self.N), dtype=np.complex128)
        trajectory = np.empty((n_snaps, self.N), dtype=np.float64)
        times = np.empty(n_snaps, dtype=np.float64)

        step_fn = (
            _native.she_step_1d
            if self.N >= _SHE1D_NATIVE_THRESHOLD
            else _native_fallback.she_step_1d
        )

        snap = 0
        trajectory_hat[snap] = u_hat
        trajectory[snap] = _hat_to_real_1d(u_hat).real
        times[snap] = 0.0
        snap += 1

        for step in range(1, n_steps + 1):
            eta = hermitian_sample_1d(self.N, rng)
            step_fn(u_hat, self._k2, dt, sigma, eta)
            if step % store_every == 0 or step == n_steps:
                trajectory_hat[snap] = u_hat
                trajectory[snap] = _hat_to_real_1d(u_hat).real
                times[snap] = step * dt
                snap += 1

        trajectory_hat = trajectory_hat[:snap]
        trajectory = trajectory[:snap]
        times = times[:snap]
        x = 2.0 * np.pi * np.arange(self.N) / self.N
        return SHE1DResult(trajectory_hat=trajectory_hat, trajectory=trajectory, times=times, x=x)


# -- 2D SHE ------------------------------------------------------------------

def _hat_to_real_2d(u_hat: np.ndarray) -> np.ndarray:
    N = u_hat.shape[0]
    return (N * N / (2.0 * np.pi)) * np.fft.ifft2(u_hat)


def build_cutoff_mask(N: int, K: int) -> np.ndarray:
    if K is None:
        raise ValueError("mollifier_K is required in 2D (SHE has only distributional solutions)")
    kx, ky = mode_grid_2d(N)
    return ((np.abs(kx) <= K) & (np.abs(ky) <= K)).astype(np.uint8)


def sample_stationary_2d(N: int, K: int, rng: np.random.Generator, sigma: float = 1.0) -> np.ndarray:
    """Mollified stationary sample: variance sigma^2 / (2 |k|^2) on |k|_inf <= K, zero above."""
    Z = hermitian_sample_2d(N, rng)
    mask = build_cutoff_mask(N, K).astype(bool)
    k2 = k2_2d(N)
    u_hat = np.zeros((N, N), dtype=np.complex128)
    nz = (k2 > 0) & mask
    u_hat[nz] = sigma * np.sqrt(1.0 / (2.0 * k2[nz])) * Z[nz]
    return u_hat


@dataclass(frozen=True)
class SHE2DResult:
    trajectory_hat: np.ndarray  # (n_snapshots, N, N) complex
    trajectory: np.ndarray       # (n_snapshots, N, N) real
    times: np.ndarray


class SHE2D:
    """Two-dimensional UV-mollified SHE solver."""

    def __init__(self, N: int):
        self.N = N
        self._k2 = k2_2d(N)

    def solve(
        self,
        u0_hat: np.ndarray,
        T: float,
        dt: float,
        *,
        sigma: float = 1.0,
        mollifier_K: int | None,
        rng: np.random.Generator,
        store_every: int = 1,
    ) -> SHE2DResult:
        if mollifier_K is None:
            raise ValueError(
                "mollifier_K must be given in 2D: SHE has only distributional solutions "
                "(no pointwise field), so every finite-dimensional simulation requires a UV cutoff."
            )
        if u0_hat.shape != (self.N, self.N):
            raise ValueError(f"u0_hat shape mismatch: {u0_hat.shape} vs ({self.N}, {self.N})")

        mask = build_cutoff_mask(self.N, mollifier_K)
        # Noise is band-limited to the cutoff; if u0_hat carries mass above it,
        # those modes would decay deterministically while never being forced,
        # breaking the downstream stationarity assumption.
        outside = np.abs(u0_hat) > 0
        outside &= mask == 0
        if np.any(outside):
            raise ValueError(
                f"u0_hat has nonzero modes outside |k|_inf <= {mollifier_K}; "
                "the noise mollifier only forces modes inside the cutoff, so "
                "initial mass above it is inconsistent with the scheme."
            )
        n_steps = int(np.round(T / dt))
        n_snaps = n_steps // store_every + 1

        u_hat = np.ascontiguousarray(u0_hat.astype(np.complex128, copy=True))
        trajectory_hat = np.empty((n_snaps, self.N, self.N), dtype=np.complex128)
        trajectory = np.empty((n_snaps, self.N, self.N), dtype=np.float64)
        times = np.empty(n_snaps, dtype=np.float64)

        snap = 0
        trajectory_hat[snap] = u_hat
        trajectory[snap] = _hat_to_real_2d(u_hat).real
        times[snap] = 0.0
        snap += 1

        for step in range(1, n_steps + 1):
            eta = hermitian_sample_2d(self.N, rng)
            _native.she_step_2d(u_hat, self._k2, dt, sigma, eta, mask)
            if step % store_every == 0 or step == n_steps:
                trajectory_hat[snap] = u_hat
                trajectory[snap] = _hat_to_real_2d(u_hat).real
                times[snap] = step * dt
                snap += 1

        trajectory_hat = trajectory_hat[:snap]
        trajectory = trajectory[:snap]
        times = times[:snap]
        return SHE2DResult(trajectory_hat=trajectory_hat, trajectory=trajectory, times=times)


# -- Analytic truncated variance formulas ------------------------------------

def stationary_variance_1d(K: int, sigma: float = 1.0) -> float:
    """R5: truncated stationary variance of u(x) on [0, 2 pi) with K modes (one-sided).

    Var_K[u(x)] = (sigma^2 / (2 pi)) * sum_{k=1}^{K} 1 / k^2.
    """
    k = np.arange(1, K + 1)
    return (sigma ** 2 / (2.0 * np.pi)) * float(np.sum(1.0 / (k * k)))


def stationary_variance_2d(N: int, K: int, sigma: float = 1.0) -> float:
    """R5 in 2D with a |k|_inf <= K cutoff: sum_{(k,l) != 0, |k|,|l|<=K} sigma^2 / (2 (k^2+l^2))."""
    kx, ky = mode_grid_2d(N)
    k2 = kx ** 2 + ky ** 2
    mask = (np.abs(kx) <= K) & (np.abs(ky) <= K) & (k2 > 0)
    return (sigma ** 2 / (2.0 * np.pi) ** 2) * float(np.sum(1.0 / (2.0 * k2[mask])))
