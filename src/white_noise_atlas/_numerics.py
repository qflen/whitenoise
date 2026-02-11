"""Shared numerical utilities: mode grids and Hermitian-symmetry helpers."""

from __future__ import annotations

import numpy as np


def mode_grid_1d(N: int) -> np.ndarray:
    """Return signed integer wavenumbers matching numpy's FFT ordering.

    Layout for even N: [0, 1, ..., N/2, -N/2+1, ..., -1].
    For odd N: np.fft.fftfreq-based ordering times N.
    """
    return np.fft.fftfreq(N, d=1.0 / N).astype(np.int64)


def mode_grid_2d(N: int) -> tuple[np.ndarray, np.ndarray]:
    k = mode_grid_1d(N)
    kx, ky = np.meshgrid(k, k, indexing="ij")
    return kx, ky


def k2_1d(N: int) -> np.ndarray:
    """Squared integer wavenumbers on the torus [0, 2 pi), grid N."""
    k = mode_grid_1d(N)
    return (k.astype(np.float64)) ** 2


def k2_2d(N: int) -> np.ndarray:
    kx, ky = mode_grid_2d(N)
    return (kx.astype(np.float64) ** 2 + ky.astype(np.float64) ** 2)


def hermitian_sample_1d(N: int, rng: np.random.Generator) -> np.ndarray:
    """Hermitian-symmetric complex Gaussian on the 1D mode grid.

    Produces Z[k] with the law:
      Z[0] ~ N(0,1) (real)
      Z[N/2] ~ N(0,1) (real) if N even
      Z[k] = (A + i B)/sqrt(2) for 1 <= k < N/2, A,B ~ N(0,1) iid
      Z[N-k] = conj(Z[k])
    """
    Z = np.zeros(N, dtype=np.complex128)
    Z[0] = rng.standard_normal()
    if N % 2 == 0:
        Z[N // 2] = rng.standard_normal()
    kmax = (N - 1) // 2
    for k in range(1, kmax + 1):
        A = rng.standard_normal()
        B = rng.standard_normal()
        Z[k] = (A + 1j * B) / np.sqrt(2.0)
        Z[N - k] = np.conj(Z[k])
    return Z


def hermitian_sample_2d(N: int, rng: np.random.Generator) -> np.ndarray:
    """Hermitian-symmetric complex Gaussian on the 2D mode grid.

    Implements the symmetry Z[-k,-l] = conj(Z[k,l]) with real self-conjugate
    modes {(0,0), (N/2,0), (0,N/2), (N/2,N/2)} (when N is even) carrying
    variance 1.  All other modes carry variance 1/2 + 1/2 (real/imag) so that
    |Z|^2 has mean 1.
    """
    if N % 2 != 0:
        raise ValueError("hermitian_sample_2d: N must be even")
    Z = np.zeros((N, N), dtype=np.complex128)
    half = N // 2

    # Iterate in a fixed canonical order.
    self_conj = {(0, 0), (half, 0), (0, half), (half, half)}
    filled = np.zeros((N, N), dtype=bool)

    for a, b in self_conj:
        Z[a, b] = rng.standard_normal()
        filled[a, b] = True

    # Row 0 and row half: 1-D Hermitian symmetry along columns 1..half-1.
    for row in (0, half):
        for col in range(1, half):
            A = rng.standard_normal()
            B = rng.standard_normal()
            Z[row, col] = (A + 1j * B) / np.sqrt(2.0)
            Z[row, (-col) % N] = np.conj(Z[row, col])
            filled[row, col] = True
            filled[row, (-col) % N] = True

    # Remaining: iterate rows 1..half-1 fully, mirror to rows half+1..N-1 col 0..N-1.
    # Also handle columns 0 and half specially for those rows (1-D symmetry along rows).
    for row in range(1, half):
        for col in (0, half):
            A = rng.standard_normal()
            B = rng.standard_normal()
            Z[row, col] = (A + 1j * B) / np.sqrt(2.0)
            Z[(-row) % N, col] = np.conj(Z[row, col])
            filled[row, col] = True
            filled[(-row) % N, col] = True
        for col in range(1, N):
            if col == half:
                continue
            if filled[row, col]:
                continue
            A = rng.standard_normal()
            B = rng.standard_normal()
            Z[row, col] = (A + 1j * B) / np.sqrt(2.0)
            Z[(-row) % N, (-col) % N] = np.conj(Z[row, col])
            filled[row, col] = True
            filled[(-row) % N, (-col) % N] = True

    assert filled.all(), "hermitian_sample_2d: missed modes"
    return Z


def spectral_grid_x_1d(N: int) -> np.ndarray:
    """Physical grid on [0, 2 pi) of size N."""
    return 2.0 * np.pi * np.arange(N) / N


def spectral_grid_x_2d(N: int) -> tuple[np.ndarray, np.ndarray]:
    x = spectral_grid_x_1d(N)
    return np.meshgrid(x, x, indexing="ij")


def cell_width_1d(N: int) -> float:
    return 2.0 * np.pi / N


def cell_area_2d(N: int) -> float:
    h = cell_width_1d(N)
    return h * h
