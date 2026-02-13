"""Rigorous construction of real-valued white noise on the torus.

Grid sample (R1). Let :math:`x_j = 2\\pi j / N`, cell width :math:`h = 2\\pi / N`.
Take :math:`\\xi_j = Z_j / \\sqrt{h}` with :math:`Z_j \\sim \\mathcal{N}(0, I)`. The
Riemann pairing

.. math::
    \\langle \\xi, f \\rangle := h \\sum_j \\xi_j f(x_j)

has variance :math:`\\sum_j f(x_j)^2 h \\to \\|f\\|_{L^2}^2` as :math:`N \\to \\infty`.

Spectral sample (R1). Draw Hermitian-symmetric complex Gaussians
:math:`\\hat Z_k` on the mode grid and set :math:`\\xi_j = (F^* \\hat Z)_j / \\sqrt{h}`.
Under mesh refinement, the two samplers define laws on :math:`C^\\infty(T)^*`
that agree on every smooth test functional to all finite moments.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ._numerics import (
    cell_area_2d,
    cell_width_1d,
    hermitian_sample_1d,
    hermitian_sample_2d,
    spectral_grid_x_1d,
    spectral_grid_x_2d,
)


def _dft_inverse_1d(Zhat: np.ndarray) -> np.ndarray:
    """Inverse DFT with the unitary convention F_{kj} = N^{-1/2} e^{-i 2 pi k j / N}.

    Returns the real-valued field when ``Zhat`` is Hermitian-symmetric.
    """
    N = Zhat.shape[0]
    # np.fft.ifft uses sum_k X_k e^{i 2 pi k j / N} / N, i.e. (F^* X)_j / sqrt(N).
    # So (F^* Zhat)_j = sqrt(N) * ifft(Zhat).
    return np.sqrt(N) * np.fft.ifft(Zhat)


def _dft_inverse_2d(Zhat: np.ndarray) -> np.ndarray:
    N = Zhat.shape[0]
    return N * np.fft.ifft2(Zhat)


@dataclass(frozen=True)
class WhiteNoise1D:
    """White noise sampler on ``T = [0, 2*pi)`` discretized at ``N`` points."""

    N: int

    def grid(self) -> np.ndarray:
        return spectral_grid_x_1d(self.N)

    def cell_width(self) -> float:
        return cell_width_1d(self.N)

    def sample(self, rng: np.random.Generator) -> np.ndarray:
        """Direct grid sample xi_j = Z_j / sqrt(h)."""
        h = self.cell_width()
        return rng.standard_normal(self.N) / np.sqrt(h)

    def sample_spectral(self, rng: np.random.Generator) -> np.ndarray:
        """Spectral sample xi_j = (F^* Zhat)_j / sqrt(h) with Hermitian symmetry."""
        h = self.cell_width()
        Zhat = hermitian_sample_1d(self.N, rng)
        xi = _dft_inverse_1d(Zhat) / np.sqrt(h)
        # Take the real part; the imaginary part is numerical noise (< 1e-12).
        return xi.real.copy()


@dataclass(frozen=True)
class WhiteNoise2D:
    """White noise sampler on the 2D torus discretized at ``N x N``."""

    N: int

    def grid(self) -> tuple[np.ndarray, np.ndarray]:
        return spectral_grid_x_2d(self.N)

    def cell_area(self) -> float:
        return cell_area_2d(self.N)

    def sample(self, rng: np.random.Generator) -> np.ndarray:
        h2 = self.cell_area()
        return rng.standard_normal((self.N, self.N)) / np.sqrt(h2)

    def sample_spectral(self, rng: np.random.Generator) -> np.ndarray:
        h2 = self.cell_area()
        Zhat = hermitian_sample_2d(self.N, rng)
        xi = _dft_inverse_2d(Zhat) / np.sqrt(h2)
        return xi.real.copy()


def pair(xi: np.ndarray, f_values: np.ndarray, h: float) -> float:
    """Riemann pairing <xi, f> = h * sum_j xi_j f(x_j)."""
    return float(h * np.sum(xi * f_values))


def pair_2d(xi: np.ndarray, f_values: np.ndarray, h2: float) -> float:
    """Riemann pairing in 2D: h^2 * sum_{j,k} xi_{j,k} f(x_j, y_k)."""
    return float(h2 * np.sum(xi * f_values))


def mollify_spectral_1d(xi: np.ndarray, K: int) -> np.ndarray:
    """Zero out Fourier modes with |k| > K. Returns the band-limited field."""
    N = xi.shape[0]
    Fhat = np.fft.fft(xi)
    k = np.fft.fftfreq(N, d=1.0 / N).astype(np.int64)
    Fhat[np.abs(k) > K] = 0.0
    return np.fft.ifft(Fhat).real.copy()


def mollify_spectral_2d(xi: np.ndarray, K: int) -> np.ndarray:
    """Zero out Fourier modes with max(|k_x|, |k_y|) > K."""
    N = xi.shape[0]
    Fhat = np.fft.fft2(xi)
    k = np.fft.fftfreq(N, d=1.0 / N).astype(np.int64)
    kx, ky = np.meshgrid(k, k, indexing="ij")
    mask = (np.abs(kx) <= K) & (np.abs(ky) <= K)
    Fhat = np.where(mask, Fhat, 0.0)
    return np.fft.ifft2(Fhat).real.copy()
