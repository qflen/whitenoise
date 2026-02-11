"""Pure-NumPy fallback implementations of the native kernels.

Used when the C++ extension is unavailable. The reference signatures and
formulas are identical to those in src/cxx/ — every operation must match to
within 1e-10 to keep the parity tests honest.
"""

from __future__ import annotations

import numpy as np


def has_openmp() -> bool:
    return False


def she_step_1d(
    u_hat: np.ndarray,
    k2: np.ndarray,
    dt: float,
    sigma: float,
    eta: np.ndarray,
) -> None:
    """In-place exponential-Euler step for 1D SHE. Mutates ``u_hat``."""
    if u_hat.ndim != 1 or k2.ndim != 1 or eta.ndim != 1:
        raise ValueError("she_step_1d: u_hat, k2, eta must be 1-D arrays")
    if not (u_hat.shape == k2.shape == eta.shape):
        raise ValueError("she_step_1d: shape mismatch between u_hat, k2, eta")

    sqrt_dt = np.sqrt(dt)
    # Use np.expm1(-2 k2 dt) = exp(-2 k2 dt) - 1 => 1 - exp(...) = -expm1(...)
    # This matches the C++ kernel exactly.
    zero = (k2 == 0.0)
    nonzero = ~zero

    if np.any(zero):
        u_hat[zero] = u_hat[zero] + sigma * sqrt_dt * eta[zero].real

    if np.any(nonzero):
        kk = k2[nonzero]
        a = np.exp(-kk * dt)
        one_minus_a2 = -np.expm1(-2.0 * kk * dt)
        s = sigma * np.sqrt(one_minus_a2 / (2.0 * kk))
        u_hat[nonzero] = a * u_hat[nonzero] + s * eta[nonzero]


def she_step_2d(
    u_hat: np.ndarray,
    k2: np.ndarray,
    dt: float,
    sigma: float,
    eta: np.ndarray,
    mask: np.ndarray,
) -> None:
    """In-place exponential-Euler step for 2D SHE with UV mask. Mutates ``u_hat``."""
    if u_hat.ndim != 2 or k2.ndim != 2 or eta.ndim != 2 or mask.ndim != 2:
        raise ValueError("she_step_2d: all arrays must be 2-D")
    if not (u_hat.shape == k2.shape == eta.shape == mask.shape):
        raise ValueError("she_step_2d: shape mismatch across arrays")

    sqrt_dt = np.sqrt(dt)
    eta_eff = np.where(mask.astype(bool), eta, 0.0 + 0.0j)

    zero = (k2 == 0.0)
    nonzero = ~zero

    if np.any(zero):
        u_hat[zero] = u_hat[zero] + sigma * sqrt_dt * eta_eff[zero].real

    if np.any(nonzero):
        kk = k2[nonzero]
        a = np.exp(-kk * dt)
        one_minus_a2 = -np.expm1(-2.0 * kk * dt)
        s = sigma * np.sqrt(one_minus_a2 / (2.0 * kk))
        u_hat[nonzero] = a * u_hat[nonzero] + s * eta_eff[nonzero]


def structure_function_2(u: np.ndarray, hs: np.ndarray) -> np.ndarray:
    """Second-order spatial structure function across realizations."""
    if u.ndim != 2:
        raise ValueError("structure_function_2: u must be 2-D (M, N)")
    if hs.ndim != 1:
        raise ValueError("structure_function_2: hs must be 1-D")
    M, N = u.shape
    if np.any(hs < 0) or np.any(hs >= N):
        raise ValueError("structure_function_2: hs entries must be in [0, N)")
    hs = np.asarray(hs, dtype=np.int64)
    out = np.empty(hs.shape[0], dtype=np.float64)
    for i, h in enumerate(hs):
        diff = np.roll(u, -int(h), axis=1) - u
        out[i] = float(np.mean(diff * diff))
    return out
