"""Second-order structure functions, Holder regularity, and the SHE -> BM round-trip.

The 1D SHE on [0, 2 pi) has stationary pointwise Holder exponents 1/2 in space
and 1/4 in time (R6).  The closed-form truncated structure functions are:

.. math::
    S_2^{(K)}(h) = \\frac{1}{\\pi} \\sum_{k=1}^{K} \\frac{1 - \\cos(k h)}{k^2}

and analogously in time with :math:`1 - e^{-k^2 \\tau}`.  Untruncated limits
are :math:`S_2(h) = |h|/2 - h^2/(4 \\pi)` on :math:`[0, 2 \\pi]` and
:math:`T_2(\\tau) \\sim c \\sqrt{\\tau}` as :math:`\\tau \\to 0^+`.

Round-trip: integrating the stationary 1D solution against :math:`\\mathbb 1_{[0,x]}`
recovers a process whose increments scale like those of Brownian motion
on the torus.
"""

from __future__ import annotations

import numpy as np

from . import _native  # type: ignore


def analytic_structure_function_space(h: np.ndarray, K: int, sigma: float = 1.0) -> np.ndarray:
    """R6 spatial: truncated closed form S_2^(K)(h) = (sigma^2/pi) sum_{k=1}^K (1 - cos(k h))/k^2."""
    h = np.asarray(h, dtype=np.float64)
    k = np.arange(1, K + 1, dtype=np.float64)
    return (sigma ** 2 / np.pi) * np.sum((1.0 - np.cos(np.outer(h, k))) / (k * k), axis=1)


def analytic_structure_function_space_2d(
    h: np.ndarray, K: int, sigma: float = 1.0
) -> np.ndarray:
    """R6 in 2D: 1D-lag structure function along the x-axis for the mollified stationary field.

    With cutoff ``|k|_inf <= K``,
    ``S_2(h) = (sigma^2 / (2 pi)^2) sum_{(p,q) != (0,0), |p|,|q|<=K} (1 - cos(p h)) / (p^2 + q^2)``.
    """
    h = np.asarray(h, dtype=np.float64)
    rng = np.arange(-K, K + 1, dtype=np.int64)
    p, q = np.meshgrid(rng, rng, indexing="ij")
    p = p.ravel()
    q = q.ravel()
    keep = (p != 0) | (q != 0)
    p = p[keep].astype(np.float64)
    q = q[keep].astype(np.float64)
    k2 = p * p + q * q
    cos_ph = np.cos(np.outer(h, p))
    return (sigma ** 2 / (2.0 * np.pi) ** 2) * np.sum((1.0 - cos_ph) / k2[None, :], axis=1)


def analytic_structure_function_time(tau: np.ndarray, K: int, sigma: float = 1.0) -> np.ndarray:
    """R6 temporal: T_2^(K)(tau) = (sigma^2/pi) sum_{k=1}^K (1 - exp(-k^2 tau))/k^2."""
    tau = np.asarray(tau, dtype=np.float64)
    k = np.arange(1, K + 1, dtype=np.float64)
    return (sigma ** 2 / np.pi) * np.sum(
        (1.0 - np.exp(-np.outer(tau, k ** 2))) / (k * k), axis=1
    )


def structure_function_space(u: np.ndarray, h_indices: np.ndarray) -> np.ndarray:
    """Delegates to the native accumulator.

    ``u`` is a float64 array of shape (M, N) where rows are realizations on
    the torus grid.  ``h_indices`` is the list of integer lag indices in
    [0, N).  Returns S_2_hat(h_k) = mean_{m, j} (u[m, (j + h_k) % N] - u[m, j])^2.
    """
    u = np.ascontiguousarray(u, dtype=np.float64)
    hs = np.ascontiguousarray(h_indices, dtype=np.int64)
    return _native.structure_function_2(u, hs)


def structure_function_time(u_trajectory: np.ndarray, tau_indices: np.ndarray) -> np.ndarray:
    """Temporal structure function at a fixed location, averaged over spatial sites.

    ``u_trajectory`` is shape (n_times, n_realizations, N) or (n_times, N).  We
    average over both the realization axis (if present) and the N spatial sites,
    exploiting spatial stationarity.  Returns T_2_hat(tau_k) of shape (H,).
    """
    arr = np.asarray(u_trajectory, dtype=np.float64)
    if arr.ndim == 2:
        arr = arr[:, None, :]  # (T, 1, N)
    n_t, n_r, n_x = arr.shape

    tau_indices = np.asarray(tau_indices, dtype=np.int64)
    out = np.empty(tau_indices.shape[0], dtype=np.float64)
    for i, tau in enumerate(tau_indices):
        if tau <= 0 or tau >= n_t:
            raise ValueError("temporal lag must lie in (0, n_times)")
        diff = arr[tau:] - arr[:-tau]
        out[i] = float(np.mean(diff * diff))
    return out


def spatial_integral(u: np.ndarray, dx: float | None = None) -> np.ndarray:
    """v(x) = int_0^x (u(y) - mean(u)) dy via trapezoid, periodic on [0, 2 pi)."""
    if u.ndim != 1:
        raise ValueError("spatial_integral expects a 1-D array")
    N = u.shape[0]
    if dx is None:
        dx = 2.0 * np.pi / N
    mean_u = float(u.mean())
    u0 = u - mean_u
    # Cumulative trapezoid: first element is 0; subsequent are running integrals.
    incr = 0.5 * (u0[:-1] + u0[1:]) * dx
    v = np.concatenate([[0.0], np.cumsum(incr)])
    return v
