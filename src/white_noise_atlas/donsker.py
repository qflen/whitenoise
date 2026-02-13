"""Donsker's invariance principle: rescaled random walks converging to Brownian motion.

The classical statement: if :math:`(X_k)` are iid with mean zero and variance one,
then the linear interpolation of

.. math::
    W^{(n)}(t) = \\frac{1}{\\sqrt{n}} \\sum_{k=1}^{\\lfloor n t \\rfloor} X_k

converges in distribution on :math:`C([0, 1])` to a standard Brownian motion
:math:`W`.  The invariance is expressed here via moments of path functionals;
the tests check that moment statistics are independent of the increment family
to within Monte-Carlo error bands.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

IncrementKind = Literal["gaussian", "rademacher", "uniform", "exp_centered"]


@dataclass(frozen=True)
class DonskerPaths:
    """Rescaled-walk sample paths on [0, 1].

    ``values`` is an array of shape (n_paths, n_steps + 1) with ``values[:, 0] = 0``.
    ``t`` is the associated time grid of shape (n_steps + 1,).
    """

    values: np.ndarray
    t: np.ndarray
    kind: IncrementKind
    n_steps: int
    n_paths: int


def _draw_increments(kind: IncrementKind, shape: tuple[int, int], rng: np.random.Generator) -> np.ndarray:
    """Draw i.i.d. increments of variance 1 and mean 0 under the requested family."""
    if kind == "gaussian":
        return rng.standard_normal(shape)
    if kind == "rademacher":
        # P(X = +1) = P(X = -1) = 1/2; var = 1.
        return 2.0 * rng.integers(0, 2, size=shape).astype(np.float64) - 1.0
    if kind == "uniform":
        # Uniform on [-sqrt(3), +sqrt(3)] has variance 1.
        s3 = np.sqrt(3.0)
        return rng.uniform(-s3, s3, size=shape)
    if kind == "exp_centered":
        # Exp(1) - 1 has mean 0 and variance 1.
        return rng.standard_exponential(size=shape) - 1.0
    raise ValueError(f"unknown increment kind: {kind!r}")


def rescaled_walk(
    n_steps: int,
    n_paths: int,
    *,
    increment: IncrementKind = "gaussian",
    rng: np.random.Generator,
) -> DonskerPaths:
    """Build Donsker's pre-limit: rescale space by 1/sqrt(n) and time by 1/n.

    Returns paths on the uniform grid :math:`t_k = k/n`, ``k = 0, ..., n``.
    The terminal value :math:`W^{(n)}(1)` has variance :math:`= 1` by construction.
    """
    if n_steps <= 0:
        raise ValueError("n_steps must be positive")
    if n_paths <= 0:
        raise ValueError("n_paths must be positive")

    X = _draw_increments(increment, (n_paths, n_steps), rng)
    partial = np.cumsum(X, axis=1) / np.sqrt(n_steps)
    values = np.concatenate([np.zeros((n_paths, 1)), partial], axis=1)
    t = np.arange(n_steps + 1) / n_steps
    return DonskerPaths(values=values, t=t, kind=increment, n_steps=n_steps, n_paths=n_paths)


# -- Path functionals --------------------------------------------------------

def terminal(paths: DonskerPaths) -> np.ndarray:
    """W^(n)(1) across paths."""
    return paths.values[:, -1]


def maximum(paths: DonskerPaths) -> np.ndarray:
    """sup_{t in [0,1]} W^(n)(t) over the sample grid."""
    return paths.values.max(axis=1)


def l2_norm(paths: DonskerPaths) -> np.ndarray:
    """(int_0^1 W^(n)(t)^2 dt)^{1/2} via trapezoidal rule on the sample grid."""
    w2 = paths.values ** 2
    integral = np.trapezoid(w2, x=paths.t, axis=1)
    return np.sqrt(integral)


def occupation_time(paths: DonskerPaths, level: float = 0.0) -> np.ndarray:
    """Fraction of time the path spends strictly above ``level``."""
    above = paths.values > level
    # Trapezoidal weight on the 0/1 occupation indicator (closer to continuous time).
    w = 0.5 * (above[:, :-1].astype(np.float64) + above[:, 1:].astype(np.float64))
    dt = np.diff(paths.t)
    return (w * dt[None, :]).sum(axis=1)


def quadratic_variation(paths: DonskerPaths) -> np.ndarray:
    """Sum of squared increments of the rescaled walk.

    For Donsker's walk, E[sum (Delta W^(n))^2] = 1 for any n,
    with variance :math:`\\sim 2 / n` (Gaussian case; the same scaling holds for
    any finite-fourth-moment family).
    """
    dW = np.diff(paths.values, axis=1)
    return (dW ** 2).sum(axis=1)
