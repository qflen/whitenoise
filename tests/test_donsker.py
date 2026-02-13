"""Donsker's invariance principle expressed through moment statistics.

Instead of measuring convergence of laws via a K-S-style metric, we check a
panel of path functionals whose *expectations* are independent of the
increment family to within explicitly-bounded Monte Carlo error. Each test
cites its target R-number or classical identity.
"""

from __future__ import annotations

import numpy as np
import pytest

from white_noise_atlas.donsker import (
    occupation_time,
    quadratic_variation,
    rescaled_walk,
    terminal,
)

N_STEPS = 500
N_PATHS = 20_000

FAMILIES = ["gaussian", "rademacher", "uniform", "exp_centered"]


# A safe upper bound on the fourth moment of any increment family used here:
#   Gaussian: 3
#   Rademacher: 1
#   Uniform[-sqrt(3), sqrt(3)]: 9/5
#   Exp(1) - 1: 9 (computed from moment-generating function)
# => mu4(W^(n)(1)) = mu4_X / n + 3 (n-1)/n <= mu4_X / n + 3 <= 9/n + 3 < 3.1 at n=500.
MU4_WN_UPPER = 3.1


@pytest.mark.parametrize("family", FAMILIES)
def test_terminal_variance(family):
    """Donsker: E[W^(n)(1)^2] = 1 exactly; empirical variance within 5 sigma.

    Var(sample_var_M) <= (mu4_W - 1)/M with mu4_W <= 3.1 at n=500 for all families.
    """
    rng = np.random.default_rng(17 + FAMILIES.index(family))
    paths = rescaled_walk(N_STEPS, N_PATHS, increment=family, rng=rng)
    w = terminal(paths)
    emp_var = float(np.var(w, ddof=1))
    sigma = np.sqrt((MU4_WN_UPPER - 1.0) / N_PATHS)
    assert abs(emp_var - 1.0) < 5.0 * sigma, f"{family}: |{emp_var} - 1| vs 5*{sigma}"


def test_terminal_fourth_moment_gaussian():
    """For Gaussian increments, W^(n)(1) ~ N(0,1) exactly, so E[W^4] = 3.

    Var((1/M) sum W^4) = Var(W^4)/M = 96/M for N(0,1). 5 sigma band is small.
    """
    rng = np.random.default_rng(101)
    paths = rescaled_walk(N_STEPS, N_PATHS, increment="gaussian", rng=rng)
    w = terminal(paths)
    m4 = float(np.mean(w ** 4))
    sigma = np.sqrt(96.0 / N_PATHS)
    assert abs(m4 - 3.0) < 5.0 * sigma


def test_occupation_time_mean_above_zero():
    """Arcsine law for BM occupation time above 0: mean is 1/2.

    Arcsine has variance 1/8, so std of empirical mean <= sqrt(1/(8 M)).
    """
    rng = np.random.default_rng(202)
    paths = rescaled_walk(N_STEPS, N_PATHS, increment="gaussian", rng=rng)
    occ = occupation_time(paths, level=0.0)
    mean = float(np.mean(occ))
    sigma = np.sqrt(1.0 / (8.0 * N_PATHS))
    assert abs(mean - 0.5) < 5.0 * sigma


def test_quadratic_variation():
    """Q_n = sum (Delta W)^2 has E = 1 exactly; concentrates at rate ~ sqrt(2/n).

    For Gaussian increments, Var(Q_n) = 2/n, so the sample mean has std
    sqrt(2/(n M)). We also check that Var(Q_n) matches 2/n within its own
    5 sigma band (Var of sample-variance <= (mu4_Q - Var(Q)^2)/M).
    """
    rng = np.random.default_rng(303)
    paths = rescaled_walk(N_STEPS, N_PATHS, increment="gaussian", rng=rng)
    q = quadratic_variation(paths)
    mean_q = float(np.mean(q))
    var_q = float(np.var(q, ddof=1))
    # Mean of Q_n is 1; Var of its sample mean = 2/(n * M).
    sigma_mean = np.sqrt(2.0 / (N_STEPS * N_PATHS))
    assert abs(mean_q - 1.0) < 5.0 * sigma_mean
    # Sample-variance of Q_n should be close to 2/n.
    # Very loose upper bound on Var(sample_var): 8 * Var(Q_n)^2 / M = 8 * (2/n)^2 / M.
    sigma_var = np.sqrt(8.0 * (2.0 / N_STEPS) ** 2 / N_PATHS)
    assert abs(var_q - 2.0 / N_STEPS) < 5.0 * sigma_var


def test_invariance_across_families():
    """Donsker through moments: m_2 = 1 and m_4 = 3 regardless of family.

    Each family's m_k is within its own 5 sigma band of the Gaussian limit.
    """
    rng = np.random.default_rng(404)
    m2_bound = np.sqrt((MU4_WN_UPPER - 1.0) / N_PATHS)
    # Var of sample mean of W^4 <= Var(W^4)/M = (mu8 - mu4^2)/M.
    # For Gaussian, mu8 = 105, mu4 = 3, so numerator <= 96. For non-Gaussian at
    # n=500, mu8 differs but is bounded by ~120 in practice; use 150 as a
    # conservative cap.
    m4_bound = np.sqrt(150.0 / N_PATHS)
    for family in FAMILIES:
        paths = rescaled_walk(N_STEPS, N_PATHS, increment=family, rng=rng)
        w = terminal(paths)
        m2 = float(np.mean(w ** 2))
        m4 = float(np.mean(w ** 4))
        assert abs(m2 - 1.0) < 5.0 * m2_bound, f"{family} m2={m2}"
        assert abs(m4 - 3.0) < 5.0 * m4_bound, f"{family} m4={m4}"
