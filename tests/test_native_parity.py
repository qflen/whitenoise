"""C++ <-> Python parity for the native kernels.

Targets: she_step_1d, she_step_2d (with UV mask), structure_function_2.
All stochastic inputs are pre-sampled from np.random.default_rng(seed) and
passed to both implementations; we assert max |cpp - py| <= 1e-10.

If the native extension failed to load, these tests fail: per spec, CI must
run with NATIVE == True and never silently drop to the fallback.
"""

from __future__ import annotations

import numpy as np
import pytest

from white_noise_atlas import NATIVE, _native_fallback
from white_noise_atlas import _native as _native_module
from white_noise_atlas._numerics import k2_1d, k2_2d, mode_grid_2d

TOL = 1e-10


def _random_spectrum_1d(N: int, rng: np.random.Generator) -> np.ndarray:
    a = rng.standard_normal(N)
    b = rng.standard_normal(N)
    z = (a + 1j * b).astype(np.complex128)
    z[0] = z[0].real
    return z


def _random_spectrum_2d(N: int, rng: np.random.Generator) -> np.ndarray:
    a = rng.standard_normal((N, N))
    b = rng.standard_normal((N, N))
    return (a + 1j * b).astype(np.complex128)


def test_native_present():
    # Per spec: CI must have NATIVE == True. If this fails, the build is broken.
    assert NATIVE, "native extension failed to import"


def test_she_step_1d_single_step():
    """R4: C++ vs Python kernel to 1e-10 on a single step."""
    rng = np.random.default_rng(0)
    N = 64
    k2 = k2_1d(N)
    u_cpp = _random_spectrum_1d(N, rng)
    u_py = u_cpp.copy()
    eta = _random_spectrum_1d(N, rng)
    _native_module.she_step_1d(u_cpp, k2, 0.01, 1.0, eta)
    _native_fallback.she_step_1d(u_py, k2, 0.01, 1.0, eta)
    assert np.max(np.abs(u_cpp - u_py)) < TOL


def test_she_step_1d_many_steps():
    """R4: C++ vs Python kernel to 1e-10 over 100 steps."""
    rng = np.random.default_rng(1)
    N = 64
    k2 = k2_1d(N)
    u_cpp = _random_spectrum_1d(N, rng).copy()
    u_py = u_cpp.copy()
    dt, sigma = 0.005, 1.0
    for _ in range(100):
        eta = _random_spectrum_1d(N, rng)
        _native_module.she_step_1d(u_cpp, k2, dt, sigma, eta)
        _native_fallback.she_step_1d(u_py, k2, dt, sigma, eta.copy())
    assert np.max(np.abs(u_cpp - u_py)) < TOL


def test_she_step_2d_single_step():
    """R4 (2D): single-step parity with K=32 UV cutoff."""
    rng = np.random.default_rng(2)
    N = 64
    K = 32
    kx, ky = mode_grid_2d(N)
    mask = ((np.abs(kx) <= K) & (np.abs(ky) <= K)).astype(np.uint8)
    k2 = k2_2d(N)
    u_cpp = _random_spectrum_2d(N, rng)
    u_py = u_cpp.copy()
    eta = _random_spectrum_2d(N, rng)
    _native_module.she_step_2d(u_cpp, k2, 0.01, 1.0, eta, mask)
    _native_fallback.she_step_2d(u_py, k2, 0.01, 1.0, eta, mask)
    assert np.max(np.abs(u_cpp - u_py)) < TOL


def test_she_step_2d_many_steps():
    """R4 (2D): 50-step parity with K=32 UV cutoff."""
    rng = np.random.default_rng(3)
    N = 64
    K = 32
    kx, ky = mode_grid_2d(N)
    mask = ((np.abs(kx) <= K) & (np.abs(ky) <= K)).astype(np.uint8)
    k2 = k2_2d(N)
    u_cpp = _random_spectrum_2d(N, rng).copy()
    u_py = u_cpp.copy()
    dt, sigma = 0.002, 1.0
    for _ in range(50):
        eta = _random_spectrum_2d(N, rng)
        _native_module.she_step_2d(u_cpp, k2, dt, sigma, eta, mask)
        _native_fallback.she_step_2d(u_py, k2, dt, sigma, eta.copy(), mask)
    assert np.max(np.abs(u_cpp - u_py)) < TOL


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_structure_function_parity(seed):
    """Structure-function accumulator: C++ vs NumPy reference to 1e-10."""
    rng = np.random.default_rng(seed)
    M, N = 200, 64
    u = rng.standard_normal((M, N))
    hs = np.array([0, 1, 2, 5, 10, 17, 31, 63], dtype=np.int64)
    s_cpp = _native_module.structure_function_2(u, hs)
    s_py = _native_fallback.structure_function_2(u, hs)
    assert np.max(np.abs(s_cpp - s_py)) < TOL
