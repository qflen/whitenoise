# white-noise-atlas

From Donsker's invariance principle to the stochastic heat equation, in
four movements, with a C++ native core for the hot kernels.

![Stochastic heat equation in 2D with mollified forcing](gallery/she_2d.gif)

*One realisation of the 2D SHE with mollifier cutoff K = N/2 on a 128x128
torus, rendered through the raw matplotlib RdBu LUT so that subrectangle
GIF encoding actually saves bytes.*

## What's inside

A Python package with a thin pybind11 + OpenMP native layer. Four movements,
each backed by tests that check analytic targets within a 5-sigma Monte
Carlo band, not by "matches the previous run".

- **Movement 1 -- Donsker's invariance principle.** Rescaled random walks
  from four step families (Gaussian, Rademacher, Uniform, centred
  exponential) converge in law to Brownian motion. We verify terminal
  variance, kurtosis, arcsine occupation time, and quadratic variation.
- **Movement 2 -- White noise on the torus.** Grid and spectral samplers,
  Hermitian symmetry, and the Wiener isometry pairing `<W, f>` against a
  panel of smooth test functions.
- **Movement 3 -- The stochastic heat equation.** Exponential-Euler in
  Fourier space (exact flow of each mode as an OU process), stationary
  variance, and 2D with an explicit mollifier cutoff.
- **Movement 4 -- Regularity and the round-trip to BM.** Spatial and
  temporal structure functions against their closed-form truncated
  expressions. The stationary 1D SHE solution has BM-like spatial
  increments `E[(u(x) - u(0))^2] ~ |x|/2` at small `x`.

## Quick start

```bash
pip install -e ".[dev]"         # builds the C++ core (needs libomp on macOS)
pytest                          # 35 tests, all deterministic, ~2 min
white-noise-atlas all           # regenerates everything in gallery/
```

The package exposes a CLI with per-movement subcommands
(`donsker`, `white-noise`, `she-1d`, `she-2d`, `regularity`, `benchmark`,
and `all`). Each delegates to the corresponding `examples/NN_*.py` script.

## Gallery

| | |
|---|---|
| Donsker overlay | ![Donsker overlay](gallery/donsker_overlay.png) |
| White noise covariance | ![White noise covariance](gallery/white_noise_covariance.png) |
| 1D SHE space-time | ![1D SHE space-time](gallery/she_1d_spacetime.png) |
| Spectrum decay | ![Spectrum decay](gallery/spectrum_decay.png) |
| Structure function | ![Structure function](gallery/structure_function.png) |
| Round-trip to BM | ![Round-trip to BM](gallery/round_trip_bm.png) |
| Benchmark | ![Benchmark](gallery/benchmark.png) |

## Numerical recipes

- **Hermitian spectrum (R2).** For a real field sampled in frequency, the
  unique independent components are the self-conjugate modes (`k = 0` and,
  in even `N`, `k = N/2`) plus the upper half of each axis. The 2D sampler
  traverses in a canonical order so that a fixed seed produces
  bitwise-identical output across runs and platforms.

- **Exact exponential-Euler flow (R4).** Each Fourier mode of the SHE is an
  OU process with drift `-|k|^2` and diffusivity `sigma^2`. The update

  ```
  u_hat_k(t + dt) = exp(-|k|^2 dt) * u_hat_k(t) + s_k * eta_k
  ```

  with `s_k = sigma * sqrt( -expm1(-2 |k|^2 dt) / (2 |k|^2) )` is the
  *exact* solution of the OU SDE over `[t, t+dt]`. The `expm1` form is
  numerically stable for small `|k|^2 dt`.

- **Stationary variance (R5).** In 1D with cutoff `K`, the pointwise
  variance of the stationary solution is `(sigma^2 / (2 pi)) sum_{k=1}^K 1/k^2`.
  Starting from a sample of that distribution, the scheme preserves it
  exactly (any `dt`), and both `test_stationary_variance_1d` and
  `test_exponential_euler_preserves_stationary_1d` verify this to within
  a 5-sigma Monte Carlo band.

- **Structure functions (R6).** Spatial and temporal increments of the
  stationary 1D SHE satisfy

  ```
  S_2(h) = (sigma^2 / pi) sum_{k=1}^K (1 - cos(k h)) / k^2
  T_2(tau) = (sigma^2 / pi) sum_{k=1}^K (1 - exp(-k^2 tau)) / k^2
  ```

  With `K = N/2 = 64` these are accurate small-`h` to `S_2(h) ~ h/2` and
  small-`tau` to `T_2(tau) ~ sqrt(tau) sigma^2 / sqrt(pi)`; the
  corresponding tests compare the empirical values at a panel of lags.

- **Round-trip to BM (R7).** A *Holder-1/2 in space* field has
  `E[(u(x) - u(0))^2] ~ const * |x|` at small `x`, which is the BM
  signature. We test this on `u` itself rather than on its spatial
  primitive (see `DECISIONS.md` for why the spec's integral-based
  formulation does not work out analytically).

## Performance

Measured on an M-series Mac (see `gallery/benchmark.json` for the raw
numbers). Per-call wall time, median over 7 runs after a warm-up.

- **2D SHE step** (`_native.she_step_2d`): 1.8x at `N=64`, 4.3x at `N=128`,
  8.1x at `N=256` vs the NumPy fallback. This is where OpenMP buys real
  throughput.
- **Structure function accumulator** (`_native.structure_function_2`):
  ~3.8x across `N=64..256` with `M=2000` rows.
- **1D SHE step** (`_native.she_step_1d`): at `N=128..512` the NumPy
  vectorised path is *faster* than the C++ kernel (0.30x..0.48x).
  Per-call overhead (GIL release, pybind11 dispatch, OpenMP team spawn)
  dominates when the kernel is ~10 microseconds. We report the numbers
  honestly; the 1D Python path is the recommended default for small `N`.

## Layout

```
src/white_noise_atlas/
    __init__.py         # NATIVE flag and native/fallback dispatch
    _numerics.py        # Hermitian samplers, mode grids, k^2 tables
    _native_fallback.py # Pure-NumPy mirrors of the C++ kernels
    donsker.py          # Movement 1: rescaled walks and functionals
    white_noise.py      # Movement 2: grid/spectral samplers, mollifier
    she.py              # Movement 3: 1D and 2D SHE solvers
    regularity.py       # Movement 4: structure functions, round-trip
    viz.py              # matplotlib helpers (styling and colour LUTs)
    cli.py              # argparse entry point
src/cxx/
    bindings.cpp
    she_step.cpp        # 1D/2D exp-Euler (OpenMP parallel over modes)
    structure_function.cpp
examples/               # six scripts, one per gallery figure
tests/                  # 35 deterministic tests with analytic 5-sigma bands
gallery/                # generated PNGs, the hero GIF, and benchmark.json
```

## Development

```bash
ruff check .            # lint
pytest -x               # fail fast
pytest -k parity        # just C++/Python bit-exact parity (1e-10 tol)
```

CI runs on Python 3.11 and 3.12 (see `.github/workflows/ci.yml`); local
development used 3.14 because that was the only interpreter available
on the build machine. All test tolerances are analytic.

## License

MIT
