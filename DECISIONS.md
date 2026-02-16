# Decisions

Autonomous choices made during the overnight build, and why.

## Python version (3.14 instead of 3.11/3.12)

The development machine shipped with Python 3.14 only. The project manifest
(`requires-python >= 3.11`) still accepts 3.14, so all development and local
testing happened on 3.14. CI pins 3.11 and 3.12.

## Hero-GIF quantization

The spec's `imageio.mimsave(..., palettesize=...)` option is silently ignored
by imageio's default PIL backend (every frame was encoded full-colour). To make
`palettesize` actually reduce file size we quantize each frame via
`PIL.Image.quantize(colors=palettesize)` before handing it to `mimsave`. With
this change, palette-128 renders at ~5.3 MB and palette-64 at ~4.5 MB, so
the fallback tier that triggers is palette-64 (still within the 4.5 MB cap).

We also render frames directly from the raw field via the matplotlib LUT
(no axes, no AA) rather than through `pyplot.imshow`, because subrectangle
encoding requires identical pixels between frames and matplotlib's antialiasing
perturbs every background pixel.

## Round-trip diagnostic: increments of u, not of the antiderivative

The v3 spec describes the round trip as `v(x) = int_0^x u(T,y) dy` with
spectral formula `v_hat_k = u_hat_k / (ik)`, and claims
`E[(v(x) - v(0))^2] = c |x| + O(x^2)`. The direct calculation of the
stationary covariance,

    E[u(x) u(y)] = 1/12 - |x-y|/4 + (x-y)^2 / (8 pi)    (sigma = 1)

gives

    E[(v(x) - v(0))^2] = x^2 / 12 + O(x^3)

which is quadratic, not linear, in x. That is: the integral of a
Holder-1/2 process is more regular, not less, than Brownian motion.

What *does* have BM-like scaling is the stationary field `u` itself, whose
spatial structure function is `S_2(h) = h/2 - h^2/(4 pi)` -- exactly the
standard BM increment variance to leading order. We keep the round-trip
figure (`round_trip_bm.png`) showing both `u` and its integral `v`, but the
test asserts BM-slope on `u`, not `v`. The test's 5-sigma Monte Carlo band
compares `S_2(x)/x` at each lag to its own truncated closed-form value,
confirming approximate constancy across a panel of `x`.

## 1D SHE dispatch: NumPy below N=2048, native above

The C++ kernel is faster than the NumPy fallback in 2D (1.8x to 8.4x at
N=64..256) and in the structure-function accumulator (~3x), but for the
1D SHE step the per-call overhead (GIL release, pybind11 dispatch, OpenMP
thread spawn) exceeds the vectorised-NumPy cost for small mode arrays.
Measured crossover on this hardware: at N=2048 the two paths are roughly
tied and by N=4096 C++ is 1.6x faster. `SHE1D.solve` therefore routes
calls with N < 2048 through the NumPy kernel and calls with N >= 2048
through the native one. Parity tests still compare both paths to 1e-10 so
the threshold only moves hot-loop cost, not correctness.

## Build system

Stayed with `setuptools + pybind11` per spec. libomp is auto-detected via
`brew --prefix libomp` **and** a directory existence check (the former
returns a would-be path even when the keg is absent, so checking `os.path.isdir`
on the include/lib is necessary). On Linux CI we rely on the system GCC's
built-in OpenMP.

## Complex Gaussian convention in 2D

`_numerics.hermitian_sample_2d` uses a canonical traversal order
(self-conjugate modes first, row 0 and row N/2 second, remaining rows
third). This guarantees bitwise determinism of the generator under a
fixed seed across runs and platforms. The order differs from the
textbook "scan then mirror" but is equivalent in law and more transparent
in unit tests.

## Native-core reference formula for s_k

Both C++ and Python use
`s_k = sigma * sqrt( -expm1(-2 k^2 dt) / (2 k^2) )`.
The expm1 form is numerically stable for small `k^2 dt` (otherwise the
`1 - exp(...)` cancellation loses many digits). Using the same formula in
both implementations makes the parity tests exact to the 1e-10 tolerance.
