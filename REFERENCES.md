# References

A short annotated bibliography covering the probability, analysis, and
numerical background for this repository. Page numbers are given where the
result used in the code is stated most directly.

## Probability and weak convergence

- **P. Billingsley, *Convergence of Probability Measures* (2nd ed., Wiley,
  1999).** Standard reference for Donsker's invariance principle
  (Theorem 8.2, p. 90). We use the usual scaling `S_{[nt]}/sqrt(n)` for
  step families of unit variance and match its moments in
  `tests/test_donsker.py`.

- **R. Durrett, *Probability: Theory and Examples* (5th ed., Cambridge,
  2019), chapters 7-8.** For arcsine-law identities on occupation times
  (used in the Donsker tests) and for a clean treatment of quadratic
  variation of Brownian motion.

## White noise, Wiener integrals, and stochastic PDEs

- **D. Khoshnevisan, *Analysis of Stochastic Partial Differential Equations*
  (CBMS Regional Conference Series, AMS, 2014).** The roadmap for Chapter 1
  (white noise, Wiener isometry) and the regularity of the linear heat
  equation driven by white noise in 1D (Hölder-1/2 in space, 1/4 in
  time). Our analytic structure-function formulas in
  `src/white_noise_atlas/regularity.py` follow Proposition 3.3 there.

- **J. B. Walsh, *An introduction to stochastic partial differential
  equations*, in *École d'été de Probabilités de Saint-Flour XIV*
  (Springer, 1986), Lecture Notes in Math. 1180, 265-439.** The foundational
  treatment of space-time white noise as a martingale measure and of mild
  solutions. We use the mild-solution formula to justify the exact flow
  of each Fourier mode (an OU process with drift `-k^2` and diffusivity
  `sigma^2`).

- **G. Da Prato and J. Zabczyk, *Stochastic Equations in Infinite
  Dimensions* (2nd ed., Cambridge, 2014), chapters 5-6.** The infinite-
  dimensional OU / mild-solution point of view. Our exponential-Euler
  update `u_hat_k(t + dt) = a_k u_hat_k(t) + s_k eta_k` with
  `a_k = exp(-k^2 dt)` and `s_k = sigma * sqrt(-expm1(-2 k^2 dt) / (2 k^2))`
  is Eq. (5.4) specialised to the heat semigroup.

- **M. Hairer, *An introduction to stochastic PDEs* (lecture notes, 2009,
  arXiv:0907.4178).** The background on distributional solutions in 2D
  (why `mollifier_K=None` in `SHE2D.solve` raises) and a clear explanation
  of the space-time scaling of the SHE.

## Numerical analysis and exponential integrators

- **M. Hochbruck and A. Ostermann, "Exponential integrators", *Acta
  Numerica* **19** (2010), 209-286.** Background on the exponential-Euler
  scheme and why it integrates every Fourier mode exactly when the linear
  part is diagonal in that basis. This is what makes R5 (exact stationary
  variance) achievable at any `dt`.

- **F. W. J. Olver, D. W. Lozier, R. F. Boisvert, C. W. Clark (eds.),
  *NIST Handbook of Mathematical Functions* (Cambridge, 2010).** For the
  numerical stability of `expm1` vs `1 - exp(...)` at small arguments
  (§4.6). We use `-expm1(-2 k^2 dt)` in both the C++ and Python paths.

## Software

- **W. Jakob, J. Rhinelander, D. Moldovan, *pybind11 -- seamless operability
  between C++11 and Python* (2017).** The binding layer used in
  `src/cxx/bindings.cpp`. We rely on `py::array_t<T, c_style | forcecast>`
  for contiguous layout and `py::gil_scoped_release` around OpenMP loops.

- **L. Dagum and R. Menon, "OpenMP: an industry standard API for
  shared-memory programming", *IEEE CSE* **5** (1998), 46-55.** The
  `#pragma omp parallel for` loops in `she_step.cpp` and
  `structure_function.cpp` follow the minimal subset of OpenMP 3.1.

- **C. R. Harris et al., "Array programming with NumPy", *Nature* **585**
  (2020), 357-362.** The Python fallback kernels in
  `_native_fallback.py` are pure NumPy and share a bit-exact formula
  with the C++ path.
