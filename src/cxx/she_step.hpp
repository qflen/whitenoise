#pragma once

#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <complex>

namespace wna {

namespace py = pybind11;

using cdouble = std::complex<double>;

// In-place exponential-Euler step for 1D SHE.
// u_hat: complex128[N], updated in place
// k2:    float64[N], non-negative squared wavenumbers
// eta:   complex128[N], pre-sampled noise; eta[0] is real-valued (imag == 0)
//
// For k2 == 0: u_hat[k] += sigma * sqrt(dt) * Re(eta[k])
// Otherwise:   a = exp(-k2*dt), s = sigma*sqrt((1 - exp(-2*k2*dt))/(2*k2))
//              u_hat[k] = a*u_hat[k] + s*eta[k]
void she_step_1d(
    py::array_t<cdouble, py::array::c_style | py::array::forcecast> u_hat,
    py::array_t<double,  py::array::c_style | py::array::forcecast> k2,
    double dt, double sigma,
    py::array_t<cdouble, py::array::c_style | py::array::forcecast> eta);

// In-place exponential-Euler step for 2D SHE with UV mask.
// u_hat: complex128[N,N] C-contiguous
// k2:    float64[N,N]
// eta:   complex128[N,N]  (already Hermitian-symmetric; self-conjugate modes real)
// mask:  uint8[N,N] (0 => zero the noise at this mode)
//
// Per-mode update as in 1D; for k2==0 mode the update uses sigma*sqrt(dt)*Re(eta).
void she_step_2d(
    py::array_t<cdouble, py::array::c_style | py::array::forcecast> u_hat,
    py::array_t<double,  py::array::c_style | py::array::forcecast> k2,
    double dt, double sigma,
    py::array_t<cdouble, py::array::c_style | py::array::forcecast> eta,
    py::array_t<uint8_t, py::array::c_style | py::array::forcecast> mask);

} // namespace wna
