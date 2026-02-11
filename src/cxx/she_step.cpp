#include "she_step.hpp"

#include <cmath>
#include <stdexcept>
#include <string>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace wna {

void she_step_1d(
    py::array_t<cdouble, py::array::c_style | py::array::forcecast> u_hat,
    py::array_t<double,  py::array::c_style | py::array::forcecast> k2,
    double dt, double sigma,
    py::array_t<cdouble, py::array::c_style | py::array::forcecast> eta)
{
    if (u_hat.ndim() != 1 || k2.ndim() != 1 || eta.ndim() != 1) {
        throw std::invalid_argument("she_step_1d: u_hat, k2, eta must be 1-D arrays");
    }
    const auto N = u_hat.shape(0);
    if (k2.shape(0) != N || eta.shape(0) != N) {
        throw std::invalid_argument("she_step_1d: shape mismatch between u_hat, k2, eta");
    }

    cdouble* u = u_hat.mutable_data();
    const double* k2p = k2.data();
    const cdouble* ep = eta.data();

    {
        py::gil_scoped_release release;
        const double sqrt_dt = std::sqrt(dt);
#ifdef _OPENMP
        #pragma omp parallel for schedule(static)
#endif
        for (py::ssize_t i = 0; i < N; ++i) {
            const double kk = k2p[i];
            if (kk == 0.0) {
                // OU degenerate limit: Brownian increment.
                u[i] += cdouble(sigma * sqrt_dt * ep[i].real(), 0.0);
            } else {
                const double a = std::exp(-kk * dt);
                // Use numerically stable form: 1 - exp(-2 kk dt) = -expm1(-2 kk dt)
                const double one_minus_a2 = -std::expm1(-2.0 * kk * dt);
                const double s = sigma * std::sqrt(one_minus_a2 / (2.0 * kk));
                u[i] = a * u[i] + s * ep[i];
            }
        }
    }
}

void she_step_2d(
    py::array_t<cdouble, py::array::c_style | py::array::forcecast> u_hat,
    py::array_t<double,  py::array::c_style | py::array::forcecast> k2,
    double dt, double sigma,
    py::array_t<cdouble, py::array::c_style | py::array::forcecast> eta,
    py::array_t<uint8_t, py::array::c_style | py::array::forcecast> mask)
{
    if (u_hat.ndim() != 2 || k2.ndim() != 2 || eta.ndim() != 2 || mask.ndim() != 2) {
        throw std::invalid_argument("she_step_2d: all arrays must be 2-D");
    }
    const auto N0 = u_hat.shape(0);
    const auto N1 = u_hat.shape(1);
    if (k2.shape(0) != N0 || k2.shape(1) != N1 ||
        eta.shape(0) != N0 || eta.shape(1) != N1 ||
        mask.shape(0) != N0 || mask.shape(1) != N1) {
        throw std::invalid_argument("she_step_2d: shape mismatch across arrays");
    }

    cdouble* u = u_hat.mutable_data();
    const double* k2p = k2.data();
    const cdouble* ep = eta.data();
    const uint8_t* mp = mask.data();

    const py::ssize_t total = N0 * N1;
    {
        py::gil_scoped_release release;
        const double sqrt_dt = std::sqrt(dt);
#ifdef _OPENMP
        #pragma omp parallel for schedule(static)
#endif
        for (py::ssize_t i = 0; i < total; ++i) {
            const double kk = k2p[i];
            const cdouble e_i = (mp[i] ? ep[i] : cdouble(0.0, 0.0));
            if (kk == 0.0) {
                u[i] += cdouble(sigma * sqrt_dt * e_i.real(), 0.0);
            } else {
                const double a = std::exp(-kk * dt);
                const double one_minus_a2 = -std::expm1(-2.0 * kk * dt);
                const double s = sigma * std::sqrt(one_minus_a2 / (2.0 * kk));
                u[i] = a * u[i] + s * e_i;
            }
        }
    }
}

} // namespace wna
