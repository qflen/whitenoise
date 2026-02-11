#pragma once

#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>

namespace wna {

namespace py = pybind11;

// Second-order spatial structure function accumulator.
// u:  float64[M, N]  (M realizations, each on N-periodic grid)
// hs: int64[H]        (non-negative lag indices, each in [0, N-1])
// Returns float64[H] with
//   S[h_idx] = mean over (m, j) of (u[m, (j + h) mod N] - u[m, j])^2
py::array_t<double> structure_function_2(
    py::array_t<double,  py::array::c_style | py::array::forcecast> u,
    py::array_t<int64_t, py::array::c_style | py::array::forcecast> hs);

} // namespace wna
