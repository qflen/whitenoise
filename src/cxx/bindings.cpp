#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/complex.h>

#include "she_step.hpp"
#include "structure_function.hpp"

namespace py = pybind11;

static double add(double a, double b) { return a + b; }

PYBIND11_MODULE(_native, m) {
    m.doc() = "white-noise-atlas native core (pybind11)";
    m.def("add", &add, "Build-sanity add function.");
    m.def("she_step_1d", &wna::she_step_1d,
          py::arg("u_hat"), py::arg("k2"), py::arg("dt"), py::arg("sigma"), py::arg("eta"),
          "In-place exponential-Euler step for 1D SHE (per-mode OU update).");
    m.def("she_step_2d", &wna::she_step_2d,
          py::arg("u_hat"), py::arg("k2"), py::arg("dt"), py::arg("sigma"),
          py::arg("eta"), py::arg("mask"),
          "In-place exponential-Euler step for 2D SHE with UV mask.");
    m.def("structure_function_2", &wna::structure_function_2,
          py::arg("u"), py::arg("hs"),
          "Spatial second-order structure function accumulator over realizations.");
    m.def("has_openmp", []() {
#ifdef _OPENMP
        return true;
#else
        return false;
#endif
    });
}
