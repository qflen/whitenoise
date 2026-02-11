#include "structure_function.hpp"

#include <stdexcept>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace wna {

py::array_t<double> structure_function_2(
    py::array_t<double,  py::array::c_style | py::array::forcecast> u,
    py::array_t<int64_t, py::array::c_style | py::array::forcecast> hs)
{
    if (u.ndim() != 2) {
        throw std::invalid_argument("structure_function_2: u must be 2-D (M, N)");
    }
    if (hs.ndim() != 1) {
        throw std::invalid_argument("structure_function_2: hs must be 1-D");
    }
    const py::ssize_t M = u.shape(0);
    const py::ssize_t N = u.shape(1);
    const py::ssize_t H = hs.shape(0);

    const double* up = u.data();
    const int64_t* hp = hs.data();

    for (py::ssize_t i = 0; i < H; ++i) {
        if (hp[i] < 0 || hp[i] >= N) {
            throw std::invalid_argument("structure_function_2: hs entries must be in [0, N)");
        }
    }

    py::array_t<double> out(H);
    double* op = out.mutable_data();

    {
        py::gil_scoped_release release;
        const double denom = static_cast<double>(M) * static_cast<double>(N);

#ifdef _OPENMP
        #pragma omp parallel for schedule(static)
#endif
        for (py::ssize_t i = 0; i < H; ++i) {
            const int64_t h = hp[i];
            double acc = 0.0;
            for (py::ssize_t m = 0; m < M; ++m) {
                const double* row = up + m * N;
                for (py::ssize_t j = 0; j < N; ++j) {
                    const py::ssize_t jh = (j + h) % N;
                    const double d = row[jh] - row[j];
                    acc += d * d;
                }
            }
            op[i] = acc / denom;
        }
    }
    return out;
}

} // namespace wna
