"""Python-fallback vs C++ native core benchmark.

Times the three hot kernels for a panel of sizes and writes
gallery/benchmark.png and gallery/benchmark.json.

We explicitly import both `_native` (C++) and `_native_fallback` (NumPy) and
time them on the same pre-sampled inputs.  Numbers are reported as median
wall-clock per call across `reps` runs after a warm-up pass.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from white_noise_atlas import NATIVE, _native, _native_fallback
from white_noise_atlas._numerics import (
    hermitian_sample_1d,
    hermitian_sample_2d,
    k2_1d,
    k2_2d,
    mode_grid_2d,
)


def _time(fn, reps: int = 7, warm_up: int = 1) -> float:
    """Return the median wall-clock time of ``fn`` over ``reps`` runs."""
    for _ in range(warm_up):
        fn()
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    return float(np.median(ts))


def bench_she_1d(N: int, rng: np.random.Generator) -> dict[str, float]:
    k2 = k2_1d(N)
    eta = hermitian_sample_1d(N, rng)
    u_cpp = np.zeros(N, dtype=np.complex128)
    u_py = np.zeros(N, dtype=np.complex128)
    dt, sigma = 0.001, 1.0
    t_cpp = _time(lambda: _native.she_step_1d(u_cpp, k2, dt, sigma, eta))
    t_py = _time(lambda: _native_fallback.she_step_1d(u_py, k2, dt, sigma, eta))
    return {"cpp_s": t_cpp, "py_s": t_py, "speedup": t_py / max(t_cpp, 1e-12)}


def bench_she_2d(N: int, K: int, rng: np.random.Generator) -> dict[str, float]:
    k2 = k2_2d(N)
    eta = hermitian_sample_2d(N, rng)
    kx, ky = mode_grid_2d(N)
    mask = ((np.abs(kx) <= K) & (np.abs(ky) <= K)).astype(np.uint8)
    u_cpp = np.zeros((N, N), dtype=np.complex128)
    u_py = np.zeros((N, N), dtype=np.complex128)
    dt, sigma = 0.001, 1.0
    t_cpp = _time(lambda: _native.she_step_2d(u_cpp, k2, dt, sigma, eta, mask))
    t_py = _time(lambda: _native_fallback.she_step_2d(u_py, k2, dt, sigma, eta, mask))
    return {"cpp_s": t_cpp, "py_s": t_py, "speedup": t_py / max(t_cpp, 1e-12)}


def bench_structure_function(M: int, N: int, rng: np.random.Generator) -> dict[str, float]:
    u = rng.standard_normal((M, N))
    hs = np.arange(1, 17, dtype=np.int64)
    t_cpp = _time(lambda: _native.structure_function_2(u, hs))
    t_py = _time(lambda: _native_fallback.structure_function_2(u, hs))
    return {"cpp_s": t_cpp, "py_s": t_py, "speedup": t_py / max(t_cpp, 1e-12)}


def run(out_png: Path, out_json: Path, seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    results: dict[str, object] = {
        "native": NATIVE,
        "she_1d": [],
        "she_2d": [],
        "structure_function": [],
    }

    for N in (128, 256, 512):
        r = bench_she_1d(N, rng)
        r["N"] = N
        results["she_1d"].append(r)  # type: ignore[attr-defined]

    for N in (64, 128, 256):
        K = N // 2
        r = bench_she_2d(N, K, rng)
        r["N"] = N
        r["K"] = K
        results["she_2d"].append(r)  # type: ignore[attr-defined]

    for N in (64, 128, 256):
        r = bench_structure_function(2000, N, rng)
        r["N"] = N
        r["M"] = 2000
        results["structure_function"].append(r)  # type: ignore[attr-defined]

    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)

    # Plot bar chart.
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.2))

    def _bar(ax, rows, title, xlabel):
        ns = [r["N"] for r in rows]
        cpp = [r["cpp_s"] for r in rows]
        py = [r["py_s"] for r in rows]
        x = np.arange(len(ns))
        width = 0.38
        ax.bar(x - width / 2, py, width, color="firebrick", label="Python (_native_fallback)")
        ax.bar(x + width / 2, cpp, width, color="steelblue", label="C++ (_native)")
        for i, (p, c) in enumerate(zip(py, cpp, strict=True)):
            ax.text(i + width / 2, c, f"  {p/c:.1f}x", ha="left", va="center", fontsize=8)
        ax.set_xticks(x)
        ax.set_xticklabels([str(n) for n in ns])
        ax.set_yscale("log")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("per-call wall time (s, log scale)")
        ax.set_title(title)
        ax.legend(fontsize=8, loc="upper left")
        ax.grid(True, which="both", alpha=0.3, axis="y")

    _bar(axes[0], results["she_1d"], "1D SHE step", "$N$")
    _bar(axes[1], results["she_2d"], "2D SHE step", "$N$ (K = N/2)")
    _bar(axes[2], results["structure_function"], "structure_function_2 (M = 2000)", "$N$")

    fig.suptitle("Python fallback vs C++ kernel wall-clock")
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--png", type=Path, default=Path("gallery/benchmark.png"))
    parser.add_argument("--json", type=Path, default=Path("gallery/benchmark.json"))
    args = parser.parse_args()
    run(args.png, args.json, seed=args.seed)
    print(f"wrote {args.png}")
    print(f"wrote {args.json}")
