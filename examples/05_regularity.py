"""Structure functions of the 1D SHE and the "round trip" to BM-like increments.

Produces:
  gallery/structure_function.png -- empirical S_2(h), T_2(tau) against closed form.
  gallery/round_trip_bm.png      -- stationary u(.), its spatial integral v(x),
                                    and the ratio S_2(x)/x showing the BM-like
                                    slope of u's increments.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from white_noise_atlas.regularity import (
    analytic_structure_function_space,
    analytic_structure_function_time,
    spatial_integral,
    structure_function_space,
    structure_function_time,
)
from white_noise_atlas.she import (
    SHE1D,
    _hat_to_real_1d,
    sample_stationary_1d,
)


def _stationary_fields(M: int, N: int, rng: np.random.Generator) -> np.ndarray:
    out = np.empty((M, N), dtype=np.float64)
    for i in range(M):
        u0_hat = sample_stationary_1d(N, rng, sigma=1.0)
        out[i] = _hat_to_real_1d(u0_hat).real
    return out


def run(out_struct: Path, out_round: Path, seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    N = 128
    K = N // 2
    M_space = 3_000
    M_time = 400
    dt = 0.002
    max_tau = 80

    # Spatial structure function.
    u = _stationary_fields(M_space, N, rng)
    h_indices = np.arange(1, N // 2, 2, dtype=np.int64)
    xs = 2.0 * np.pi * h_indices / N
    emp_s = structure_function_space(u, h_indices)
    analytic_s = analytic_structure_function_space(xs, K, sigma=1.0)

    # Temporal structure function: average across independent trajectories.
    solver = SHE1D(N)
    tau_indices = np.array([1, 2, 3, 5, 8, 12, 20, 30, 50, 80], dtype=np.int64)
    taus = tau_indices * dt
    emp_t = np.zeros(tau_indices.shape[0])
    for _ in range(M_time):
        u0_hat = sample_stationary_1d(N, rng, sigma=1.0)
        res = solver.solve(u0_hat, T=max_tau * dt, dt=dt, sigma=1.0, rng=rng, store_every=1)
        u_tr = res.trajectory - res.trajectory.mean(axis=1, keepdims=True)
        for i, tau_idx in enumerate(tau_indices):
            d = u_tr[int(tau_idx)] - u_tr[0]
            emp_t[i] += float(np.mean(d * d))
    emp_t /= M_time
    analytic_t = analytic_structure_function_time(taus, K, sigma=1.0)
    _ = structure_function_time  # helper also used in tests

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))

    axes[0].loglog(xs, analytic_s, color="firebrick", lw=1.6, label=r"$S_2^{(K)}(h)$ truncated")
    axes[0].loglog(xs, emp_s, "o", ms=3, color="steelblue", alpha=0.85, label="empirical")
    axes[0].loglog(xs, xs / 2.0, color="k", ls=":", lw=0.9, label=r"$|h|/2$ (leading order)")
    axes[0].set_xlabel("$h$")
    axes[0].set_ylabel(r"$S_2(h)$")
    axes[0].set_title(r"Spatial structure function ($\alpha = 1/2$)")
    axes[0].legend(fontsize=9)
    axes[0].grid(True, which="both", alpha=0.3)

    axes[1].loglog(taus, analytic_t, color="firebrick", lw=1.6, label=r"$T_2^{(K)}(\tau)$ truncated")
    axes[1].loglog(taus, emp_t, "o", ms=4, color="steelblue", alpha=0.85, label="empirical")
    axes[1].loglog(taus, 0.33 * np.sqrt(taus), color="k", ls=":", lw=0.9, label=r"$\propto \sqrt{\tau}$")
    axes[1].set_xlabel(r"$\tau$")
    axes[1].set_ylabel(r"$T_2(\tau)$")
    axes[1].set_title(r"Temporal structure function ($\alpha = 1/4$)")
    axes[1].legend(fontsize=9)
    axes[1].grid(True, which="both", alpha=0.3)

    fig.suptitle("SHE regularity: truncated closed forms meet the empirical moments")
    fig.tight_layout()
    out_struct.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_struct, dpi=150)
    plt.close(fig)

    # Round-trip figure: a single stationary field, its integral, and the
    # BM-slope diagnostic S_2(x) / x across x.
    rng2 = np.random.default_rng(seed + 1)
    u0_hat = sample_stationary_1d(N, rng2, sigma=1.0)
    u_single = _hat_to_real_1d(u0_hat).real
    v_single = spatial_integral(u_single)
    x_grid = np.concatenate([2.0 * np.pi * np.arange(N) / N, [2.0 * np.pi]])
    u_ext = np.concatenate([u_single, [u_single[0]]])

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.2))

    axes[0].plot(x_grid, u_ext, color="steelblue", lw=0.9)
    axes[0].axhline(0, color="k", lw=0.3)
    axes[0].set_title(r"Stationary $u(x)$ -- Holder 1/2")
    axes[0].set_xlabel("$x$")
    axes[0].set_ylabel("$u(x)$")

    axes[1].plot(x_grid[:-1], v_single, color="firebrick", lw=1.1)
    axes[1].axhline(0, color="k", lw=0.3)
    axes[1].set_title(r"$v(x) = \int_0^x u(y)\, dy$")
    axes[1].set_xlabel("$x$")
    axes[1].set_ylabel("$v(x)$")

    # BM-like slope diagnostic: S_2(x) / x (should be ~ sigma^2 / 2 for small x).
    ratio = emp_s / xs
    analytic_ratio = analytic_s / xs
    axes[2].plot(xs, ratio, "o-", ms=3, color="steelblue", label="empirical")
    axes[2].plot(xs, analytic_ratio, color="firebrick", lw=1.3, ls="--", label="truncated closed form")
    axes[2].axhline(0.5, color="k", lw=0.6, ls=":", label=r"$\sigma^2/2 = 1/2$")
    axes[2].set_ylim(0.0, 0.8)
    axes[2].set_xlabel("$x$")
    axes[2].set_ylabel(r"$\mathbb{E}[(u(x) - u(0))^2] / x$")
    axes[2].set_title("BM-slope of spatial increments of $u$")
    axes[2].legend(fontsize=9, loc="lower left")

    fig.suptitle("Round trip: the stationary 1D SHE has BM-like spatial increments")
    fig.tight_layout()
    out_round.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_round, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--structure", type=Path, default=Path("gallery/structure_function.png")
    )
    parser.add_argument(
        "--roundtrip", type=Path, default=Path("gallery/round_trip_bm.png")
    )
    args = parser.parse_args()
    run(args.structure, args.roundtrip, seed=args.seed)
    print(f"wrote {args.structure}")
    print(f"wrote {args.roundtrip}")
