"""1D stochastic heat equation: space-time plot and spectrum decay.

Produces:
  gallery/she_1d_spacetime.png  -- x-t image of u(x, t) from the stationary start.
  gallery/spectrum_decay.png    -- |u_hat_k|^2 vs k^2 vs the analytic 1/(2 k^2) tail.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from white_noise_atlas._numerics import k2_1d
from white_noise_atlas.she import SHE1D, sample_stationary_1d


def run(
    out_spacetime: Path,
    out_spectrum: Path,
    seed: int = 0,
) -> None:
    rng = np.random.default_rng(seed)
    N = 256
    T = 1.0
    dt = 0.002
    sigma = 1.0

    solver = SHE1D(N)
    u0_hat = sample_stationary_1d(N, rng, sigma=sigma)
    res = solver.solve(u0_hat, T=T, dt=dt, sigma=sigma, rng=rng, store_every=2)

    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    u = res.trajectory.copy()
    u -= u.mean(axis=-1, keepdims=True)
    vmax = float(np.quantile(np.abs(u), 0.98))
    im = ax.imshow(
        u,
        aspect="auto",
        origin="lower",
        cmap="RdBu_r",
        vmin=-vmax,
        vmax=vmax,
        extent=(res.x[0], res.x[-1], res.times[0], res.times[-1]),
    )
    ax.set_xlabel("$x$")
    ax.set_ylabel("$t$")
    ax.set_title(fr"1D SHE $\partial_t u = \Delta u + \sigma \dot W$, $N = {N}$, $\sigma = {sigma}$")
    fig.colorbar(im, ax=ax, label="$u(x, t)$")
    fig.tight_layout()
    out_spacetime.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_spacetime, dpi=150)
    plt.close(fig)

    # Spectrum decay: average |u_hat|^2 across snapshots (exclude burn-in? already stationary).
    spectrum = np.mean(np.abs(res.trajectory_hat) ** 2, axis=0)
    k2 = k2_1d(N)
    # Select positive, nonzero wavenumbers 1..K.
    K = N // 2
    ks = np.arange(1, K + 1)
    vals = np.array([spectrum[int(k)] for k in ks])  # np.fft ordering: k-th mode at index k (<= N/2).
    analytic = sigma ** 2 / (2.0 * ks ** 2)
    fig, ax = plt.subplots(figsize=(6.0, 4.6))
    ax.loglog(ks, vals, "o", ms=3, alpha=0.8, label="empirical (stationary avg)")
    ax.loglog(ks, analytic, color="firebrick", lw=1.6, ls="--", label=r"$\sigma^2 / (2 k^2)$")
    ax.set_xlabel("$k$")
    ax.set_ylabel(r"$\mathbb{E}\, |\hat u_k|^2$")
    ax.set_title("Stationary spectrum of 1D SHE")
    ax.legend(fontsize=9)
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    out_spectrum.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_spectrum, dpi=150)
    plt.close(fig)
    _ = k2  # suppress unused


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--spacetime", type=Path, default=Path("gallery/she_1d_spacetime.png"))
    parser.add_argument("--spectrum", type=Path, default=Path("gallery/spectrum_decay.png"))
    args = parser.parse_args()
    run(args.spacetime, args.spectrum, seed=args.seed)
    print(f"wrote {args.spacetime}")
    print(f"wrote {args.spectrum}")
