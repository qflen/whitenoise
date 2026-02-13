"""White noise covariance on the torus: mollified realization + Wiener isometry.

Produces gallery/white_noise_covariance.png with three panels:
  (left)   a single realization of band-limited white noise on [0, 2 pi).
  (middle) Monte Carlo estimate of the two-point function
             C_K(x) = E[xi^K(0) xi^K(x)]
           against its closed form on the mollified torus.
  (right)  the Wiener-isometry scatter: empirical <xi, f>^2 versus ||f||^2
           on a panel of smooth test functions; the identity line is
           superimposed.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from white_noise_atlas.white_noise import WhiteNoise1D, mollify_spectral_1d, pair


def _analytic_mollified_covariance(x: np.ndarray, K: int) -> np.ndarray:
    """C_K(x) = (1/(2 pi)) sum_{|k| <= K} cos(k x)  = (1/(2 pi)) * D_K(x).

    This is the Dirichlet-kernel covariance of the UV-mollified white noise.
    """
    k = np.arange(1, K + 1)
    return (1.0 / (2.0 * np.pi)) * (1.0 + 2.0 * np.sum(np.cos(k[None, :] * x[:, None]), axis=1))


def run(out_path: Path, seed: int = 0) -> Path:
    rng = np.random.default_rng(seed)
    N = 512
    K = 32
    wn = WhiteNoise1D(N)
    h = wn.cell_width()
    x = wn.grid()

    # Single realization of mollified white noise.
    xi_raw = wn.sample(rng)
    xi_K = mollify_spectral_1d(xi_raw, K)

    # Monte Carlo estimate of C_K via the translation operator.
    M = 4000
    cov = np.zeros(N)
    for _ in range(M):
        xi = mollify_spectral_1d(wn.sample(rng), K)
        cov += xi[0] * xi  # product with the fixed base point
    cov /= M

    analytic = _analytic_mollified_covariance(x, K)

    # Wiener-isometry scatter: pair^2 vs ||f||^2 for smooth f.
    n_funcs = 40
    fs = np.empty((n_funcs, N))
    norms = np.empty(n_funcs)
    rng_basis = np.random.default_rng(seed + 1)
    for i in range(n_funcs):
        amps = rng_basis.standard_normal(6) / (np.arange(1, 7) ** 1.2)
        phases = rng_basis.uniform(0, 2 * np.pi, 6)
        freqs = np.arange(1, 7)
        fs[i] = np.sum(
            amps[:, None] * np.cos(freqs[:, None] * x[None, :] + phases[:, None]), axis=0
        )
        norms[i] = np.sqrt(h * np.sum(fs[i] ** 2))

    M_iso = 3000
    rng_iso = np.random.default_rng(seed + 2)
    empirical = np.zeros(n_funcs)
    for _ in range(M_iso):
        xi = wn.sample(rng_iso)
        ps = np.array([pair(xi, fs[i], h) for i in range(n_funcs)])
        empirical += ps * ps
    empirical /= M_iso

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))

    axes[0].plot(x, xi_K, color="steelblue", lw=0.9)
    axes[0].set_title(fr"$\xi^{{(K)}}$ on $[0, 2\pi)$, $N = {N}$, $K = {K}$")
    axes[0].set_xlabel("$x$")
    axes[0].set_ylabel(r"$\xi^{(K)}(x)$")
    axes[0].axhline(0.0, color="k", lw=0.3)

    # Plot on a centred interval for readability.
    x_shift = np.concatenate([x[N // 2:] - 2 * np.pi, x[: N // 2]])
    cov_shift = np.concatenate([cov[N // 2:], cov[: N // 2]])
    analytic_shift = np.concatenate([analytic[N // 2:], analytic[: N // 2]])
    axes[1].plot(x_shift, cov_shift, color="steelblue", lw=1.2, label="empirical")
    axes[1].plot(x_shift, analytic_shift, color="firebrick", lw=1.4, ls="--", label="Dirichlet kernel")
    axes[1].set_title(fr"Two-point function $C_K(x)$, $K = {K}$")
    axes[1].set_xlabel("$x$")
    axes[1].legend(fontsize=9)

    axes[2].scatter(norms ** 2, empirical, s=14, alpha=0.85, color="steelblue")
    lim = np.array([0.0, max(norms.max() ** 2, empirical.max()) * 1.05])
    axes[2].plot(lim, lim, color="firebrick", lw=1.2, ls="--", label="identity")
    axes[2].set_title(r"Wiener isometry: $\mathbb{E}\langle\xi, f\rangle^2 = \|f\|^2$")
    axes[2].set_xlabel(r"$\|f\|_{L^2}^2$")
    axes[2].set_ylabel(r"empirical $\langle\xi, f\rangle^2$")
    axes[2].legend(fontsize=9)

    fig.suptitle("White noise on the torus: mollification, covariance, isometry")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=Path("gallery/white_noise_covariance.png"))
    args = parser.parse_args()
    path = run(args.out, seed=args.seed)
    print(f"wrote {path}")
