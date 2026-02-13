"""Donsker overlay: rescaled walks against the true Brownian law.

Produces gallery/donsker_overlay.png with two panels:
  (left)  ten sample paths of rescaled random walks from each of the four
          increment families, overlaid at the same sample grid.
  (right) empirical histogram of W^(n)(1) pooled across families with the
          standard Gaussian density superimposed.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from white_noise_atlas.donsker import rescaled_walk, terminal

FAMILIES = [
    ("gaussian", "Gaussian"),
    ("rademacher", "Rademacher"),
    ("uniform", "Uniform [-sqrt(3), sqrt(3)]"),
    ("exp_centered", "Exp(1) - 1"),
]


def run(out_path: Path, seed: int = 0) -> Path:
    rng = np.random.default_rng(seed)
    n = 400

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    ax_paths, ax_hist = axes

    colors = plt.get_cmap("tab10")
    for i, (kind, label) in enumerate(FAMILIES):
        paths = rescaled_walk(n, 12, increment=kind, rng=rng)
        for row in paths.values:
            ax_paths.plot(paths.t, row, lw=0.8, alpha=0.65, color=colors(i))
        # Transparent proxy line for legend.
        ax_paths.plot([], [], color=colors(i), label=label)

    ax_paths.set_xlabel("$t$")
    ax_paths.set_ylabel("$W^{(n)}(t)$")
    ax_paths.set_title(f"Rescaled walks, $n = {n}$")
    ax_paths.axhline(0.0, color="k", lw=0.4, alpha=0.4)
    ax_paths.legend(loc="lower left", fontsize=8)

    # Terminal-value histogram against N(0,1) density.
    rng_hist = np.random.default_rng(seed + 1)
    M = 40_000
    samples = []
    for kind, _ in FAMILIES:
        paths = rescaled_walk(n, M // len(FAMILIES), increment=kind, rng=rng_hist)
        samples.append(terminal(paths))
    w = np.concatenate(samples)

    xs = np.linspace(-4.5, 4.5, 300)
    pdf = np.exp(-0.5 * xs ** 2) / np.sqrt(2.0 * np.pi)
    ax_hist.hist(w, bins=60, density=True, alpha=0.55, color="steelblue", edgecolor="white")
    ax_hist.plot(xs, pdf, color="firebrick", lw=1.8, label=r"$\mathcal{N}(0,1)$ density")
    ax_hist.set_xlabel(r"$W^{(n)}(1)$")
    ax_hist.set_ylabel("density")
    ax_hist.set_title("Terminal value, pooled across families")
    ax_hist.legend(fontsize=9)
    ax_hist.set_xlim(-4.5, 4.5)

    fig.suptitle("Donsker's invariance principle: four increment families vs Brownian motion")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=Path("gallery/donsker_overlay.png"))
    args = parser.parse_args()
    path = run(args.out, seed=args.seed)
    print(f"wrote {path}")
