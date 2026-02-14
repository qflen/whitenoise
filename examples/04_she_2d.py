"""2D stochastic heat equation on T^2: hero GIF of the UV-mollified field.

Per the hero-GIF recipe:
  N = 128, K = 32, dt = 0.002, T = 2.0, seed 0.
  120 frames at 24 fps.  Colormap "RdBu_r" centred at zero, vmin/vmax fixed
  across frames at the 1st/99th percentile of the trajectory.
  imageio.mimsave with subrectangles=True, palettesize=128.

Hard size cap at 4.5 MB: auto-fall-back through (palettesize 64), then
(192x192 spatial), then (96 frames).
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import imageio.v2 as imageio
import matplotlib

matplotlib.use("Agg")
import numpy as np
from matplotlib import colormaps
from matplotlib.colors import Normalize
from PIL import Image

from white_noise_atlas.she import SHE2D, sample_stationary_2d

MAX_BYTES = 4_500_000


def _render_frames(
    N: int,
    K: int,
    dt: float,
    n_frames: int,
    frame_every: int,
    seed: int,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    solver = SHE2D(N)
    u0_hat = sample_stationary_2d(N, K, rng, sigma=1.0)
    total_steps = n_frames * frame_every
    T = total_steps * dt
    res = solver.solve(
        u0_hat, T=T, dt=dt, sigma=1.0, mollifier_K=K, rng=rng, store_every=frame_every
    )
    return res.trajectory  # shape (n_frames + 1, N, N)


def _encode_gif(
    trajectory: np.ndarray,
    out_path: Path,
    fps: int,
    palettesize: int,
    scale: int = 2,
) -> int:
    """Render each frame as an RGB array via the "RdBu_r" LUT and save a GIF.

    We apply the colormap directly to the scalar field (no matplotlib axes,
    no anti-aliasing) so that imageio's GIF quantizer has genuine chances to
    compress runs of identical colour.
    """
    lo, hi = np.quantile(trajectory, [0.01, 0.99])
    vmax = max(abs(lo), abs(hi))
    norm = Normalize(vmin=-vmax, vmax=vmax)
    cmap = colormaps.get_cmap("RdBu_r")

    frames = []
    for frame_u in trajectory:
        rgba = cmap(norm(frame_u))
        img = (rgba[..., :3] * 255.0).astype(np.uint8)
        if scale > 1:
            img = np.repeat(np.repeat(img, scale, axis=0), scale, axis=1)
        # Force palette-mode quantization so `palettesize` actually bites.
        pil_img = Image.fromarray(img, mode="RGB").quantize(
            colors=palettesize, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE
        )
        frames.append(np.asarray(pil_img.convert("RGB")))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(
        out_path,
        frames,
        format="GIF",
        fps=fps,
        loop=0,
        subrectangles=True,
        palettesize=palettesize,
    )
    return os.path.getsize(out_path)


def run(out_path: Path, seed: int = 0) -> Path:
    # Tier 1: 128x128 (rendered at 256x256 via nearest-neighbour), 120 frames, palettesize 128.
    N, K, dt = 128, 32, 0.002
    n_frames, frame_every, fps = 120, 8, 24  # 120 * 8 * 0.002 = 1.92 ~ 2.0 s simulated time.
    palettesize = 128

    trajectory = _render_frames(N, K, dt, n_frames, frame_every, seed)
    size = _encode_gif(trajectory, out_path, fps=fps, palettesize=palettesize, scale=2)
    if size < MAX_BYTES:
        print(f"[tier 1] GIF size {size} bytes (<= {MAX_BYTES})")
        return out_path

    # Tier 2: same frames, palettesize 64.
    print(f"[tier 1] size {size} > cap; dropping palette to 64")
    size = _encode_gif(trajectory, out_path, fps=fps, palettesize=64, scale=2)
    if size < MAX_BYTES:
        print(f"[tier 2] GIF size {size} bytes (<= {MAX_BYTES})")
        return out_path

    # Tier 3: native 192x192 spatial resolution (no upscale).
    print(f"[tier 2] size {size} > cap; rendering 192x192 native")
    trajectory = _render_frames(192, 48, dt, n_frames, frame_every, seed)
    size = _encode_gif(trajectory, out_path, fps=fps, palettesize=64, scale=1)
    if size < MAX_BYTES:
        print(f"[tier 3] GIF size {size} bytes (<= {MAX_BYTES})")
        return out_path

    # Tier 4: 96 frames at 192x192.
    print(f"[tier 3] size {size} > cap; dropping frames to 96")
    trajectory = _render_frames(192, 48, dt, 96, frame_every, seed)
    size = _encode_gif(trajectory, out_path, fps=fps, palettesize=64, scale=1)
    print(f"[tier 4] GIF size {size} bytes (cap {MAX_BYTES})")
    if size >= MAX_BYTES:
        raise RuntimeError(f"GIF still above {MAX_BYTES} bytes after fallbacks: {size}")
    return out_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=Path("gallery/she_2d.gif"))
    args = parser.parse_args()
    path = run(args.out, seed=args.seed)
    print(f"wrote {path}")
