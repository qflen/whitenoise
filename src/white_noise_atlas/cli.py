"""Command-line interface for regenerating the gallery deterministically.

Each subcommand delegates to the corresponding ``examples/`` script (kept as
standalone scripts so casual readers can run them without the CLI).
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from collections.abc import Callable
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent.parent  # src/white_noise_atlas -> src -> repo root
EXAMPLES = REPO_ROOT / "examples"
GALLERY = REPO_ROOT / "gallery"


def _load_example(name: str):
    """Import an ``examples/NN_*.py`` script by stem."""
    path = EXAMPLES / f"{name}.py"
    if not path.exists():
        raise FileNotFoundError(f"Example not found: {path}")
    spec = importlib.util.spec_from_file_location(f"_wna_example_{name}", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def cmd_donsker(args: argparse.Namespace) -> None:
    m = _load_example("01_donsker")
    m.run(GALLERY / "donsker_overlay.png", seed=args.seed)


def cmd_white_noise(args: argparse.Namespace) -> None:
    m = _load_example("02_white_noise")
    m.run(GALLERY / "white_noise_covariance.png", seed=args.seed)


def cmd_she_1d(args: argparse.Namespace) -> None:
    m = _load_example("03_she_1d")
    m.run(GALLERY / "she_1d_spacetime.png", GALLERY / "spectrum_decay.png", seed=args.seed)


def cmd_she_2d(args: argparse.Namespace) -> None:
    m = _load_example("04_she_2d")
    m.run(GALLERY / "she_2d.gif", seed=args.seed)


def cmd_regularity(args: argparse.Namespace) -> None:
    m = _load_example("05_regularity")
    m.run(GALLERY / "structure_function.png", GALLERY / "round_trip_bm.png", seed=args.seed)


def cmd_benchmark(args: argparse.Namespace) -> None:
    m = _load_example("06_benchmark")
    m.run(GALLERY / "benchmark.png", GALLERY / "benchmark.json", seed=args.seed)


def cmd_all(args: argparse.Namespace) -> None:
    actions: list[tuple[str, Callable[[argparse.Namespace], None]]] = [
        ("donsker", cmd_donsker),
        ("white-noise", cmd_white_noise),
        ("she-1d", cmd_she_1d),
        ("she-2d", cmd_she_2d),
        ("regularity", cmd_regularity),
        ("benchmark", cmd_benchmark),
    ]
    for name, fn in actions:
        print(f"[white-noise-atlas] {name}")
        fn(args)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="white-noise-atlas")
    parser.add_argument("--seed", type=int, default=0, help="Global seed (default 0).")
    sub = parser.add_subparsers(dest="command", required=True)

    for name, fn in [
        ("donsker", cmd_donsker),
        ("white-noise", cmd_white_noise),
        ("she-1d", cmd_she_1d),
        ("she-2d", cmd_she_2d),
        ("regularity", cmd_regularity),
        ("benchmark", cmd_benchmark),
        ("all", cmd_all),
    ]:
        p = sub.add_parser(name)
        p.set_defaults(func=fn)

    args = parser.parse_args(argv)
    args.func(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
