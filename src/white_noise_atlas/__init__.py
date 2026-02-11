"""white-noise-atlas: measure-theoretic probability and the stochastic heat equation."""

from __future__ import annotations

try:
    from . import _native  # type: ignore
    NATIVE = True
    _HAS_OPENMP = bool(getattr(_native, "has_openmp", lambda: False)())
except ImportError:
    from . import _native_fallback as _native  # type: ignore
    NATIVE = False
    _HAS_OPENMP = False

__all__ = ["NATIVE", "_HAS_OPENMP", "_native"]
__version__ = "0.1.0"
