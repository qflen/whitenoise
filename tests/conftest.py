"""Shared test fixtures."""

import numpy as np
import pytest


@pytest.fixture
def rng() -> np.random.Generator:
    """Deterministic RNG seeded at 0."""
    return np.random.default_rng(0)


@pytest.fixture
def rng_factory():
    """Callable that returns a freshly seeded RNG for a given seed."""
    def _make(seed: int = 0) -> np.random.Generator:
        return np.random.default_rng(seed)
    return _make
