import numpy as np
import pytest


@pytest.fixture
def probe():
    """A deterministic broadband probe with two pauses, no recorded data."""

    def make(rate=24000, seconds=0.53):
        n = round(seconds * rate)
        x = np.random.default_rng(134).normal(0, 0.04, n)
        x[: n // 9] = 0
        x[n // 2 : n // 2 + n // 11] = 0
        return x.astype(np.float32)

    return make
