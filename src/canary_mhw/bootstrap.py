"""Moving-block bootstrap for autocorrelated series (Kunsch, 1989)."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

CONFIDENCE = 0.95


def moving_block_indices(n: int, block: int, rng: np.random.Generator) -> npt.NDArray[np.int64]:
    """Indices of one resample of length ``n`` built from blocks of consecutive positions."""
    if n <= 0:
        raise ValueError("cannot resample an empty series")
    block = min(block, n)
    n_blocks = -(-n // block)
    starts = rng.integers(0, n - block + 1, size=n_blocks)
    return np.asarray((starts[:, None] + np.arange(block)[None, :]).ravel()[:n], dtype=np.int64)


def percentile_interval(draws: npt.NDArray[np.floating]) -> tuple[float, float]:
    """Central ``CONFIDENCE`` percentile interval of bootstrap draws, ignoring NaN."""
    if not np.isfinite(draws).any():
        return float("nan"), float("nan")
    tail = 100 * (1 - CONFIDENCE) / 2
    low, high = np.nanpercentile(draws, [tail, 100 - tail])
    return float(low), float(high)
