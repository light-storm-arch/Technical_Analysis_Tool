"""Shared fixtures: a deterministic OHLCV series with real trend and range phases."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


@pytest.fixture(scope="session")
def ohlcv() -> pd.DataFrame:
    """400 synthetic daily bars: a trend up, a range, then a trend down.

    Deliberately not pure noise -- indicators that only behave on random walks
    hide their bugs, and the stateful ones (PSAR, Supertrend) need genuine
    trends and genuine chop to exercise both branches.
    """
    rng = np.random.default_rng(11)
    n = 400
    index = pd.bdate_range("2021-01-04", periods=n)

    drift = np.concatenate([
        np.full(150, 0.0022),     # uptrend
        np.full(120, 0.0),        # range
        np.full(n - 270, -0.0018),  # downtrend
    ])
    close = 100.0 * np.exp(np.cumsum(drift + rng.normal(0, 0.011, n)))
    wick = np.abs(rng.normal(0, 0.008, n)) * close
    open_ = np.concatenate([[close[0]], close[:-1]]) * (1 + rng.normal(0, 0.004, n))

    return pd.DataFrame(
        {
            "open": open_,
            "high": np.maximum(open_, close) + wick,
            "low": np.minimum(open_, close) - wick,
            "close": close,
            "volume": rng.lognormal(14.0, 0.4, n).round(),
        },
        index=index,
    )
