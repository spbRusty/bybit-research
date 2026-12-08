"""NaN в форвардных доходностях не должен отравлять метрики гипотез."""
from __future__ import annotations

import math
from datetime import datetime, timezone

import polars as pl

import src.research as R
import src.screen as S


def _df():
    return pl.DataFrame({
        "open_time": [datetime(2026, 11, 26, tzinfo=timezone.utc)] * 3,
        "symbol": ["A", "A", "B"],
        "entry_price": [1.0, 1.0, 1.0],
        "x": [1, 1, 1],
        "return_5m": [0.001, float("nan"), 0.003],
    })


def _hyp():
    return R.Hypothesis("t", "d", "pl.col('x') > 0", "long", 5)


def test_cheap_stats_skips_nan():
    m = S.cheap_stats(_df(), _hyp(), 0.0)
    assert m["n"] == 2
    assert math.isfinite(m["mean_net"])
    assert m["mean_net"] == 0.002


def test_test_hypothesis_skips_nan():
    m = R.test_hypothesis(_df(), _hyp(), 0.0)
    assert m["n"] == 2
    assert math.isfinite(m["mean_net"])
    assert m["mean_net"] == 0.002
