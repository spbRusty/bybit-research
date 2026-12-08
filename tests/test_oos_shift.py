"""Frozen OOS and purge tests: OOS never extends, split ends get a purge gap."""
from __future__ import annotations

import sys
import unittest
from datetime import datetime
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.research import period_bounds, split_periods


def _events(until="2026-09-10 06:00:00"):
    dates = pl.datetime_range(
        pl.datetime(2025, 12, 25), datetime.strptime(until, "%Y-%m-%d %H:%M:%S"),
        interval="1h", eager=True)
    return pl.DataFrame({
        "open_time": dates,
        "symbol": "BTCUSDT",
        "category": "linear",
        "entry_price": 1.0,
    })


class TestFrozenSplit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ev = _events()
        cls.base = split_periods(cls.ev)

    def test_oos_ignores_later_data(self):
        p = split_periods(self.ev, oos_end="2026-09-10T07:49:00")
        self.assertEqual(p["oos"].height, self.base["oos"].height)
        self.assertEqual(str(p["oos"]["open_time"].max()),
                         str(self.base["oos"]["open_time"].max()))

    def test_oos_end_does_not_shrink(self):
        p = split_periods(self.ev, oos_end="2026-08-01T00:00:00")
        self.assertEqual(p["oos"].height, self.base["oos"].height)
        self.assertEqual(str(p["oos"]["open_time"].max()),
                         str(self.base["oos"]["open_time"].max()))

    def test_discovery_has_purge_gap(self):
        self.assertLess(str(self.base["discovery"]["open_time"].max()),
                        "2026-04-30 20:00:00")

    def test_validation_has_purge_gap(self):
        self.assertLess(str(self.base["validation"]["open_time"].max()),
                        "2026-06-30 20:00:00")

    def test_period_bounds_do_not_overlap(self):
        b = period_bounds()
        self.assertLessEqual(b["discovery"][1], b["validation"][0])
        self.assertLessEqual(b["validation"][1], b["oos"][0])


if __name__ == "__main__":
    unittest.main()
