"""Paper дневного тренда: открытие/закрытие позиции и уведомления ntfy."""
from __future__ import annotations

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("paper_daily_trend",
                                              ROOT / "scripts" / "paper_daily_trend.py")
P = importlib.util.module_from_spec(spec)
spec.loader.exec_module(P)


def _series(prices):
    n = len(prices)
    ts = [1796860800000 + i * 86_400_000 for i in range(n)]
    return pl.DataFrame({"ts": ts, "close": prices}).with_columns(
        pl.from_epoch("ts", time_unit="ms").alias("t"))


class TestPaperDailyTrend(unittest.TestCase):
    def test_open_and_close_send_notifications(self):
        sent = []
        with tempfile.TemporaryDirectory() as d:
            P.STATE_DIR = Path(d)
            P.notify = lambda title, msg, tags="": sent.append((title, msg))
            # тренд вверх: цены растут 80 дней -> сигнал > 0 (открытие)
            P.fetch_daily = lambda sym: _series([100.0 + i for i in range(80)])
            P.fetch_instruments = lambda sym: {"min_qty": 0.001, "qty_step": 0.001,
                                               "min_notional": 5.0}
            self.assertEqual(P.main(), 0)
            self.assertEqual(len(sent), len(P.SYMBOLS))  # все монеты корзины открыты
            self.assertTrue(all("ОТКРЫТ" in t for t, _ in sent))
            st = __import__("json").loads((Path(d) / "state.json").read_text())
            self.assertGreater(st["qty"][P.SYMBOLS[0]], 0)
            self.assertIn(P.SYMBOLS[0], st["entry"])
            # следующий день: резкое падение -> сигнал 0 (закрытие)
            st["last_date"] = None
            (Path(d) / "state.json").write_text(__import__("json").dumps(st))
            sent.clear()
            P.fetch_daily = lambda sym: _series([100.0 + i for i in range(39)] + [80.0] * 41)
            self.assertEqual(P.main(), 0)
            self.assertTrue(sent and all("ЗАКРЫТ" in t for t, _ in sent))
            st = __import__("json").loads((Path(d) / "state.json").read_text())
            self.assertEqual(st["qty"][P.SYMBOLS[0]], 0.0)
            self.assertEqual(st["entry"], {})


if __name__ == "__main__":
    unittest.main()


class TestMinLotSkip(unittest.TestCase):
    def test_signal_skipped_when_below_min_lot(self):
        sent = []
        with tempfile.TemporaryDirectory() as d:
            P.STATE_DIR = Path(d)
            P.notify = lambda title, msg, tags="": sent.append((title, msg))
            P.fetch_daily = lambda sym: _series([100.0 + i for i in range(80)])
            # огромный минимальный лот (10 BTC) — расчётный размер меньше
            P.fetch_instruments = lambda sym: {"min_qty": 10.0, "qty_step": 0.001,
                                               "min_notional": 5.0}
            self.assertEqual(P.main(), 0)
            self.assertEqual(len(sent), len(P.SYMBOLS))
            self.assertTrue(all("пропуск" in t for t, _ in sent))
            st = __import__("json").loads((Path(d) / "state.json").read_text())
            self.assertEqual(st["qty"][P.SYMBOLS[0]], 0.0)
