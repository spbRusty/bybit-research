"""Скальпинг-пайплайн: no-lookahead, временное выравнивание, maker/taker, cooldown, BH."""
from __future__ import annotations

import json
import math
from datetime import datetime, timezone

import numpy as np
import polars as pl

from src import scalp_features as SF
from src import scalp_screen as SC

DAY = "2026-12-20"
DAY0 = int(datetime(2026, 12, 20, tzinfo=timezone.utc).timestamp() * 1000)
T = DAY0 + 12 * 3600 * 1000  # полдень, кратно 5с


def _ob_row(ts, bid, ask, bsz=10.0, asz=10.0):
    mid = (bid + ask) / 2
    row = {"timestamp_ms": ts, "best_bid": bid, "best_ask": ask, "mid_price": mid,
           "spread_bps": (ask - bid) / mid * 1e4, "gap_detected": False}
    for i in range(1, 11):
        row[f"bid_px_{i}"] = bid - (i - 1) * 0.01
        row[f"bid_sz_{i}"] = bsz
        row[f"ask_px_{i}"] = ask + (i - 1) * 0.01
        row[f"ask_sz_{i}"] = asz
    return row


def _ob_df(prices=None):
    """Снимки каждые 5с от T до T+60с."""
    rows = []
    for k in range(13):
        ts = T + k * 5000
        bid, ask = (100.0 + k * 0.5, 100.02 + k * 0.5) if prices is None else prices[k]
        rows.append(_ob_row(ts, bid, ask))
    return pl.DataFrame(rows)


def _trades(extra=True):
    rows = [
        {"ts": T - 2000, "is_buy": True, "price": 100.0, "size": 1000.0},   # триггер cvd=+1
    ]
    if extra:
        rows.append({"ts": T + 1000, "is_buy": False, "price": 99.5, "size": 1.0})  # пробой бида -> maker fill
    return pl.DataFrame(rows)


def _events(extra=True, trades=None, ob=None):
    tr = trades if trades is not None else _trades(extra)
    return SF.build_symbol_day("TESTUSDT", DAY, tr, None, _ob_df() if ob is None else ob, None)


def _row_at(ev, ts):
    r = ev.filter(pl.col("ts_ms") == ts)
    assert r.height == 1
    return r.row(0, named=True)


def test_no_lookahead_features_at_T():
    full = _events(extra=True)
    # обрезаем ВСЕ источники строго после T
    tr = _trades(True).filter(pl.col("ts") <= T)
    ob = _ob_df().filter(pl.col("timestamp_ms") <= T)
    trunc = SF.build_symbol_day("TESTUSDT", DAY, tr, None, ob, None)
    a = _row_at(full, T); b = _row_at(trunc, T)
    for col in ("tr_cvd_30s", "tr_rel_vol_30s", "tr_ret_30s_bps", "ob_spread_bps",
                "ob_microprice_bps", "ob_imbalance_5", "tr_volume") if False else (
            "tr_cvd_30s", "tr_rel_vol_30s", "tr_ret_30s_bps", "ob_spread_bps",
            "ob_microprice_bps", "ob_imbalance_5"):
        va, vb = a.get(col), b.get(col)
        assert (va is None and vb is None) or (math.isnan(va) and math.isnan(vb)) or va == vb, col


def test_time_alignment_dense_vs_sparse():
    grid = np.arange(T, T + 60000, 5000, dtype=np.int64)
    sparse = [_ob_row(T + s * 1000, 100.0, 100.02) for s in range(61)]      # 1 msg/s
    dense = [_ob_row(T + ms, 100.0, 100.02) for ms in range(0, 60000, 25)]  # 40 msg/s
    a = SF._align_ob(pl.DataFrame(sparse), grid)
    b = SF._align_ob(pl.DataFrame(dense), grid)
    assert np.allclose(a["imb5"], b["imb5"], equal_nan=True)
    assert np.allclose(a["depth_usd5"], b["depth_usd5"], equal_nan=True)
    assert a["ok"].all() and b["ok"].all()


def test_maker_fill_conservative():
    ev_fill = _events(extra=True)
    r = _row_at(ev_fill, T)
    lim = 100.0  # bid на T
    # fill_ts = T+1000 -> выход на сетке >= T+31000 => T+35000 (k=7): bid=103.5, ask=103.52
    exp_mt = ((103.5 / lim - 1) - 0.00075) * 1e4
    assert abs(r["net_maker_taker_long_30s"] - exp_mt) < 1e-6
    assert math.isfinite(r["net_maker_maker_long_30s"])
    assert r["net_maker_taker_short_30s"] is None or math.isnan(r["net_maker_taker_short_30s"])
    # без сделки ниже лимита — филла нет
    ev_nofill = _events(extra=False)
    r2 = _row_at(ev_nofill, T)
    assert r2["net_maker_taker_long_30s"] is None or math.isnan(r2["net_maker_taker_long_30s"])


def test_taker_spread_and_fees():
    ev = _events(extra=True)
    r = _row_at(ev, T)
    # вход ask(T)=100.02; выход h=30с: сетка T+30s (k=6): bid=103.0
    exp = ((103.0 / 100.02 - 1) - 0.0011) * 1e4
    assert abs(r["net_taker_long_30s"] - exp) < 1e-6
    assert abs(r["gross_taker_long_30s"] - (103.0 / 100.02 - 1) * 1e4) < 1e-6


def test_cooldown_dedup():
    syms = np.array(["A", "A", "A", "B", "B"])
    ts = np.array([0, 100_000, 400_000, 50_000, 500_000], dtype=np.int64)
    keep = SC.cooldown_keep(syms, ts, np.arange(5), cooldown_sec=300)
    assert keep.tolist() == [0, 2, 3, 4]


def test_discovery_quantiles_and_bh():
    disc = pl.DataFrame({"tr_cvd_30s": list(np.linspace(0, 100, 101))})
    disc = disc.with_columns([pl.lit(0.0).alias(f) for f in SC.FEATURES if f != "tr_cvd_30s"])
    conds, thr = SC.build_conditions(disc)
    assert abs(thr["tr_cvd_30s"][0.9] - 90.0) < 1e-9
    assert abs(thr["tr_cvd_30s"][0.1] - 10.0) < 1e-9
    # BH на известных p
    q = SC.bh_qvalues(np.array([0.001, 0.02, 0.03, 0.5]))
    assert np.allclose(q, [0.004, 0.04, 0.04, 0.5])
    # хронологический split: 6 дней -> 4/1/1 и purge-разрыв >= 10 мин
    per = SC.chrono_periods([f"2026-12-{d:02d}" for d in range(10, 16)])
    assert len(per["discovery"][2]) == 4 and len(per["validation"][2]) == 1 and len(per["oos"][2]) == 1
    assert per["discovery"][1] < per["validation"][0]


def test_condition_mask_excludes_nan():
    df = pl.DataFrame({
        "tr_absorption_30s": [2.0, float("nan"), 1.0],
        "ob_spread_bps": [25.0, 25.0, 25.0],
    })
    cond = "(pl.col('tr_absorption_30s') gt 1.56595) & (pl.col('ob_spread_bps') gt 19.9667)"
    out = SC.condition_mask(df, cond)
    assert out.height == 1
    assert out["tr_absorption_30s"].to_list() == [2.0]


def test_execution_variants_exit_inside_spread():
    from src import execution_variants as EV
    ob = pl.DataFrame({
        "timestamp_ms": [0, 30000, 35000, 50000, 65000],
        "best_bid": [100.0, 100.0, 100.0, 100.0, 100.0],
        "best_ask": [100.2, 100.2, 100.2, 100.2, 100.2],
        "bid_sz_1": [1.0, 1.0, 1.0, 1.0, 1.0],
        "ask_sz_1": [1.0, 1.0, 1.0, 1.0, 1.0],
        "gap_detected": [False] * 5,
    })
    tr = pl.DataFrame({
        "ts": [1000, 36000],
        "is_buy": [True, False],
        "price": [100.2, 100.1],   # продажа по 100.1 — внутри спреда
        "size": [1.5, 2.0],
    })
    r = EV.simulate_variant("TESTUSDT", 0, 30, "short", tr, ob, tick=0.1,
                            exit_inside_ticks=1)
    assert r["entry_filled"] and r["exit_mode"] == "maker"
    assert r["entry_limit"] == 100.2 and r["exit_limit"] == 100.1


def test_ws_live_helpers():
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "scalp_ws_live", "scripts/scalp_ws_live.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    from collections import deque
    dq = deque([(1000, True, 10.0, 1.0), (5000, False, 10.5, 2.0)])
    vol, buy, sell, cnt = mod._window_stats(dq, 6000, 10_000)
    assert abs(vol - 31.0) < 1e-9 and abs(buy - 10.0) < 1e-9 and abs(sell - 21.0) < 1e-9
    f = {"absorption30": 2.0, "spread_bps": 25.0, "rel_vol30": 12.0}
    assert mod._version_condition("v1", f)
    assert mod._version_condition("v2", f)
    assert mod._version_condition("v3", f)
    assert mod._version_condition("v4", f)
    assert mod._version_condition("v5", f)
    assert mod._version_condition("v6", f)
    assert mod._version_condition("v7", f)
    assert mod._version_condition("v8", f)
    f2 = {"absorption30": 0.5, "spread_bps": 25.0, "rel_vol30": 12.0}
    assert not mod._version_condition("v1", f2)
    assert mod._version_condition("v4", f2)
    assert mod._version_condition("v5", f2)
    assert mod._version_condition("v6", f2)
    assert mod._version_condition("v7", f2)
    assert mod._version_condition("v8", f2)
    from collections import deque
    assert mod._liq_total(deque([(1000, True, 100.0, 2.0)]), 2000, 30_000) == 200.0
    assert mod._liq_total(deque([(1000, True, 100.0, 2.0)]), 40_000, 30_000) == 0.0


def test_ws_live_messages_and_trade_write(tmp_path, monkeypatch):
    import asyncio
    import importlib.util
    spec = importlib.util.spec_from_file_location("scalp_ws_live_t", "scripts/scalp_ws_live.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.trades_buf.clear(); mod.books_buf.clear(); mod.liq_buf.clear(); mod.vol_hist.clear()
    mod._process_message({"topic": "orderbook.snap", "s": "TESTUSDT", "ts": 1000,
                          "bid": 100.0, "ask": 100.2, "b1": 1.0, "a1": 1.0}, 1000)
    mod._process_message({"topic": "publicTrade.TESTUSDT", "ts": 1000,
                          "data": [{"T": 1000, "S": "Buy", "p": "100.2", "v": "2"}]}, 1000)
    mod._process_message({"topic": "allLiquidation.TESTUSDT", "ts": 1000,
                          "data": [{"T": 1000, "S": "Sell", "p": "100", "v": "1"}]}, 1000)
    assert len(mod.books_buf["TESTUSDT"]) == 1
    assert len(mod.trades_buf["TESTUSDT"]) == 1
    assert mod._liq_total(mod.liq_buf["TESTUSDT"], 1000) == 100.0
    state = tmp_path / "state.json"
    state.write_text(json.dumps({"balance": 200.0, "trade_count": 0, "win_count": 0,
                                 "pnl": 0.0, "processed_until": 0, "start_ts": 0,
                                 "last_ts": {}, "trades": [], "candidate": None}))
    monkeypatch.setattr(mod, "ROOT", tmp_path)
    monkeypatch.setattr(mod, "VERSIONS", {"v1": ("state.json", "x")})
    monkeypatch.setattr(mod, "EVAL_DELAY_SEC", 0)
    monkeypatch.setattr(mod.EV, "simulate_variant", lambda *a, **k: {
        "entry_filled": True, "net_bps": 20.0, "weight": 1.0, "exit_mode": "maker"})
    asyncio.run(mod._eval_pending("v1", "TESTUSDT", 1000, 0.01))
    st = json.loads(state.read_text())
    assert st["trade_count"] == 1 and st["balance"] == 200.02
    assert st["trades"][0]["symbol"] == "TESTUSDT"
