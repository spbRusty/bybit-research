"""Event scalping features (30s-5m): trades + liquidation + orderbook + futures.

Strictly causal: at moment T only data with ts <= T is used for features; entries
start at T + entry_latency_ms; exits strictly after entry; maker fills are checked
against real trades after T+lat with adverse selection (price through the limit).
"""
from __future__ import annotations

import math
from datetime import datetime, timezone

import numpy as np
import polars as pl

from config.settings import load_toml

CFG = load_toml("scalp_research.toml")
GRID_MS = int(CFG["grid"]["grid_sec"] * 1000)
MAX_OB_LAG_MS = int(CFG["grid"]["max_ob_lag_sec"] * 1000)
ENTRY_LAT_MS = int(CFG["grid"]["entry_latency_ms"])
FILL_WAIT_MS = int(CFG["grid"]["maker_fill_wait_sec"] * 1000)
FUT_MAX_LAG_MS = int(CFG["grid"]["futures_max_lag_sec"] * 1000)
HORIZONS = [int(h) for h in CFG["horizons"]["sec"]]
FEES = CFG["costs"]
TAKER_FEE = float(FEES["taker_fee_round_trip"])
MAKER_FEE = float(FEES["maker_fee_round_trip"])
MAKER_TAKER_FEE = float(FEES["maker_taker_fee_round_trip"])
COOLDOWN_SEC = int(FEES["cooldown_sec"])
TRIGGER = CFG["trigger"]

# Порядок колонок, которые читаем из стакана
_OB_SIZE_COLS = [f"{side}_sz_{i}" for side in ("bid", "ask") for i in range(1, 21)]
_OB_PX_COLS = [f"{side}_px_{i}" for side in ("bid", "ask") for i in range(1, 21)]


def _searchsorted(ts: np.ndarray, vals: np.ndarray, side: str = "right") -> np.ndarray:
    return np.searchsorted(ts, vals, side=side)


def _win_sum(ts: np.ndarray, vals: np.ndarray, grid: np.ndarray, w_ms: int) -> np.ndarray:
    cs = np.concatenate([[0.0], np.cumsum(vals, dtype=np.float64)])
    hi = np.searchsorted(ts, grid, side="right")
    lo = np.searchsorted(ts, grid - w_ms, side="right")
    return cs[hi] - cs[lo]


def _last_at(ts: np.ndarray, arr: np.ndarray, times: np.ndarray) -> np.ndarray:
    """Значение последнего наблюдения с ts <= T (NaN если нет)."""
    out = np.full(len(times), np.nan, dtype=np.float64)
    if len(ts) == 0:
        return out
    idx = np.searchsorted(ts, times, side="right") - 1
    ok = idx >= 0
    out[ok] = arr[idx[ok]]
    return out


def _window_minmax(arr: np.ndarray, i: int, j: int):
    # значения mid между T и T+h (сетка уже выровнена по 5с)
    seg = arr[i:j + 1]
    seg = seg[np.isfinite(seg)]
    if len(seg) == 0:
        return np.nan, np.nan
    return float(seg.max()), float(seg.min())


def _align_ob(ob: pl.DataFrame, grid: np.ndarray) -> dict:
    """Последний снимок стакана на каждый момент сетки (lag <= max_ob_lag, no gap)."""
    out = {k: np.full(len(grid), np.nan) for k in
           ("bid", "ask", "mid", "spread", "b1", "a1", "imb5", "depth_usd5", "ok")}
    if ob is None or ob.height == 0 or "timestamp_ms" not in ob.columns:
        out["ok"][:] = False
        return out
    ob = ob.filter(pl.col("timestamp_ms").is_not_null()).sort("timestamp_ms")
    if ob.height == 0:
        out["ok"][:] = False
        return out
    ts = ob["timestamp_ms"].to_numpy().astype(np.int64)
    bid = ob["best_bid"].to_numpy().astype(float)
    ask = ob["best_ask"].to_numpy().astype(float)
    mid = ob["mid_price"].to_numpy().astype(float)
    spr = ob["spread_bps"].to_numpy().astype(float) if "spread_bps" in ob.columns else (ask - bid) / mid * 1e4
    # sizes 1..5, 1..10 (если колонок нет — считаем NaN)
    def szcol(side, lvl):
        c = f"{side}_sz_{lvl}"
        return ob[c].to_numpy().astype(float) if c in ob.columns else np.zeros(ob.height)
    b1 = szcol("bid", 1); a1 = szcol("ask", 1)
    b5 = sum(szcol("bid", i) for i in range(1, 6))
    a5 = sum(szcol("ask", i) for i in range(1, 6))
    d5 = np.zeros(ob.height)
    for i in range(1, 6):
        bp = f"bid_px_{i}"; ap = f"ask_px_{i}"
        if bp in ob.columns and f"bid_sz_{i}" in ob.columns:
            d5 += ob[bp].to_numpy().astype(float) * ob[f"bid_sz_{i}"].to_numpy().astype(float)
        if ap in ob.columns and f"ask_sz_{i}" in ob.columns:
            d5 += ob[ap].to_numpy().astype(float) * ob[f"ask_sz_{i}"].to_numpy().astype(float)
    gap = ob["gap_detected"].to_numpy().astype(bool) if "gap_detected" in ob.columns else np.zeros(ob.height, dtype=bool)

    idx = np.searchsorted(ts, grid, side="right") - 1
    ok = idx >= 0
    safe = np.where(ok, idx, 0)
    lag = grid - ts[safe]
    good = ok & (lag <= MAX_OB_LAG_MS) & (~gap[safe])
    for name, arr in (("bid", bid), ("ask", ask), ("mid", mid), ("spread", spr),
                      ("b1", b1), ("a1", a1), ("imb5", (b5 - a5) / (b5 + a5 + 1e-12)),
                      ("depth_usd5", d5)):
        vals = arr[safe]
        out[name] = np.where(good, vals, np.nan)
    out["ok"] = good
    return out


def _align_asof(ts: np.ndarray, grid: np.ndarray, cols: dict, max_lag_ms: int) -> dict:
    out = {k: np.full(len(grid), np.nan) for k in cols}
    if len(ts) == 0:
        return out
    idx = np.searchsorted(ts, grid, side="right") - 1
    ok = idx >= 0
    safe = np.where(ok, idx, 0)
    good = ok & (grid - ts[safe] <= max_lag_ms)
    for k, arr in cols.items():
        out[k] = np.where(good, arr[safe], np.nan)
    return out


def _rolling_median_shift(x: np.ndarray, win: int) -> np.ndarray:
    """Скользящая медиана за предыдущие win точек (текущая точка исключена)."""
    if len(x) == 0:
        return x.astype(np.float64)
    s = pl.Series("x", x.astype(np.float64))
    out = s.rolling_median(window_size=int(win), min_samples=max(3, int(win) // 10)).shift(1)
    return out.to_numpy()


def build_symbol_day(symbol: str, date: str, trades: pl.DataFrame,
                     liq: pl.DataFrame | None, ob: pl.DataFrame | None,
                     fut: pl.DataFrame | None) -> pl.DataFrame | None:
    """События (T, features) + честные форвардные таргеты для одного symbol-day."""
    day0 = int(datetime.fromisoformat(date).replace(tzinfo=timezone.utc).timestamp() * 1000)
    grid = np.arange(day0, day0 + 86_400_000, GRID_MS, dtype=np.int64)
    n = len(grid)

    # ---------- trades ----------
    if trades is None or trades.height == 0:
        return None
    trades = trades.filter(pl.col("ts").is_not_null()).sort("ts")
    t_ts = trades["ts"].to_numpy().astype(np.int64)
    t_px = trades["price"].to_numpy().astype(float)
    t_sz = trades["size"].to_numpy().astype(float)
    t_buy = trades["is_buy"].to_numpy().astype(bool)
    t_usd = t_px * t_sz
    b_usd = np.where(t_buy, t_usd, 0.0)
    s_usd = np.where(t_buy, 0.0, t_usd)

    vol10 = _win_sum(t_ts, t_usd, grid, 10_000)
    vol30 = _win_sum(t_ts, t_usd, grid, 30_000)
    vol60 = _win_sum(t_ts, t_usd, grid, 60_000)
    buy30 = _win_sum(t_ts, b_usd, grid, 30_000)
    sell30 = _win_sum(t_ts, s_usd, grid, 30_000)
    cvd10 = np.where((vol10 := _win_sum(t_ts, t_usd, grid, 10_000)) > 0,
                     (_win_sum(t_ts, b_usd, grid, 10_000) - _win_sum(t_ts, s_usd, grid, 10_000)) / (vol10 + 1e-12), np.nan)
    cvd30 = np.where(vol30 > 0, (buy30 - sell30) / (vol30 + 1e-12), np.nan)
    vol60v = vol60
    cvd60 = np.where(vol60v > 0,
                     (_win_sum(t_ts, b_usd, grid, 60_000) - _win_sum(t_ts, s_usd, grid, 60_000)) / (vol60v + 1e-12), np.nan)
    cnt10 = _win_sum(t_ts, np.ones(len(t_ts)), grid, 10_000)
    avg10 = np.where(cnt10 > 0, vol10 / (cnt10 + 1e-12), np.nan)
    last_px = _last_at(t_ts, t_px, grid)
    last10 = _last_at(t_ts, t_px, grid - 10_000)
    last30 = _last_at(t_ts, t_px, grid - 30_000)
    last60 = _last_at(t_ts, t_px, grid - 60_000)
    ret10 = np.where(np.isfinite(last10) & (last10 > 0), (last_px / last10 - 1) * 1e4, np.nan)
    ret30 = np.where(np.isfinite(last30) & (last30 > 0), (last_px / last30 - 1) * 1e4, np.nan)
    ret60 = np.where(np.isfinite(last60) & (last60 > 0), (last_px / last60 - 1) * 1e4, np.nan)
    vwap30 = np.where(vol30 > 0, _win_sum(t_ts, t_usd, grid, 30_000) / (_win_sum(t_ts, np.maximum(t_sz, 0), grid, 30_000) + 1e-12), np.nan)
    s30 = _win_sum(t_ts, t_sz, grid, 30_000)
    vwap30 = np.where(s30 > 0, vol30 / (s30 + 1e-12), np.nan)
    vwap_dev30 = np.where(np.isfinite(vwap30) & (vwap30 > 0), (last_px - vwap30) / vwap30 * 1e4, np.nan)
    # rel_vol: к медиане прошлых 30 минут (без текущей точки)
    prev_med = _rolling_median_shift(vol30, 30 * 60 * 1000 // GRID_MS)
    rel_vol30 = np.where(prev_med > 0, vol30 / (prev_med + 1e-12), np.nan)
    absorption30 = np.abs(cvd30) * np.nan_to_num(rel_vol30, nan=0.0) / (np.abs(ret30) + 1.0)
    # --- новые признаки: крупные сделки, интенсивность, давность сделки ---
    cnt30 = _win_sum(t_ts, np.ones(len(t_ts)), grid, 30_000)
    big_mask = t_usd >= 10_000.0
    b_usd = np.where(big_mask, t_usd, 0.0)
    bb30 = _win_sum(t_ts, np.where(t_buy, b_usd, 0.0), grid, 30_000)
    bs30 = _win_sum(t_ts, np.where(~t_buy, b_usd, 0.0), grid, 30_000)
    btot30 = bb30 + bs30
    tr_big_share30 = btot30 / (vol30 + 1e-12)
    tr_big_cvd30 = np.where(btot30 > 0, (bb30 - bs30) / (btot30 + 1e-12), np.nan)
    last_tr_ts = _last_at(t_ts, t_ts.astype(float), grid)
    tr_since_trade = (grid - last_tr_ts) / 1000.0
    big_ts = t_ts[big_mask]
    last_big_ts = _last_at(big_ts, big_ts.astype(float), grid) if len(big_ts) else np.full(n, np.nan)
    tr_since_big = (grid - last_big_ts) / 1000.0

    # ---------- liquidations ----------
    liq_buy = np.zeros(n); liq_sell = np.zeros(n); liq_tot = np.zeros(n); liq_imb = np.full(n, np.nan); liq_rel = np.full(n, np.nan)
    if liq is not None and liq.height and "ts" in liq.columns:
        liq = liq.filter(pl.col("ts").is_not_null()).sort("ts")
        l_ts = liq["ts"].to_numpy().astype(np.int64)
        l_px = liq["price"].to_numpy().astype(float)
        l_sz = liq["size"].to_numpy().astype(float)
        l_sell = liq["is_sell"].to_numpy().astype(bool)
        l_usd = l_px * l_sz
        liq_buy = _win_sum(l_ts, np.where(l_sell, 0.0, l_usd), grid, 30_000)
        liq_sell = _win_sum(l_ts, np.where(l_sell, l_usd, 0.0), grid, 30_000)
        liq_tot = liq_buy + liq_sell
        liq_imb = np.where(liq_tot > 0, (liq_buy - liq_sell) / (liq_tot + 1e-12), np.nan)
        liq_med = _rolling_median_shift(liq_tot, 30 * 60 * 1000 // GRID_MS)
        liq_rel = np.where(liq_med > 0, liq_tot / (liq_med + 1e-12), np.nan)

    # ---------- orderbook ----------
    obf = _align_ob(ob, grid)
    bid, ask, mid, spread = obf["bid"], obf["ask"], obf["mid"], obf["spread"]
    b1, a1 = obf["b1"], obf["a1"]
    imb1 = np.where(np.isfinite(b1) & np.isfinite(a1) & (b1 + a1 > 0), (b1 - a1) / (b1 + a1), np.nan)
    imb5 = obf["imb5"]
    # imbalance_10 / microprice / depth USD
    if ob is not None and ob.height and "timestamp_ms" in ob.columns:
        ob_sorted = ob.filter(pl.col("timestamp_ms").is_not_null()).sort("timestamp_ms")
        ob_ts = ob_sorted["timestamp_ms"].to_numpy().astype(np.int64)
        idx = np.searchsorted(ob_ts, grid, side="right") - 1
        ok = idx >= 0
        safe = np.where(ok, idx, 0)
        good = ok & ((grid - ob_ts[safe]) <= MAX_OB_LAG_MS) & (~obf["ok"] == False)  # noqa: E712
        def col(c):
            return ob_sorted[c].to_numpy().astype(float)[safe] if c in ob_sorted.columns else np.full(n, np.nan)
        b10 = np.zeros(n); a10 = np.zeros(n); d5 = np.zeros(n)
        for i in range(1, 11):
            bs = col(f"bid_sz_{i}"); as_ = col(f"ask_sz_{i}")
            if i <= 5:
                b10 = b10 + bs; a10 = a10 + as_
            bp = col(f"bid_px_{i}"); ap = col(f"ask_px_{i}")
            if i <= 5:
                d5 = d5 + bp * bs + ap * as_
        imb10 = np.where(np.isfinite(b10) & np.isfinite(a10) & (b10 + a10 > 0), (b10 - a10) / (b10 + a10), np.nan)
        micro = np.where((b1 + a1) > 0, ((bid * a1 + ask * b1) / (b1 + a1) - mid) / mid * 1e4, np.nan)
        depth_usd5 = np.where(obf["ok"], d5, np.nan)
    else:
        imb10 = np.full(n, np.nan); micro = np.full(n, np.nan); depth_usd5 = np.full(n, np.nan)

    valid_ob = obf["ok"]
    imb1 = np.where(valid_ob, imb1, np.nan); imb5 = np.where(valid_ob, imb5, np.nan)
    imb10 = np.where(valid_ob, imb10, np.nan)
    med_depth = _rolling_median_shift(depth_usd5, 30 * 60 * 1000 // GRID_MS)
    rel_depth5 = np.where(med_depth > 0, depth_usd5 / (med_depth + 1e-12), np.nan)
    shift5 = GRID_MS // GRID_MS  # 1 шаг = 5с
    shift30 = 30_000 // GRID_MS
    imb_chg_5s = imb5 - np.roll(imb5, shift5); imb_chg_5s[:shift5] = np.nan
    imb_chg_30s = imb5 - np.roll(imb5, shift30); imb_chg_30s[:shift30] = np.nan
    depth_prev = np.roll(depth_usd5, shift30); depth_prev[:shift30] = np.nan
    depth_chg_pct = np.where(depth_prev > 0, (depth_usd5 - depth_prev) / depth_prev * 100.0, np.nan)
    # изменения объёма на лучшем уровне за 5с и спред относительно медианы 60м
    _b1, _a1 = obf["b1"], obf["a1"]
    _b1p = np.roll(_b1, 1); _b1p[0] = np.nan
    _a1p = np.roll(_a1, 1); _a1p[0] = np.nan
    b1_chg5 = np.where((_b1p > 0) & valid_ob, (_b1 / _b1p - 1.0) * 100.0, np.nan)
    a1_chg5 = np.where((_a1p > 0) & valid_ob, (_a1 / _a1p - 1.0) * 100.0, np.nan)
    _sp_f = np.nan_to_num(np.where(valid_ob, spread, np.nan), nan=0.0)
    _med_sp = _rolling_median_shift(_sp_f, 60 * 60 * 1000 // GRID_MS)
    spread_rel60 = np.where((_med_sp > 0) & valid_ob, spread / (_med_sp + 1e-12), np.nan)
    hour_arr = ((grid // 3_600_000) % 24).astype(np.float64)

    # ---------- futures ----------
    fut_funding = np.full(n, np.nan); fut_basis = np.full(n, np.nan)
    oi = np.full(n, np.nan)
    if fut is not None and fut.height and "ts" in fut.columns:
        fut = fut.filter(pl.col("ts").is_not_null()).sort("ts")
        f_ts = fut["ts"].to_numpy().astype(np.int64)
        cols = {}
        cols["funding_rate"] = fut["funding_rate"].to_numpy().astype(float) if "funding_rate" in fut.columns else np.full(fut.height, np.nan)
        mark = fut["mark_px"].to_numpy().astype(float) if "mark_px" in fut.columns else np.full(fut.height, np.nan)
        index = fut["index_px"].to_numpy().astype(float) if "index_px" in fut.columns else np.full(fut.height, np.nan)
        cols["basis"] = np.where(np.isfinite(mark) & np.isfinite(index) & (index > 0), (mark - index) / index * 1e4, np.nan)
        cols["oi"] = fut["oi_value"].to_numpy().astype(float) if "oi_value" in fut.columns else np.full(fut.height, np.nan)
        al = _align_asof(f_ts, grid, cols, FUT_MAX_LAG_MS)
        fut_funding = al["funding_rate"]; fut_basis = al["basis"]; oi = al["oi"]
    oi_prev1 = np.roll(oi, 60_000 // GRID_MS); oi_prev1[:60_000 // GRID_MS] = np.nan
    oi_prev5 = np.roll(oi, 300_000 // GRID_MS); oi_prev5[:300_000 // GRID_MS] = np.nan
    fut_oi_1m = np.where(oi_prev1 > 0, (oi / oi_prev1 - 1) * 100.0, np.nan)
    fut_oi_5m = np.where(oi_prev5 > 0, (oi / oi_prev5 - 1) * 100.0, np.nan)

    # ---------- триггер ----------
    trig = (np.nan_to_num(rel_vol30, nan=0.0) > float(TRIGGER["tr_rel_vol_30s"])) \
        | (liq_tot > 0) \
        | (np.abs(np.nan_to_num(cvd30, nan=0.0)) > float(TRIGGER["abs_tr_cvd_30s"])) \
        | (np.abs(np.nan_to_num(ret30, nan=0.0)) > float(TRIGGER["abs_tr_ret_30s_bps"]))
    ev_idx = np.where(trig)[0]
    if len(ev_idx) == 0:
        return None
    # cooldown 300с по символу: одно событие на символ за интервал
    if len(ev_idx) > 1:
        cd_ms = COOLDOWN_SEC * 1000
        keep = [int(ev_idx[0])]
        last_i = int(ev_idx[0])
        for ii in ev_idx[1:]:
            if int(grid[ii]) - int(grid[last_i]) >= cd_ms:
                keep.append(int(ii)); last_i = int(ii)
        ev_idx = np.asarray(keep, dtype=np.int64)

    # ---------- форвардные таргеты ----------
    out = {
        "ts_ms": grid[ev_idx], "symbol": [symbol] * len(ev_idx),
        "tr_vol_usd_10s": vol10[ev_idx], "tr_vol_usd_30s": vol30[ev_idx], "tr_vol_usd_60s": vol60[ev_idx],
        "tr_rel_vol_30s": rel_vol30[ev_idx],
        "tr_cvd_10s": cvd10[ev_idx], "tr_cvd_30s": cvd30[ev_idx], "tr_cvd_60s": cvd60[ev_idx],
        "tr_count_10s": cnt10[ev_idx], "tr_avg_usd_10s": avg10[ev_idx],
        "tr_ret_10s_bps": ret10[ev_idx], "tr_ret_30s_bps": ret30[ev_idx], "tr_ret_60s_bps": ret60[ev_idx],
        "tr_vwap_dev_30s_bps": vwap_dev30[ev_idx], "tr_absorption_30s": absorption30[ev_idx],
        "liq_buy_usd_30s": liq_buy[ev_idx], "liq_sell_usd_30s": liq_sell[ev_idx],
        "liq_total_usd_30s": liq_tot[ev_idx], "liq_imb_30s": liq_imb[ev_idx], "liq_rel_30s": liq_rel[ev_idx],
        "ob_spread_bps": spread[ev_idx], "ob_microprice_bps": micro[ev_idx],
        "ob_imbalance_1": imb1[ev_idx], "ob_imbalance_5": imb5[ev_idx], "ob_imbalance_10": imb10[ev_idx],
        "ob_rel_depth_5": rel_depth5[ev_idx], "ob_imb_chg_5s": imb_chg_5s[ev_idx],
        "ob_imb_chg_30s": imb_chg_30s[ev_idx], "ob_depth_chg_5_30s_pct": depth_chg_pct[ev_idx],
        "fut_funding_rate": fut_funding[ev_idx], "fut_basis_bps": fut_basis[ev_idx],
        "fut_oi_chg_1m_pct": fut_oi_1m[ev_idx], "fut_oi_chg_5m_pct": fut_oi_5m[ev_idx],
        "tr_count_30s": cnt30[ev_idx], "tr_big_share_30s": tr_big_share30[ev_idx],
        "tr_big_cvd_30s": tr_big_cvd30[ev_idx], "tr_since_trade_sec": tr_since_trade[ev_idx],
        "tr_since_big_sec": tr_since_big[ev_idx], "ob_spread_rel_60m": spread_rel60[ev_idx],
        "ob_b1_chg_5s_pct": b1_chg5[ev_idx], "ob_a1_chg_5s_pct": a1_chg5[ev_idx],
        "hour_utc": hour_arr[ev_idx],
        "ob_quality": np.where(valid_ob[ev_idx], "ok", "bad"),
    }
    # цены/состояния для форвардов
    for h in HORIZONS:
        shift = int(h * 1000 // GRID_MS)
        j = np.minimum(ev_idx + shift, n - 1)
        past_end = (ev_idx + shift) >= n
        entry_long = ask[ev_idx]; exit_long = bid[j]
        entry_short = bid[ev_idx]; exit_short = ask[j]
        g_long = (exit_long / entry_long - 1.0)
        g_short = (entry_short / exit_short - 1.0)
        g_long = np.where((entry_long > 0) & np.isfinite(entry_long) & np.isfinite(exit_long) & ~past_end, g_long, np.nan)
        g_short = np.where((entry_short > 0) & np.isfinite(entry_short) & np.isfinite(exit_short) & ~past_end, g_short, np.nan)
        out[f"gross_taker_long_{h}s"] = g_long * 1e4
        out[f"net_taker_long_{h}s"] = (g_long - TAKER_FEE) * 1e4
        out[f"gross_taker_short_{h}s"] = g_short * 1e4
        out[f"net_taker_short_{h}s"] = (g_short - TAKER_FEE) * 1e4
        # mfe/mae от mid (доли, затем bp) — по сегменту сетки [i, j]
        mfe_l = np.full(len(ev_idx), np.nan); mae_l = np.full(len(ev_idx), np.nan)
        mfe_s = np.full(len(ev_idx), np.nan); mae_s = np.full(len(ev_idx), np.nan)
        base_mid = mid[ev_idx]
        for k, i in enumerate(ev_idx):
            hi, lo = _window_minmax(mid, i, int(j[k]))
            if np.isfinite(hi) and np.isfinite(lo) and np.isfinite(base_mid[k]) and base_mid[k] > 0:
                mfe_l[k] = (hi / base_mid[k] - 1) * 1e4; mae_l[k] = (lo / base_mid[k] - 1) * 1e4
                mfe_s[k] = (1 - lo / base_mid[k]) * 1e4; mae_s[k] = (1 - hi / base_mid[k]) * 1e4
        out[f"mfe_long_{h}s"] = mfe_l; out[f"mae_long_{h}s"] = mae_l
        out[f"mfe_short_{h}s"] = mfe_s; out[f"mae_short_{h}s"] = mae_s
        # maker: лимит на bid/ask в T+lat; филл по трейдам (T+lat, T+lat+15s]
        mt_long = np.full(len(ev_idx), np.nan); mm_long = np.full(len(ev_idx), np.nan)
        mt_short = np.full(len(ev_idx), np.nan); mm_short = np.full(len(ev_idx), np.nan)
        for k, i in enumerate(ev_idx):
            t0 = grid[i] + ENTRY_LAT_MS
            t1 = t0 + FILL_WAIT_MS
            a = np.searchsorted(t_ts, t0, side="right")
            b = np.searchsorted(t_ts, t1, side="right")
            if b > a:
                seg_buy = t_buy[a:b]; seg_px = t_px[a:b]; seg_ts = t_ts[a:b]
                lim_l = bid[i]
                if np.isfinite(lim_l) and lim_l > 0:
                    # лимитка на лучшем биде исполняется и сделкой ровно по bid
                    hit = (~seg_buy) & (seg_px <= lim_l)
                    if hit.any():
                        fts = int(seg_ts[np.argmax(hit)])
                        kk = int(np.searchsorted(grid, fts + h * 1000, side="left"))
                        if kk < n and np.isfinite(bid[kk]) and np.isfinite(ask[kk]):
                            mt_long[k] = ((bid[kk] / lim_l - 1) - MAKER_TAKER_FEE) * 1e4
                            mm_long[k] = ((ask[kk] / lim_l - 1) - MAKER_FEE) * 1e4
                lim_s = ask[i]
                if np.isfinite(lim_s) and lim_s > 0:
                    hit = seg_buy & (seg_px >= lim_s)
                    if hit.any():
                        fts = int(seg_ts[np.argmax(hit)])
                        kk = int(np.searchsorted(grid, fts + h * 1000, side="left"))
                        if kk < n and np.isfinite(bid[kk]) and np.isfinite(ask[kk]):
                            mt_short[k] = ((1 - ask[kk] / lim_s) - MAKER_TAKER_FEE) * 1e4
                            mm_short[k] = ((1 - bid[kk] / lim_s) - MAKER_FEE) * 1e4
        out[f"net_maker_taker_long_{h}s"] = mt_long
        out[f"net_maker_maker_long_{h}s"] = mm_long
        out[f"net_maker_taker_short_{h}s"] = mt_short
        out[f"net_maker_maker_short_{h}s"] = mm_short

    df = pl.DataFrame(out)
    df = df.with_columns(pl.from_epoch(pl.col("ts_ms"), time_unit="ms").alias("open_time"))
    cols = ["open_time", "ts_ms", "symbol"] + [c for c in df.columns if c not in ("open_time", "ts_ms", "symbol")]
    return df.select(cols)
