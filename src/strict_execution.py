"""Честная модель исполнения лимитных заявок (очередь + объём + выход по таймауту).

Для заданного момента сигнала (symbol, ts_ms, horizon_sec, side) читает сырые
сделки и восстановленный стакан и считает:
  * вход: лимит на лучшем bid/ask; чтобы исполниться, агрессивные сделки по
    цене лимита должны покрыть очередь на уровне (размер лучшей заявки на
    момент T) плюс наш объём;
  * выход: через horizon_sec после входа ставим лимит на лучшем bid/ask;
    ждём exit_wait_sec реальные сделки, покрывающие очередь + наш объём;
    если не исполнилось — принудительный выход по рынку (тейкер) по первому
    стакану после таймаута.
"""
from __future__ import annotations

import glob
import math
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import polars as pl

from config.settings import DATA, MARKET_DATA_DIR, load_toml

CFG = load_toml("scalp_research.toml")
GRID_MS = int(CFG["grid"]["grid_sec"] * 1000)
MAX_OB_LAG_MS = int(CFG["grid"]["max_ob_lag_sec"] * 1000)
ENTRY_LAT_MS = int(CFG["grid"]["entry_latency_ms"])
ENTRY_WAIT_MS = int(CFG["grid"]["maker_fill_wait_sec"] * 1000)
EXIT_WAIT_MS = int(float(CFG.get("execution", {}).get("exit_wait_sec", 15)) * 1000)
ORDER_USD = float(CFG.get("execution", {}).get("order_usd", 10.0))
MAKER_FEE = float(CFG["costs"]["maker_fee_round_trip"])
MAKER_TAKER_FEE = float(CFG["costs"]["maker_taker_fee_round_trip"])

OB_ROOTS = (
    MARKET_DATA_DIR / "orderbook" / "reconstructed",
    DATA / "market" / "orderbook" / "reconstructed",
)
TRADES_ROOT = MARKET_DATA_DIR / "trades" / "linear"


def _date_str(ts_ms: int) -> str:
    return datetime.fromtimestamp(ts_ms / 1000, tz=timezone.utc).strftime("%Y-%m-%d")


def load_market_slice(symbol: str, dates: list[str]) -> tuple[pl.DataFrame | None, pl.DataFrame | None]:
    """Сырые сделки и стакан за указанные UTC-даты (соседние дни грузим сами)."""
    t_frames, o_frames = [], []
    for d in dates:
        tp = TRADES_ROOT / symbol / f"{d}.parquet"
        if tp.exists():
            try:
                t_frames.append(pl.read_parquet(tp, columns=["ts", "is_buy", "price", "size"]))
            except Exception:  # noqa: BLE001
                pass
        for root in OB_ROOTS:
            sd = root / symbol
            if not sd.is_dir():
                continue
            for fp in sorted(sd.glob("*.parquet")):
                if fp.name[:10] != d:
                    continue
                try:
                    o_frames.append(pl.read_parquet(
                        fp, columns=["timestamp_ms", "best_bid", "best_ask",
                                     "bid_sz_1", "ask_sz_1", "gap_detected"]))
                except Exception:  # noqa: BLE001
                    pass
    trades = None
    if t_frames:
        trades = (pl.concat(t_frames, how="diagonal")
                  .drop_nulls(["ts"])
                  .unique(subset=["ts", "is_buy", "price", "size"], keep="last")
                  .sort("ts"))
    ob = None
    if o_frames:
        ob = (pl.concat(o_frames, how="diagonal")
              .drop_nulls(["timestamp_ms"])
              .unique(subset=["timestamp_ms"], keep="last")
              .sort("timestamp_ms"))
    return trades, ob


def _book_at(ob: pl.DataFrame, t_ms: int) -> tuple[float, float, float, float] | None:
    """Последний снимок стакана с ts <= t_ms (lag <= 5с, без gap)."""
    if ob is None or ob.height == 0:
        return None
    ts = ob["timestamp_ms"].to_numpy().astype(np.int64)
    i = int(np.searchsorted(ts, t_ms, side="right")) - 1
    if i < 0 or t_ms - int(ts[i]) > MAX_OB_LAG_MS:
        return None
    gap = ob["gap_detected"][i]
    if gap is True or (gap is not None and bool(gap)):
        return None
    bid = float(ob["best_bid"][i]); ask = float(ob["best_ask"][i])
    b1 = float(ob["bid_sz_1"][i]); a1 = float(ob["ask_sz_1"][i])
    if not all(math.isfinite(x) for x in (bid, ask, b1, a1)) or bid <= 0 or ask <= 0:
        return None
    return bid, ask, b1, a1


def _book_after(ob: pl.DataFrame, t_ms: int) -> tuple[float, float, float, float] | None:
    """Первый снимок стакана с ts >= t_ms (для принудительного выхода)."""
    if ob is None or ob.height == 0:
        return None
    ts = ob["timestamp_ms"].to_numpy().astype(np.int64)
    i = int(np.searchsorted(ts, t_ms, side="left"))
    if i >= len(ts) or int(ts[i]) - t_ms > MAX_OB_LAG_MS:
        return None
    gap = ob["gap_detected"][i]
    if gap is True or (gap is not None and bool(gap)):
        return None
    bid = float(ob["best_bid"][i]); ask = float(ob["best_ask"][i])
    b1 = float(ob["bid_sz_1"][i]); a1 = float(ob["ask_sz_1"][i])
    if not all(math.isfinite(x) for x in (bid, ask, b1, a1)) or bid <= 0 or ask <= 0:
        return None
    return bid, ask, b1, a1


def _qual_fill(trades: pl.DataFrame | None, t_from: int, t_to: int,
               side: str, limit: float, need: float) -> int | None:
    """Первый момент, когда накопленный объём подходящих сделок >= need."""
    if trades is None or trades.height == 0:
        return None
    ts = trades["ts"].to_numpy().astype(np.int64)
    a = int(np.searchsorted(ts, t_from, side="right"))
    b = int(np.searchsorted(ts, t_to, side="right"))
    if b <= a:
        return None
    px = trades["price"].to_numpy()[a:b]
    sz = trades["size"].to_numpy()[a:b]
    buy = trades["is_buy"].to_numpy()[a:b]
    if side == "short":
        mask = buy & (px >= limit)
    else:
        mask = (~buy) & (px <= limit)
    if not mask.any():
        return None
    csum = np.cumsum(sz[mask].astype(float))
    if csum[-1] + 1e-12 < need:
        return None
    k = int(np.argmax(csum + 1e-12 >= need))
    return int(ts[a:b][mask][k])


def simulate_trade(symbol: str, ts_ms: int, horizon_sec: int, side: str,
                   trade: pl.DataFrame | None, ob: pl.DataFrame | None,
                   order_usd: float = ORDER_USD) -> dict:
    """Строгая симуляция одной сделки на уже загруженных данных symbol-дня."""
    res = {"entry_filled": False, "exit_mode": None, "net_bps": None,
           "entry_fill_ts": None, "exit_ts": None, "reason": ""}
    snap = _book_at(ob, ts_ms)
    if snap is None:
        res["reason"] = "no_ob_at_entry"
        return res
    bid, ask, b1, a1 = snap
    if side == "short":
        lim, queue = ask, a1
    else:
        lim, queue = bid, b1
    if lim <= 0 or not math.isfinite(lim):
        res["reason"] = "bad_limit"
        return res
    qty = order_usd / lim
    need = max(queue, 0.0) + qty
    fill_ts = _qual_fill(trade, ts_ms + ENTRY_LAT_MS, ts_ms + ENTRY_LAT_MS + ENTRY_WAIT_MS,
                         side, lim, need)
    if fill_ts is None:
        res["reason"] = "entry_not_filled_queue"
        return res
    res["entry_filled"] = True
    res["entry_fill_ts"] = fill_ts
    t_exit = int(math.ceil((fill_ts + horizon_sec * 1000) / GRID_MS) * GRID_MS)
    snap_exit = _book_at(ob, t_exit)
    if snap_exit is None:
        res["reason"] = "no_ob_at_exit"
        return res
    bid_e, ask_e, b1_e, a1_e = snap_exit
    if side == "short":
        lim_e, queue_e = bid_e, b1_e
    else:
        lim_e, queue_e = ask_e, a1_e
    qty_exit = qty  # тот же объём позиции в монетах
    need_e = max(queue_e, 0.0) + qty_exit
    # лимитный выход — противоположная сторона: шорт выкупает на продажах,
    # лонг продаёт на покупках
    exit_side = "long" if side == "short" else "short"
    exit_ts = _qual_fill(trade, t_exit, t_exit + EXIT_WAIT_MS, exit_side,
                         lim_e, need_e)
    if exit_ts is not None:
        res["exit_mode"] = "maker"
        res["exit_ts"] = exit_ts
        gross = ((1.0 - lim_e / lim) if side == "short" else (lim_e / lim - 1.0))
        res["net_bps"] = (gross - MAKER_FEE) * 1e4
        return res
    # таймаут: принудительный выход по рынку после ожидания
    t_force = t_exit + EXIT_WAIT_MS
    snap_force = _book_after(ob, t_force)
    if snap_force is None:
        res["reason"] = "no_ob_at_force_exit"
        return res
    bid_f, ask_f, _, _ = snap_force
    price_f = ask_f if side == "short" else bid_f
    gross = ((1.0 - price_f / lim) if side == "short" else (price_f / lim - 1.0))
    res["exit_mode"] = "taker_timeout"
    res["exit_ts"] = t_force
    res["net_bps"] = (gross - MAKER_TAKER_FEE) * 1e4
    return res


def simulate_trade_loading(symbol: str, ts_ms: int, horizon_sec: int, side: str,
                           order_usd: float = ORDER_USD) -> dict:
    """Удобная обёртка: сама грузит нужные дни (медленно для больших прогонов)."""
    d0 = datetime.fromtimestamp(ts_ms / 1000, tz=timezone.utc).date()
    dates = [d0.isoformat(), (d0 + timedelta(days=1)).isoformat()]
    tr, ob = load_market_slice(symbol, dates)
    return simulate_trade(symbol, ts_ms, horizon_sec, side, tr, ob, order_usd)


def dates_for_ts(ts_ms: int) -> list[str]:
    d0 = datetime.fromtimestamp(ts_ms / 1000, tz=timezone.utc).date()
    return [d0.isoformat(), (d0 + timedelta(days=1)).isoformat()]
