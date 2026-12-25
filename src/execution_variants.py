"""Варианты улучшения точек входа/выхода на строгой модели исполнения.

Поддерживает:
  * лимит входа/выхода на лучшем bid/ask или внутри спреда на N тиков;
  * выход по середине спреда (mid);
  * таймаут с учётом спреда: не выходить по рынку в широкий спред, а
    переставить лимит внутри спреда и подождать ещё;
  * тейк-профит / стоп-лосс по ходу удержания;
  * фильтры максимального спреда и максимальной очереди относительно оборота;
  * частичное исполнение на входе (позиция пропорционально объёму);
  * post-only проверка (лимит не пересекает противоположную сторону).
"""
from __future__ import annotations

import math

import numpy as np
import polars as pl

from src import strict_execution as SE

GRID_MS = SE.GRID_MS
MAX_OB_LAG_MS = SE.MAX_OB_LAG_MS
ENTRY_LAT_MS = SE.ENTRY_LAT_MS
ENTRY_WAIT_MS = SE.ENTRY_WAIT_MS
EXIT_WAIT_MS = SE.EXIT_WAIT_MS
ORDER_USD = SE.ORDER_USD
MAKER_FEE = SE.MAKER_FEE
MAKER_TAKER_FEE = SE.MAKER_TAKER_FEE


def _round_tick(price: float, tick: float) -> float:
    if not tick or tick <= 0:
        return price
    return round(round(price / tick) * tick, 12)


def _limit_price(bid: float, ask: float, b1: float, a1: float, tick: float,
                 kind: str, is_entry: bool, inside_ticks: int = 0,
                 at_mid: bool = False) -> tuple[float, float, bool]:
    """Вернуть (лимит, очередь_впереди, post_only_ok).

    kind: 'short_entry' (продажа), 'long_entry' (покупка),
          'short_exit' (покупка), 'long_exit' (продажа).
    """
    sell = kind in ("short_entry", "long_exit")
    base = ask if sell else bid
    queue_base = a1 if sell else b1
    if tick <= 0 or ask <= bid:
        return base, max(queue_base, 0.0), True
    if at_mid:
        mid = (bid + ask) / 2.0
        lim = _round_tick(mid, tick)
        if sell:
            lim = max(bid + tick, min(ask - tick, lim))
            if lim < bid + tick:
                lim = ask
        else:
            lim = min(ask - tick, max(bid + tick, lim))
            if lim > ask - tick:
                lim = bid
    elif inside_ticks > 0:
        if sell:
            lim = max(bid + tick, ask - inside_ticks * tick)
            if lim < bid + tick:
                lim = ask
        else:
            lim = min(ask - tick, bid + inside_ticks * tick)
            if lim > ask - tick:
                lim = bid
    else:
        lim = base
    if lim <= 0:
        return lim, 0.0, False
    # post-only: продажа не может быть <= бида, покупка не может быть >= аска
    if sell and lim <= bid + 1e-12:
        return lim, 0.0, False
    if (not sell) and lim >= ask - 1e-12:
        return lim, 0.0, False
    queue = max(queue_base, 0.0) if abs(lim - base) <= 1e-12 else 0.0
    return lim, queue, True


def _fill(trades: pl.DataFrame | None, t_from: int, t_to: int, kind: str,
          limit: float, queue: float, qty: float,
          allow_partial: bool = False) -> tuple[int | None, float]:
    """Вернуть (время первого исполнения, доля объёма 0..1)."""
    if trades is None or trades.height == 0:
        return None, 0.0
    ts = trades["ts"].to_numpy().astype(np.int64)
    a = int(np.searchsorted(ts, t_from, side="right"))
    b = int(np.searchsorted(ts, t_to, side="right"))
    if b <= a:
        return None, 0.0
    px = trades["price"].to_numpy()[a:b]
    sz = trades["size"].to_numpy()[a:b].astype(float)
    buy = trades["is_buy"].to_numpy()[a:b]
    if kind in ("short_entry", "long_exit"):       # агрессивные покупки
        mask = buy & (px >= limit)
    else:                                            # агрессивные продажи
        mask = (~buy) & (px <= limit)
    if not mask.any():
        return None, 0.0
    vols = sz[mask]
    csum = np.cumsum(vols)
    need = queue + qty
    if csum[-1] + 1e-12 >= need:
        k_full = int(np.argmax(csum + 1e-12 >= need))
        return int(ts[a:b][mask][k_full]), 1.0
    if allow_partial and csum[-1] > queue + 1e-12:
        frac = min(1.0, max(0.0, (csum[-1] - queue) / max(qty, 1e-12)))
        k_start = int(np.argmax(csum > queue + 1e-12))
        if frac > 0:
            return int(ts[a:b][mask][k_start]), float(frac)
    return None, 0.0


def _turnover_30s(trades: pl.DataFrame | None, ts_ms: int) -> float:
    if trades is None or trades.height == 0:
        return 0.0
    ts = trades["ts"].to_numpy().astype(np.int64)
    a = int(np.searchsorted(ts, ts_ms - 30_000, side="left"))
    b = int(np.searchsorted(ts, ts_ms, side="right"))
    if b <= a:
        return 0.0
    px = trades["price"].to_numpy()[a:b]
    sz = trades["size"].to_numpy()[a:b]
    return float(np.sum(px * sz))


def simulate_variant(symbol: str, ts_ms: int, horizon_sec: int, side: str,
                     trades: pl.DataFrame | None, ob: pl.DataFrame | None,
                     tick: float = 0.0, entry_inside_ticks: int = 0,
                     exit_inside_ticks: int = 0, entry_at_mid: bool = False,
                     exit_at_mid: bool = False, spread_aware_timeout: bool = False,
                     taker_max_spread_bps: float = 40.0,
                     max_extra_exit_stages: int = 2,
                     max_spread_bps: float | None = None,
                     max_queue_ratio: float | None = None,
                     allow_partial: bool = False,
                     take_profit_bps: float | None = None,
                     stop_loss_bps: float | None = None,
                     order_usd: float = ORDER_USD) -> dict:
    res = {"entry_filled": False, "weight": 0.0, "exit_mode": None,
           "net_bps": None, "entry_fill_ts": None, "exit_ts": None,
           "reason": "", "entry_limit": None, "exit_limit": None,
           "entry_bid": None, "entry_ask": None, "entry_b1": None, "entry_a1": None,
           "entry_queue": None, "entry_qty": None, "entry_spread_bps": None,
           "entry_fill_delay_ms": None, "exit_bid": None, "exit_ask": None,
           "exit_queue": None, "exit_spread_bps": None, "exit_stage": None,
           "exit_wait_ms": None, "gross_bps": None, "fee_bps": None,
           "mfe_bps": None, "mae_bps": None}
    snap = SE._book_at(ob, ts_ms)
    if snap is None:
        res["reason"] = "no_ob_at_entry"
        return res
    bid, ask, b1, a1 = snap
    mid = (bid + ask) / 2.0
    spread_bps = (ask - bid) / mid * 1e4
    res.update({"entry_bid": bid, "entry_ask": ask, "entry_b1": b1,
                "entry_a1": a1, "entry_spread_bps": spread_bps})
    if max_spread_bps is not None and spread_bps > max_spread_bps:
        res["reason"] = "spread_too_wide"
        return res
    kind_entry = "short_entry" if side == "short" else "long_entry"
    lim, queue, ok = _limit_price(bid, ask, b1, a1, tick, kind_entry, True,
                                  entry_inside_ticks, entry_at_mid)
    if not ok:
        res["reason"] = "post_only_entry"
        return res
    res["entry_limit"] = lim
    if max_queue_ratio is not None:
        tov = _turnover_30s(trades, ts_ms)
        if tov <= 0 or (queue * lim) / tov > max_queue_ratio:
            res["reason"] = "queue_too_big"
            return res
    qty = order_usd / lim
    res.update({"entry_queue": queue, "entry_qty": qty})
    fill_ts, entry_frac = _fill(trades, ts_ms + ENTRY_LAT_MS,
                                ts_ms + ENTRY_LAT_MS + ENTRY_WAIT_MS,
                                kind_entry, lim, queue, qty, allow_partial)
    if fill_ts is None or entry_frac <= 0:
        res["reason"] = "entry_not_filled"
        return res
    res["entry_filled"] = True
    res["entry_fill_ts"] = fill_ts
    res["entry_fill_delay_ms"] = fill_ts - ts_ms
    res["weight"] = entry_frac
    qty_pos = qty * entry_frac
    # --- тейк-профит / стоп-лосс по сетке 5с после входа ---
    t_horizon = int(math.ceil((fill_ts + horizon_sec * 1000) / GRID_MS) * GRID_MS)
    exit_time_planned = t_horizon
    if take_profit_bps is not None or stop_loss_bps is not None:
        t_scan = int(math.ceil(fill_ts / GRID_MS) * GRID_MS)
        while t_scan < t_horizon:
            s = SE._book_at(ob, t_scan)
            if s is not None:
                b_, a_, _, _ = s
                if side == "short":
                    prof_bps = (1.0 - b_ / lim) * 1e4
                    loss_bps = (a_ / lim - 1.0) * 1e4
                else:
                    prof_bps = (a_ / lim - 1.0) * 1e4
                    loss_bps = (1.0 - b_ / lim) * 1e4
                if take_profit_bps is not None and prof_bps >= take_profit_bps:
                    exit_time_planned = t_scan
                    break
                if stop_loss_bps is not None and loss_bps >= stop_loss_bps:
                    # стоп: принудительный выход по рынку
                    t_force = t_scan
                    snap_f = SE._book_after(ob, t_force)
                    if snap_f is None:
                        res["reason"] = "no_ob_at_stop"
                        return res
                    bf, af, _, _ = snap_f
                    price_f = af if side == "short" else bf
                    gross = ((1.0 - price_f / lim) if side == "short"
                             else (price_f / lim - 1.0))
                    res["gross_bps"] = gross * 1e4
                    res["fee_bps"] = MAKER_TAKER_FEE * 1e4
                    res["net_bps"] = (gross - MAKER_TAKER_FEE) * 1e4
                    res["exit_mode"] = "taker_stop"
                    res["exit_ts"] = t_force
                    res["exit_stage"] = -1
                    res["exit_bid"] = bf; res["exit_ask"] = af
                    res["exit_spread_bps"] = (af - bf) / ((af + bf) / 2) * 1e4
                    res["exit_wait_ms"] = t_force - exit_time_planned
                    return res
            t_scan += GRID_MS
    # --- выход ---
    kind_exit = "short_exit" if side == "short" else "long_exit"
    cur_t = exit_time_planned
    cur_inside = exit_inside_ticks
    for stage in range(1 + max_extra_exit_stages):
        snap_e = SE._book_at(ob, cur_t)
        if snap_e is None:
            # если стакана нет, пробуем следующий снимок после времени выхода
            snap_e = SE._book_after(ob, cur_t)
        if snap_e is None:
            res["reason"] = "no_ob_at_exit"
            return res
        be, ae, b1e, a1e = snap_e
        lim_e, queue_e, ok_e = _limit_price(be, ae, b1e, a1e, tick,
                                            kind_exit, False, cur_inside,
                                            exit_at_mid)
        if not ok_e:
            lim_e, queue_e = (be if side == "short" else ae), (
                b1e if side == "short" else a1e)
        res["exit_limit"] = lim_e
        res.update({"exit_bid": be, "exit_ask": ae, "exit_queue": queue_e,
                    "exit_spread_bps": (ae - be) / ((ae + be) / 2) * 1e4,
                    "exit_stage": stage})
        fill_e_ts, exit_frac = _fill(trades, cur_t, cur_t + EXIT_WAIT_MS,
                                     kind_exit, lim_e, queue_e, qty_pos,
                                     False)
        if fill_e_ts is not None:
            gross = ((1.0 - lim_e / lim) if side == "short"
                     else (lim_e / lim - 1.0))
            res["gross_bps"] = gross * 1e4
            res["fee_bps"] = MAKER_FEE * 1e4
            res["net_bps"] = (gross - MAKER_FEE) * 1e4
            res["exit_mode"] = "maker"
            res["exit_ts"] = fill_e_ts
            res["exit_wait_ms"] = fill_e_ts - exit_time_planned
            return res
        # лимит не исполнился: решаем, выходить ли по рынку или ещё ждать
        t_after = cur_t + EXIT_WAIT_MS
        snap_after = SE._book_after(ob, t_after)
        if spread_aware_timeout and snap_after is not None and stage < max_extra_exit_stages:
            b_after, a_after, _, _ = snap_after
            spr_after = (a_after - b_after) / ((a_after + b_after) / 2) * 1e4
            if spr_after > taker_max_spread_bps:
                cur_t = t_after
                cur_inside = max(cur_inside, 1)
                continue
        if snap_after is None:
            res["reason"] = "no_ob_at_force_exit"
            return res
        bf, af, _, _ = snap_after
        price_f = af if side == "short" else bf
        gross = ((1.0 - price_f / lim) if side == "short"
                 else (price_f / lim - 1.0))
        res["gross_bps"] = gross * 1e4
        res["fee_bps"] = MAKER_TAKER_FEE * 1e4
        res["net_bps"] = (gross - MAKER_TAKER_FEE) * 1e4
        res["exit_mode"] = "taker_timeout"
        res["exit_ts"] = t_after
        res["exit_bid"] = bf; res["exit_ask"] = af
        res["exit_spread_bps"] = (af - bf) / ((af + bf) / 2) * 1e4
        res["exit_wait_ms"] = t_after - exit_time_planned
        return res
    return res
