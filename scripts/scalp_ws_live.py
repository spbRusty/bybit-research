"""Живой WS-контур бумажной торговли.

Слушает Unix-сокет /tmp/scalp_live.sock, куда Rust-коллекторы шлют:
  * публичные сделки Bybit (publicTrade) в реальном времени;
  * снапшоты восстановленного стакана (лучшие bid/ask + размеры) каждые 5с.

Держит окна 10/30/60с и медиану оборота за 30 минут, проверяет триггеры и
условия всех 6 пейперов каждые 5 секунд. Для каждого сигнала ставит в очередь
строгую симуляцию сделки (очередь/объём входа, выход внутри спреда, ожидание
вместо рынка в широкий спред) и через ~5 минут после сигнала фиксирует сделку
в state.json, отправляет ntfy и обновляет дашборд.
"""
from __future__ import annotations

import asyncio
import glob
import json
import math
import os
import statistics
import sys
import time
from collections import defaultdict, deque
from datetime import datetime, timezone
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from config.settings import DATA, MARKET_DATA_DIR, load_toml  # noqa: E402
from src import execution_variants as EV  # noqa: E402
from src import scalp_screen as SC  # noqa: E402
from src import strict_execution as SE  # noqa: E402
from src.instrument_info import can_trade_usd, get_instruments  # noqa: E402

SOCKET_PATH = os.environ.get("SCALP_LIVE_SOCK", "/tmp/scalp_live.sock")
PENDING_FILE = ROOT / "data" / "paper" / "live_pending.json"
GRID_SEC = 5
HORIZON_SEC = 180
EVAL_DELAY_SEC = 300       # ждём завершения входа+выхода (с запасом)
BUF_KEEP_MS = 600_000      # храним сделки/стакан 10 минут
VOL_HIST = 360             # 30 минут по 5с

EXEC = SC.CFG.get("execution", {})
RISK = SC.CFG.get("risk", {})
SIZE_USD = float(EXEC.get("order_usd", 10.0))
EXIT_INSIDE_TICKS = int(EXEC.get("exit_inside_ticks", 1))
SPREAD_AWARE_TIMEOUT = bool(EXEC.get("spread_aware_timeout", True))
TAKER_MAX_SPREAD_BPS = float(EXEC.get("taker_max_spread_bps", 40.0))
MAX_EXTRA_EXIT_STAGES = int(EXEC.get("max_extra_exit_stages", 2))
MAX_QUEUE_RATIO = float(EXEC.get("max_queue_ratio", 1.0))
ALLOW_PARTIAL = bool(EXEC.get("allow_partial", True))
MAX_CONCURRENT = int(RISK.get("max_concurrent_positions", 5))
DAILY_LOSS_PCT = float(RISK.get("daily_loss_limit_pct", 1.0))
MIN_TURNOVER_60S = float(RISK.get("min_turnover_usd_60s", 500.0))

_VERSIONS_CFG = load_toml("scalp_paper_versions.toml").get("versions", {})
VERSIONS = {v: (cfg["state"], cfg["condition"]) for v, cfg in _VERSIONS_CFG.items()}
MAX_CONCURRENT_BY_VERSION = {v: int(cfg.get("max_concurrent", MAX_CONCURRENT))
                             for v, cfg in _VERSIONS_CFG.items()}

trades_buf: dict[str, deque] = defaultdict(deque)
books_buf: dict[str, deque] = defaultdict(deque)
liq_buf: dict[str, deque] = defaultdict(deque)
vol_hist: dict[str, deque] = defaultdict(lambda: deque(maxlen=VOL_HIST))
last_event_ts: dict[str, int] = {}
last_signal_ts: dict[tuple[str, str], int] = {}
pending_count: dict[str, int] = defaultdict(int)
state_locks = {v: asyncio.Lock() for v in VERSIONS}
instruments: dict = {}
pending_items: dict[tuple[str, str, int], dict] = {}
SIGNALS_DIR = ROOT / "data" / "paper" / "live_signals"
_signal_buffer: list[dict] = []
_last_signal_flush = 0


def _atomic_write(path: Path, text: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def _save_pending() -> None:
    PENDING_FILE.parent.mkdir(parents=True, exist_ok=True)
    _atomic_write(PENDING_FILE, json.dumps(list(pending_items.values()), ensure_ascii=False))


def _log_signal(row: dict) -> None:
    _signal_buffer.append(row)
    if len(_signal_buffer) >= 500:
        _flush_signals()


def _flush_signals(force: bool = False) -> None:
    global _last_signal_flush
    now_ms = int(time.time() * 1000)
    if not _signal_buffer:
        _last_signal_flush = now_ms
        return
    if not force and len(_signal_buffer) < 500 and now_ms - _last_signal_flush < 60_000:
        return
    SIGNALS_DIR.mkdir(parents=True, exist_ok=True)
    by_day: dict[str, list[dict]] = defaultdict(list)
    for row in _signal_buffer:
        ds = datetime.fromtimestamp(int(row["ts_ms"]) / 1000, tz=timezone.utc).strftime("%Y-%m-%d")
        by_day[ds].append(row)
    for ds, rows in by_day.items():
        path = SIGNALS_DIR / f"{ds}.parquet"
        df = pl.DataFrame(rows)
        if path.exists():
            try:
                old = pl.read_parquet(path)
                df = pl.concat([old, df], how="diagonal_relaxed")
            except Exception:  # noqa: BLE001
                pass
        tmp = path.with_suffix(".parquet.tmp")
        df.write_parquet(tmp, compression="zstd")
        os.replace(tmp, path)
    _signal_buffer.clear()
    _last_signal_flush = now_ms


def _parse_ts(v) -> int:
    if isinstance(v, (int, float)):
        return int(v)
    return int(datetime.fromisoformat(str(v)).timestamp() * 1000)


def _prune(sym: str, now_ms: int) -> None:
    cut = now_ms - BUF_KEEP_MS
    tb = trades_buf.get(sym)
    if tb:
        while tb and tb[0][0] < cut:
            tb.popleft()
    bb = books_buf.get(sym)
    if bb:
        while bb and bb[0][0] < cut:
            bb.popleft()
    lb = liq_buf.get(sym)
    if lb:
        while lb and lb[0][0] < cut:
            lb.popleft()


def _warmup(now_ms: int) -> None:
    """Подтянуть последние 35 минут сделок из сырых parquet для медианы 30м."""
    cut = now_ms - 35 * 60_000
    dates = sorted({datetime.fromtimestamp(cut / 1000, tz=timezone.utc).strftime("%Y-%m-%d"),
                    datetime.fromtimestamp(now_ms / 1000, tz=timezone.utc).strftime("%Y-%m-%d")})
    files = []
    for d in dates:
        files.extend(glob.glob(str(MARKET_DATA_DIR / "trades" / "linear" / "*" / f"{d}.parquet")))
    if not files:
        return
    try:
        df = (pl.scan_parquet(files, include_file_paths="path")
              .filter(pl.col("ts") >= cut)
              .with_columns(pl.col("path").str.extract(r"/linear/([^/]+)/", 1).alias("symbol"))
              .select(["symbol", "ts", "is_buy", "price", "size"]).collect())
    except Exception as e:  # noqa: BLE001
        print("warmup read error:", e, flush=True)
        return
    print(f"warmup: {df.height} trades for 35 min", flush=True)
    grid_start = (now_ms - 1800_000) // 5000 * 5000
    grid = list(range(grid_start, now_ms + 1, 5000))
    for sym, sub in df.group_by("symbol"):
        s = sym[0] if isinstance(sym, tuple) else sym
        sub = sub.sort("ts")
        ts = sub["ts"].to_numpy()
        px = sub["price"].to_numpy().astype(float)
        sz = sub["size"].to_numpy().astype(float)
        usd = px * sz
        # история для буфера последних 10 минут
        keep_mask = ts >= now_ms - BUF_KEEP_MS
        dq = trades_buf[s]
        for t, b, p, q in zip(ts[keep_mask], sub["is_buy"].to_numpy()[keep_mask],
                              px[keep_mask], sz[keep_mask]):
            dq.append((int(t), bool(b), float(p), float(q)))
        # vol30 на 5с сетке за прошлые 30 минут
        cs = [0.0]
        for x in usd:
            cs.append(cs[-1] + float(x))
        import numpy as np
        hi = np.searchsorted(ts, np.array(grid), side="right")
        lo = np.searchsorted(ts, np.array(grid) - 30_000, side="right")
        cs_arr = np.array(cs)
        vols = cs_arr[hi] - cs_arr[lo]
        h = vol_hist[s]
        for v in vols[:-1]:  # последнюю точку добавим на первом тике
            h.append(float(v))
    # ликвидации за последние 35 минут (для триггера)
    liq_files = []
    for d in dates:
        liq_files.extend(glob.glob(str(MARKET_DATA_DIR / "liquidation" / "linear" / "*" / f"{d}.parquet")))
    if liq_files:
        try:
            ldf = (pl.scan_parquet(liq_files, include_file_paths="path")
                   .filter(pl.col("ts") >= now_ms - 120_000)
                   .with_columns(pl.col("path").str.extract(r"/linear/([^/]+)/", 1).alias("symbol"))
                   .select(["symbol", "ts", "is_sell", "price", "size"]).collect())
            for sym, sub in ldf.group_by("symbol"):
                s_ = sym[0] if isinstance(sym, tuple) else sym
                dq = liq_buf[s_]
                for t, is_sell, p, q in zip(sub["ts"].to_numpy(), sub["is_sell"].to_numpy(),
                                            sub["price"].to_numpy(), sub["size"].to_numpy()):
                    dq.append((int(t), bool(is_sell), float(p), float(q)))
        except Exception as e:  # noqa: BLE001
            print("warmup liq error:", e, flush=True)


def _book_at(sym: str, ts_ms: int):
    bb = books_buf.get(sym)
    if not bb:
        return None
    # последний снимок с ts <= ts_ms (лаг <= 5с)
    best = None
    for item in reversed(bb):
        if item[0] <= ts_ms:
            best = item
            break
    if best is None or ts_ms - best[0] > 5000:
        return None
    return best


def _last_price_before(dq: deque, ts_ms: int):
    for t, _b, p, _s in reversed(dq):
        if t <= ts_ms:
            return p
    return None


def _window_stats(dq: deque, now_ms: int, win_ms: int):
    vol = 0.0
    buy = 0.0
    sell = 0.0
    cnt = 0
    cut = now_ms - win_ms
    for t, is_buy, p, sz in reversed(dq):
        if t <= cut:
            break
        u = p * sz
        vol += u
        cnt += 1
        if is_buy:
            buy += u
        else:
            sell += u
    return vol, buy, sell, cnt


def _liq_total(dq: deque, now_ms: int, win_ms: int = 30_000) -> float:
    tot = 0.0
    cut = now_ms - win_ms
    for t, _is_sell, p, sz in reversed(dq):
        if t <= cut:
            break
        tot += p * sz
    return tot


def _version_condition(ver: str, feats: dict) -> bool:
    a = feats["absorption30"]
    sp = feats["spread_bps"]
    if not (math.isfinite(a) and math.isfinite(sp)):
        return False
    if ver == "v1":
        return a > 1.56595 and sp > 19.9667
    if ver == "v2":
        return a > 1.56595 and sp > 19.9667 and feats["rel_vol30"] > 10.387514
    if ver == "v3":
        return a > 1.56595 and sp > 23.6015
    if ver == "v4":
        return sp > 20.3459
    if ver == "v5":
        return a > 0.369415 and sp > 19.9667
    if ver == "v6":
        return a > 0.369415 and sp > 23.6015
    if ver == "v7":
        return a > 0.369415 and sp > 14.93
    if ver == "v8":
        return sp > 14.93
    return False


def _risk_ok(ver: str, sym: str, ts_ms: int) -> bool:
    path = ROOT / VERSIONS[ver][0]
    try:
        st = json.loads(path.read_text())
    except Exception:  # noqa: BLE001
        return False
    trades = st.get("trades") or []
    horizon_ms = HORIZON_SEC * 1000
    active = 0
    today_pnl = 0.0
    day = ts_ms // 86_400_000
    for t in trades:
        try:
            tts = int(datetime.fromisoformat(t["ts"]).timestamp() * 1000)
        except Exception:  # noqa: BLE001
            continue
        if tts + int(t.get("horizon_sec", HORIZON_SEC)) * 1000 > ts_ms:
            active += 1
        if tts // 86_400_000 == day:
            today_pnl += float(t.get("pnl_usd") or 0.0)
    limit = MAX_CONCURRENT_BY_VERSION.get(ver, MAX_CONCURRENT)
    if active + pending_count[ver] >= limit:
        return False
    balance = float(st.get("balance") or 200.0)
    day_start = balance - today_pnl
    if day_start > 0 and today_pnl <= -(DAILY_LOSS_PCT / 100.0) * day_start - 1e-12:
        return False
    if ts_ms - last_signal_ts.get((ver, sym), -10**18) < 300_000:
        return False
    return True


async def _apply_trade(ver: str, sym: str, ts_ms: int, res: dict, tick: float) -> None:
    net_bps = float(res["net_bps"])
    weight = max(float(res.get("weight") or 1.0), 0.0)
    if weight <= 0:
        return
    pnl = SIZE_USD * net_bps / 1e4 * weight
    path = ROOT / VERSIONS[ver][0]
    async with state_locks[ver]:
        st = json.loads(path.read_text())
        st["balance"] = round(float(st["balance"]) + pnl, 4)
        st["pnl"] = round(float(st.get("pnl") or 0.0) + pnl, 4)
        st["trade_count"] = int(st.get("trade_count") or 0) + 1
        st["win_count"] = int(st.get("win_count") or 0) + int(net_bps > 0)
        tr = {
            "ts": datetime.fromtimestamp(ts_ms / 1000, tz=timezone.utc).isoformat(),
            "symbol": sym, "model": "maker_maker", "side": "short",
            "horizon_sec": HORIZON_SEC, "net_bps": round(net_bps, 3),
            "pnl_usd": round(pnl, 4), "fill_weight": round(weight, 4),
            "exit_mode": res.get("exit_mode"), "balance_after": st["balance"],
        }
        st["trades"] = (list(st.get("trades") or []) + [tr])[-500:]
        st["processed_until"] = max(int(st.get("processed_until") or 0), ts_ms)
        lt = dict(st.get("last_ts") or {})
        lt[sym] = ts_ms
        st["last_ts"] = lt
        _atomic_write(path, json.dumps(st, ensure_ascii=False, indent=1))
        with open(path.parent / "trades.jsonl", "a") as f:
            f.write(json.dumps(tr, ensure_ascii=False) + "\n")


async def _eval_pending(ver: str, sym: str, ts_ms: int, tick: float,
                        feats: dict | None = None) -> None:
    base = {"ts_ms": ts_ms, "symbol": sym, "version": ver,
            "absorption30": (feats or {}).get("absorption30"),
            "spread_bps": (feats or {}).get("spread_bps"),
            "rel_vol30": (feats or {}).get("rel_vol30"),
            "cvd30": (feats or {}).get("cvd30"),
            "ret30_bps": (feats or {}).get("ret30_bps"),
            "vol60_usd": (feats or {}).get("vol60_usd"),
            "liq_total_usd_30s": (feats or {}).get("liq_total_usd_30s"),
            "accepted": True, "skip_reason": "", "entry_filled": False,
            "exit_mode": "", "net_bps": None, "fill_weight": None, "reason": ""}
    try:
        delay = max(0.0, (ts_ms + EVAL_DELAY_SEC * 1000 - int(time.time() * 1000)) / 1000.0)
        await asyncio.sleep(delay)
        # копируем буферы, чтобы не зависеть от их чистки
        tr_list = [(t, b, p, s) for (t, b, p, s) in list(trades_buf.get(sym, []))
                   if ts_ms - 2000 <= t <= ts_ms + EVAL_DELAY_SEC * 1000 + 5000]
        ob_list = [(t, bid, ask, b1, a1) for (t, bid, ask, b1, a1) in list(books_buf.get(sym, []))
                   if ts_ms - 2000 <= t <= ts_ms + EVAL_DELAY_SEC * 1000 + 5000]
        if not tr_list or not ob_list:
            # после рестарта/потери буфера — читаем сырые parquet за этот день
            tr_df, ob_df = SE.load_market_slice(sym, SE.dates_for_ts(ts_ms))
            if tr_df is None or ob_df is None:
                base["reason"] = "no_market_data"
                _log_signal(base)
                return
        else:
            tr_df = pl.DataFrame({
                "ts": [x[0] for x in tr_list], "is_buy": [x[1] for x in tr_list],
                "price": [x[2] for x in tr_list], "size": [x[3] for x in tr_list]})
            ob_df = pl.DataFrame({
                "timestamp_ms": [x[0] for x in ob_list],
                "best_bid": [x[1] for x in ob_list], "best_ask": [x[2] for x in ob_list],
                "bid_sz_1": [x[3] for x in ob_list], "ask_sz_1": [x[4] for x in ob_list],
                "gap_detected": [False] * len(ob_list)})
        # если в буфере нет стакана на момент сигнала (например, после рестарта),
        # добираем сырые данные за день
        if ob_df is None or SE._book_at(ob_df, ts_ms) is None:
            raw_tr, raw_ob = SE.load_market_slice(sym, SE.dates_for_ts(ts_ms))
            if raw_tr is None or raw_ob is None:
                base["reason"] = "no_market_data"
                _log_signal(base)
                return
            tr_df, ob_df = raw_tr, raw_ob
        res = EV.simulate_variant(
            sym, ts_ms, HORIZON_SEC, "short", tr_df, ob_df, tick=tick,
            entry_inside_ticks=0, exit_inside_ticks=EXIT_INSIDE_TICKS,
            spread_aware_timeout=SPREAD_AWARE_TIMEOUT,
            taker_max_spread_bps=TAKER_MAX_SPREAD_BPS,
            max_extra_exit_stages=MAX_EXTRA_EXIT_STAGES,
            max_queue_ratio=MAX_QUEUE_RATIO, allow_partial=ALLOW_PARTIAL,
            order_usd=SIZE_USD)
        base["entry_filled"] = bool(res.get("entry_filled"))
        base["reason"] = res.get("reason") or ""
        if res.get("entry_filled") and res.get("net_bps") is not None:
            base["exit_mode"] = res.get("exit_mode") or ""
            base["net_bps"] = float(res["net_bps"])
            base["fill_weight"] = float(res.get("weight") or 1.0)
            base["reason"] = "ok"
            await _apply_trade(ver, sym, ts_ms, res, tick)
        _log_signal(base)
    except Exception as e:  # noqa: BLE001
        print(f"pending eval error {ver} {sym}: {e}", flush=True)
        base["reason"] = "error"
        _log_signal(base)


async def _run_pending(item: dict) -> None:
    ver, sym, ts_ms, tick = item["version"], item["symbol"], int(item["ts_ms"]), float(item["tick"])
    key = (ver, sym, ts_ms)
    try:
        await _eval_pending(ver, sym, ts_ms, tick, item.get("feats"))
    finally:
        pending_items.pop(key, None)
        pending_count[ver] = max(0, pending_count[ver] - 1)
        _save_pending()


def _on_signal(ver: str, sym: str, ts_ms: int, tick: float, feats: dict | None = None) -> None:
    if not _risk_ok(ver, sym, ts_ms):
        _log_signal({"ts_ms": ts_ms, "symbol": sym, "version": ver,
                     "absorption30": (feats or {}).get("absorption30"),
                     "spread_bps": (feats or {}).get("spread_bps"),
                     "rel_vol30": (feats or {}).get("rel_vol30"),
                     "cvd30": (feats or {}).get("cvd30"),
                     "ret30_bps": (feats or {}).get("ret30_bps"),
                     "vol60_usd": (feats or {}).get("vol60_usd"),
                     "liq_total_usd_30s": (feats or {}).get("liq_total_usd_30s"),
                     "accepted": False, "skip_reason": "risk",
                     "entry_filled": False, "exit_mode": "", "net_bps": None,
                     "fill_weight": None, "reason": ""})
        return
    key = (ver, sym, ts_ms)
    if key in pending_items:
        return
    item = {"version": ver, "symbol": sym, "ts_ms": ts_ms, "tick": tick,
            "feats": feats or {}}
    pending_items[key] = item
    last_signal_ts[(ver, sym)] = ts_ms
    pending_count[ver] += 1
    _save_pending()
    asyncio.create_task(_run_pending(item))


def _tick(now_ms: int) -> None:
    syms = set(trades_buf) | set(books_buf) | set(liq_buf)
    for sym in list(syms):
        _prune(sym, now_ms)
        tb = trades_buf.get(sym)
        book = _book_at(sym, now_ms)
        if book is None:
            # всё равно двигаем историю оборота, чтобы не было дыр
            vol30 = _window_stats(tb, now_ms, 30_000)[0] if tb else 0.0
            vol_hist[sym].append(vol30)
            continue
        bts, bid, ask, b1, a1 = book
        mid = (bid + ask) / 2.0
        if mid <= 0:
            vol_hist[sym].append(0.0)
            continue
        vol30, buy30, sell30, _ = (_window_stats(tb, now_ms, 30_000) if tb
                                   else (0.0, 0.0, 0.0, 0))
        h = vol_hist[sym]
        med30 = statistics.median(h) if len(h) >= 36 else float("nan")
        h.append(vol30)
        if not tb:
            continue
        last_px = _last_price_before(tb, now_ms)
        px30 = _last_price_before(tb, now_ms - 30_000)
        if last_px is None or px30 is None or px30 <= 0:
            continue
        spread_bps = (ask - bid) / mid * 1e4
        cvd30 = (buy30 - sell30) / vol30 if vol30 > 0 else float("nan")
        ret30 = (last_px / px30 - 1.0) * 1e4
        rel30 = vol30 / med30 if med30 and med30 > 0 else float("nan")
        absorption30 = (abs(cvd30) * rel30 / (abs(ret30) + 1.0)
                        if math.isfinite(cvd30) and math.isfinite(rel30) else float("nan"))
        vol60 = _window_stats(tb, now_ms, 60_000)[0]
        liq_tot = _liq_total(liq_buf.get(sym, deque()), now_ms, 30_000)
        trigger = ((math.isfinite(rel30) and rel30 > 2.5)
                   or (liq_tot > 0.0)
                   or (math.isfinite(cvd30) and abs(cvd30) > 0.6)
                   or (math.isfinite(ret30) and abs(ret30) > 10.0))
        if not trigger:
            continue
        if now_ms - last_event_ts.get(sym, -10**18) < 300_000:
            continue
        last_event_ts[sym] = now_ms
        if vol60 < MIN_TURNOVER_60S:
            continue
        feats = {"absorption30": absorption30, "spread_bps": spread_bps,
                 "rel_vol30": rel30, "cvd30": cvd30, "ret30_bps": ret30,
                 "vol60_usd": vol60, "liq_total_usd_30s": liq_tot}
        info = instruments.get(sym)
        if not info or info.get("status") != "Trading":
            continue
        ok, _ = can_trade_usd(sym, mid, SIZE_USD, instruments)
        if not ok:
            continue
        tick = float(info.get("tick_size") or 0.0)
        for ver in VERSIONS:
            if _version_condition(ver, feats):
                _on_signal(ver, sym, now_ms, tick, feats)


def _process_message(msg: dict, now_ms: int) -> None:
    topic = msg.get("topic", "")
    if topic.startswith("publicTrade."):
        sym = topic[len("publicTrade."):]
        arr = msg.get("data") or []
        dq = trades_buf[sym]
        for d in arr:
            try:
                ts = int(d.get("T") or msg.get("ts") or now_ms)
                dq.append((ts, d.get("S") == "Buy",
                           float(d.get("p")), float(d.get("v"))))
            except Exception:  # noqa: BLE001
                pass
    elif topic.startswith("allLiquidation."):
        sym = topic[len("allLiquidation."):]
        arr = msg.get("data") or []
        dq = liq_buf[sym]
        for d in arr:
            try:
                ts = int(d.get("T") or msg.get("ts") or now_ms)
                dq.append((ts, d.get("S") == "Sell",
                           float(d.get("p")), float(d.get("v"))))
            except Exception:  # noqa: BLE001
                pass
    elif topic == "orderbook.snap":
        sym = msg.get("s")
        if not sym:
            return
        try:
            ts = int(msg["ts"]); bid = float(msg["bid"]); ask = float(msg["ask"])
            b1 = float(msg.get("b1") or 0.0); a1 = float(msg.get("a1") or 0.0)
        except Exception:  # noqa: BLE001
            return
        if bid <= 0 or ask <= 0 or ask < bid:
            return
        books_buf[sym].append((ts, bid, ask, b1, a1))


async def _handle_client(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
    print("collector connected", flush=True)
    try:
        while True:
            line = await reader.readline()
            if not line:
                break
            try:
                msg = json.loads(line)
            except Exception:  # noqa: BLE001
                continue
            try:
                _process_message(msg, int(time.time() * 1000))
            except Exception as e:  # noqa: BLE001
                print("message error:", e, flush=True)
    except Exception as e:  # noqa: BLE001
        print("client error:", e, flush=True)
    finally:
        try:
            writer.close()
            await writer.wait_closed()
        except Exception:  # noqa: BLE001
            pass


async def _tick_loop() -> None:
    n_ticks = 0
    while True:
        now_ms = int(time.time() * 1000)
        next_ms = (now_ms // (GRID_SEC * 1000) + 1) * (GRID_SEC * 1000)
        await asyncio.sleep(max(0.0, (next_ms - now_ms) / 1000.0))
        t0 = time.time()
        try:
            _tick(next_ms)
        except Exception as e:  # noqa: BLE001
            print("tick error:", e, flush=True)
        dt = time.time() - t0
        if dt > 1.0:
            print(f"tick slow: {dt:.2f}s symbols={len(trades_buf)}", flush=True)
        try:
            _flush_signals()
        except Exception as e:  # noqa: BLE001
            print("signal flush error:", e, flush=True)
        n_ticks += 1
        if n_ticks % 12 == 0:
            print(f"live: syms={len(trades_buf)} books={len(books_buf)} "
                  f"pending={dict(pending_count)}", flush=True)


async def main() -> int:
    global instruments
    try:
        instruments = get_instruments()
    except Exception:  # noqa: BLE001
        instruments = {}
    _warmup(int(time.time() * 1000))
    # восстановить ожидающие сигналы после рестарта
    try:
        saved = json.loads(PENDING_FILE.read_text()) if PENDING_FILE.exists() else []
    except Exception:  # noqa: BLE001
        saved = []
    now_ms = int(time.time() * 1000)
    for item in saved:
        try:
            ver = item["version"]; sym = item["symbol"]; ts_ms = int(item["ts_ms"])
            key = (ver, sym, ts_ms)
            if ver not in VERSIONS or key in pending_items:
                continue
            pending_items[key] = item
            pending_count[ver] += 1
            asyncio.create_task(_run_pending(item))
        except Exception:  # noqa: BLE001
            pass
    if pending_items:
        print(f"restored pending: {len(pending_items)}", flush=True)
    sock = Path(SOCKET_PATH)
    if sock.exists():
        try:
            sock.unlink()
        except OSError:
            pass
    server = await asyncio.start_unix_server(_handle_client, path=str(sock),
                                            limit=16 * 1024 * 1024)
    print(f"scalp_ws_live: listening {SOCKET_PATH}; symbols_warm={len(trades_buf)}", flush=True)
    asyncio.create_task(_tick_loop())
    async with server:
        await server.serve_forever()
    return 0


if __name__ == "__main__":
    try:
        sys.exit(asyncio.run(main()))
    except KeyboardInterrupt:
        pass
