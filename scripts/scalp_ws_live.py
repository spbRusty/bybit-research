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
ENTRY_INSIDE_BY_VERSION = {v: int(cfg.get("entry_inside_ticks", 0))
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
TRADES_LOG_DIR = ROOT / "data" / "paper" / "live_trades"
PATHS_DIR = ROOT / "data" / "paper" / "live_paths"
_signal_buffer: list[dict] = []
_trade_buffer: list[dict] = []
_path_buffer: list[dict] = []
_last_signal_flush = 0
spread_hist: dict[str, deque] = defaultdict(lambda: deque(maxlen=720))
depth_hist: dict[str, deque] = defaultdict(lambda: deque(maxlen=360))
liq_hist: dict[str, deque] = defaultdict(lambda: deque(maxlen=360))
imb5_hist: dict[str, deque] = defaultdict(lambda: deque(maxlen=7))
prev_b1: dict[str, float] = {}
prev_a1: dict[str, float] = {}
prev_imb5: dict[str, float] = {}


def _atomic_write(path: Path, text: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def _save_pending() -> None:
    PENDING_FILE.parent.mkdir(parents=True, exist_ok=True)
    _atomic_write(PENDING_FILE, json.dumps(list(pending_items.values()), ensure_ascii=False))


def _log_signal(row: dict) -> None:
    _signal_buffer.append(row)
    if len(_signal_buffer) + len(_trade_buffer) + len(_path_buffer) >= 500:
        _flush_signals(force=True)


def _log_trade(row: dict) -> None:
    _trade_buffer.append(row)


def _log_path(row: dict) -> None:
    _path_buffer.append(row)


def _flush_one(directory: Path, buf: list[dict], ts_key: str = "ts_ms") -> None:
    if not buf:
        return
    directory.mkdir(parents=True, exist_ok=True)
    by_day: dict[str, list[dict]] = defaultdict(list)
    for row in buf:
        ds = datetime.fromtimestamp(int(row[ts_key]) / 1000, tz=timezone.utc).strftime("%Y-%m-%d")
        by_day[ds].append(row)
    for ds, rows in by_day.items():
        path = directory / f"{ds}.parquet"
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
    buf.clear()


def _flush_signals(force: bool = False) -> None:
    global _last_signal_flush
    now_ms = int(time.time() * 1000)
    total = len(_signal_buffer) + len(_trade_buffer) + len(_path_buffer)
    if total == 0:
        _last_signal_flush = now_ms
        return
    if not force and total < 500 and now_ms - _last_signal_flush < 60_000:
        return
    _flush_one(SIGNALS_DIR, _signal_buffer)
    _flush_one(TRADES_LOG_DIR, _trade_buffer)
    _flush_one(PATHS_DIR, _path_buffer)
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


def _read_balance(ver: str) -> float | None:
    try:
        st = json.loads((ROOT / VERSIONS[ver][0]).read_text())
        return float(st.get("balance") or 0.0)
    except Exception:  # noqa: BLE001
        return None


def _account_context(ver: str, ts_ms: int) -> dict:
    try:
        st = json.loads((ROOT / VERSIONS[ver][0]).read_text())
    except Exception:  # noqa: BLE001
        return {}
    trades = st.get("trades") or []
    active = 0; today_pnl = 0.0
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
    bal = float(st.get("balance") or 200.0)
    return {"account_balance": bal, "open_positions": active,
            "day_pnl": round(today_pnl, 4),
            "day_start_balance": round(bal - today_pnl, 4)}


def _path_row(ver: str, sym: str, ts_ms: int, ob_df, tr_df) -> dict:
    import numpy as np
    offsets = list(range(0, 300_001, 5000))
    bids, asks, b1s, a1s, vols = [], [], [], [], []
    ob_ts = ob_df["timestamp_ms"].to_numpy().astype(np.int64) if ob_df is not None and ob_df.height else np.array([], dtype=np.int64)
    tr_ts = tr_df["ts"].to_numpy().astype(np.int64) if tr_df is not None and tr_df.height else np.array([], dtype=np.int64)
    for off in offsets:
        t = ts_ms + off
        bid = ask = b1 = a1 = None
        if len(ob_ts):
            i = int(np.searchsorted(ob_ts, t, side="right")) - 1
            if i >= 0 and t - int(ob_ts[i]) <= 5000:
                row = ob_df.row(i, named=True)
                bid = float(row["best_bid"]); ask = float(row["best_ask"])
                b1 = float(row["bid_sz_1"]); a1 = float(row["ask_sz_1"])
        vol = 0.0
        if len(tr_ts):
            a = int(np.searchsorted(tr_ts, t, side="left"))
            b = int(np.searchsorted(tr_ts, t + 5000, side="left"))
            if b > a:
                sub = tr_df.slice(a, b - a)
                vol = float((sub["price"] * sub["size"]).sum())
        bids.append(bid); asks.append(ask); b1s.append(b1); a1s.append(a1); vols.append(vol)
    return {"ts_ms": ts_ms, "symbol": sym, "version": ver,
            "offsets_ms": offsets, "bids": bids, "asks": asks,
            "b1": b1s, "a1": a1s, "vol5s_usd": vols}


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
    base = {"ts_ms": ts_ms, "symbol": sym, "version": ver}
    base.update(feats or {})
    base.update({"accepted": True, "skip_reason": "", "entry_filled": False,
                 "exit_mode": "", "net_bps": None, "fill_weight": None, "reason": ""})
    try:
        delay = max(0.0, (ts_ms + EVAL_DELAY_SEC * 1000 - int(time.time() * 1000)) / 1000.0)
        await asyncio.sleep(delay)
        # копируем буферы, чтобы не зависеть от их чистки
        tr_list = [(t, b, p, s) for (t, b, p, s) in list(trades_buf.get(sym, []))
                   if ts_ms - 2000 <= t <= ts_ms + EVAL_DELAY_SEC * 1000 + 5000]
        ob_list = [x for x in list(books_buf.get(sym, []))
                   if ts_ms - 2000 <= x[0] <= ts_ms + EVAL_DELAY_SEC * 1000 + 5000]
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
            entry_inside_ticks=ENTRY_INSIDE_BY_VERSION.get(ver, 0),
            exit_inside_ticks=EXIT_INSIDE_TICKS,
            spread_aware_timeout=SPREAD_AWARE_TIMEOUT,
            taker_max_spread_bps=TAKER_MAX_SPREAD_BPS,
            max_extra_exit_stages=MAX_EXTRA_EXIT_STAGES,
            max_queue_ratio=MAX_QUEUE_RATIO, allow_partial=ALLOW_PARTIAL,
            order_usd=SIZE_USD)
        base["entry_filled"] = bool(res.get("entry_filled"))
        base["reason"] = res.get("reason") or ""
        for k, v in res.items():
            if k not in ("entry_filled", "reason", "net_bps", "weight", "exit_mode"):
                base[k] = v
        # путь цены на 5 минут вперёд (шаг 5с) для принятого сигнала
        try:
            _log_path(_path_row(ver, sym, ts_ms, ob_df, tr_df))
        except Exception:  # noqa: BLE001
            pass
        if res.get("entry_filled") and res.get("net_bps") is not None:
            base["exit_mode"] = res.get("exit_mode") or ""
            base["net_bps"] = float(res["net_bps"])
            base["fill_weight"] = float(res.get("weight") or 1.0)
            base["reason"] = "ok"
            await _apply_trade(ver, sym, ts_ms, res, tick)
            tr_row = dict(base)
            tr_row["balance_after"] = _read_balance(ver)
            _log_trade(tr_row)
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
    feats = dict(feats or {})
    feats.update(_account_context(ver, ts_ms))
    if not _risk_ok(ver, sym, ts_ms):
        row = {"ts_ms": ts_ms, "symbol": sym, "version": ver}
        row.update(feats)
        row.update({"accepted": False, "skip_reason": "risk",
                    "entry_filled": False, "exit_mode": "", "net_bps": None,
                    "fill_weight": None, "reason": ""})
        _log_signal(row)
        return
    key = (ver, sym, ts_ms)
    if key in pending_items:
        return
    item = {"version": ver, "symbol": sym, "ts_ms": ts_ms, "tick": tick,
            "feats": feats}
    pending_items[key] = item
    last_signal_ts[(ver, sym)] = ts_ms
    pending_count[ver] += 1
    _save_pending()
    asyncio.create_task(_run_pending(item))


def _window_vwap(dq: deque, now_ms: int, win_ms: int) -> float:
    cut = now_ms - win_ms
    usd = 0.0; sz = 0.0
    for t, _b, p, q in reversed(dq):
        if t <= cut:
            break
        usd += p * q; sz += q
    return usd / sz if sz > 0 else float("nan")


def _big_stats(dq: deque, now_ms: int, win_ms: int = 30_000) -> tuple:
    cut = now_ms - win_ms
    vol = 0.0; bb = 0.0; bs = 0.0
    last_trade = None; last_big = None
    for t, is_buy, p, q in reversed(dq):
        if t > now_ms:
            continue
        if last_trade is None:
            last_trade = t
        u = p * q
        if t <= cut:
            break
        vol += u
        if u >= 10_000.0:
            if last_big is None:
                last_big = t
            if is_buy:
                bb += u
            else:
                bs += u
    big = bb + bs
    return ((big / vol if vol > 0 else float("nan")),
            ((bb - bs) / big if big > 0 else float("nan")),
            (now_ms - last_trade) / 1000.0 if last_trade is not None else float("nan"),
            (now_ms - last_big) / 1000.0 if last_big is not None else float("nan"))


def _liq_stats(dq: deque, now_ms: int, win_ms: int = 30_000) -> tuple:
    cut = now_ms - win_ms
    buy = 0.0; sell = 0.0
    for t, is_sell, p, q in reversed(dq):
        if t <= cut:
            break
        if t > now_ms:
            continue
        u = p * q
        if is_sell:
            sell += u
        else:
            buy += u
    tot = buy + sell
    imb = (buy - sell) / tot if tot > 0 else float("nan")
    return buy, sell, tot, imb


def _tick(now_ms: int) -> None:
    syms = set(trades_buf) | set(books_buf) | set(liq_buf)
    for sym in list(syms):
        _prune(sym, now_ms)
        tb = trades_buf.get(sym)
        book = _book_at(sym, now_ms)
        if book is None:
            vol30 = _window_stats(tb, now_ms, 30_000)[0] if tb else 0.0
            vol_hist[sym].append(vol30)
            continue
        bts, bid, ask, b1, a1, b5, a5, b10, a10, d5_usd = book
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
        liq_buy, liq_sell, liq_tot, liq_imb = _liq_stats(liq_buf.get(sym, deque()), now_ms)
        trigger_rel = math.isfinite(rel30) and rel30 > 2.5
        trigger_liq = liq_tot > 0.0
        trigger_cvd = math.isfinite(cvd30) and abs(cvd30) > 0.6
        trigger_ret = math.isfinite(ret30) and abs(ret30) > 10.0
        # обновляем истории стакана/ликвидаций на каждом тике
        spread_hist[sym].append(spread_bps)
        depth_hist[sym].append(d5_usd)
        liq_hist[sym].append(liq_tot)
        imb5 = ((b5 - a5) / (b5 + a5)) if (b5 + a5) > 0 else float("nan")
        imb_chg5 = imb5 - prev_imb5[sym] if sym in prev_imb5 else float("nan")
        hist5 = imb5_hist[sym]
        imb_chg30 = imb5 - hist5[-6] if len(hist5) >= 6 else float("nan")
        hist5.append(imb5)
        d5_30 = depth_hist[sym][-6] if len(depth_hist[sym]) >= 6 else float("nan")
        depth_chg = ((d5_usd / d5_30 - 1.0) * 100.0) if d5_30 and d5_30 > 0 else float("nan")
        med_spread = statistics.median(spread_hist[sym]) if len(spread_hist[sym]) >= 36 else float("nan")
        spread_rel = spread_bps / med_spread if med_spread and med_spread > 0 else float("nan")
        med_depth = statistics.median(depth_hist[sym]) if len(depth_hist[sym]) >= 36 else float("nan")
        rel_depth5 = d5_usd / med_depth if med_depth and med_depth > 0 else float("nan")
        b1_chg = ((b1 / prev_b1[sym] - 1.0) * 100.0) if prev_b1.get(sym, 0) > 0 else float("nan")
        a1_chg = ((a1 / prev_a1[sym] - 1.0) * 100.0) if prev_a1.get(sym, 0) > 0 else float("nan")
        med_liq = statistics.median(liq_hist[sym]) if len(liq_hist[sym]) >= 36 else float("nan")
        liq_rel = liq_tot / med_liq if med_liq and med_liq > 0 else float("nan")
        prev_b1[sym] = b1; prev_a1[sym] = a1; prev_imb5[sym] = imb5
        if not (trigger_rel or trigger_liq or trigger_cvd or trigger_ret):
            continue
        if now_ms - last_event_ts.get(sym, -10**18) < 300_000:
            continue
        last_event_ts[sym] = now_ms
        if vol60 < MIN_TURNOVER_60S:
            continue
        info = instruments.get(sym)
        if not info or info.get("status") != "Trading":
            continue
        ok, _ = can_trade_usd(sym, mid, SIZE_USD, instruments)
        if not ok:
            continue
        tick = float(info.get("tick_size") or 0.0)
        # полный снимок признаков на момент сигнала
        vol10, buy10, sell10, cnt10 = _window_stats(tb, now_ms, 10_000)
        _, buy60, sell60, _ = _window_stats(tb, now_ms, 60_000)
        cnt30 = _window_stats(tb, now_ms, 30_000)[3]
        last10 = _last_price_before(tb, now_ms - 10_000)
        last60 = _last_price_before(tb, now_ms - 60_000)
        ret10 = (last_px / last10 - 1.0) * 1e4 if last10 and last10 > 0 else float("nan")
        ret60 = (last_px / last60 - 1.0) * 1e4 if last60 and last60 > 0 else float("nan")
        vwap30 = _window_vwap(tb, now_ms, 30_000)
        vwap_dev = ((last_px - vwap30) / vwap30 * 1e4) if math.isfinite(vwap30) and vwap30 > 0 else float("nan")
        cvd10 = (buy10 - sell10) / vol10 if vol10 > 0 else float("nan")
        cvd60 = (buy60 - sell60) / vol60 if vol60 > 0 else float("nan")
        big_share, big_cvd, since_tr, since_big = _big_stats(tb, now_ms)
        micro = (((bid * a1 + ask * b1) / (b1 + a1) - mid) / mid * 1e4
                 if (b1 + a1) > 0 else float("nan"))
        imb1 = (b1 - a1) / (b1 + a1) if (b1 + a1) > 0 else float("nan")
        imb10 = (b10 - a10) / (b10 + a10) if (b10 + a10) > 0 else float("nan")
        triggers = [n for n, v in (("relvol", trigger_rel), ("liq", trigger_liq),
                                   ("cvd", trigger_cvd), ("ret", trigger_ret)) if v]
        feats = {
            "side": "short", "horizon_sec": HORIZON_SEC,
            "triggers": ",".join(triggers),
            "tr_vol_usd_10s": vol10, "tr_vol_usd_30s": vol30, "tr_vol_usd_60s": vol60,
            "tr_rel_vol_30s": rel30, "tr_cvd_10s": cvd10, "tr_cvd_30s": cvd30,
            "tr_cvd_60s": cvd60, "tr_count_10s": cnt10, "tr_count_30s": cnt30,
            "tr_avg_usd_10s": vol10 / cnt10 if cnt10 > 0 else float("nan"),
            "tr_ret_10s_bps": ret10, "tr_ret_30s_bps": ret30, "tr_ret_60s_bps": ret60,
            "tr_vwap_dev_30s_bps": vwap_dev, "tr_absorption_30s": absorption30,
            "tr_big_share_30s": big_share, "tr_big_cvd_30s": big_cvd,
            "tr_since_trade_sec": since_tr, "tr_since_big_sec": since_big,
            "liq_buy_usd_30s": liq_buy, "liq_sell_usd_30s": liq_sell,
            "liq_total_usd_30s": liq_tot, "liq_imb_30s": liq_imb, "liq_rel_30s": liq_rel,
            "ob_spread_bps": spread_bps, "ob_microprice_bps": micro,
            "ob_imbalance_1": imb1, "ob_imbalance_5": imb5, "ob_imbalance_10": imb10,
            "ob_rel_depth_5": rel_depth5, "ob_imb_chg_5s": imb_chg5,
            "ob_imb_chg_30s": imb_chg30, "ob_depth_chg_5_30s_pct": depth_chg,
            "ob_spread_rel_60m": spread_rel, "ob_b1_chg_5s_pct": b1_chg,
            "ob_a1_chg_5s_pct": a1_chg, "hour_utc": (now_ms // 3_600_000) % 24,
            "ob_bid": bid, "ob_ask": ask, "ob_mid": mid, "ob_b1": b1, "ob_a1": a1,
            "ob_b5": b5, "ob_a5": a5, "ob_b10": b10, "ob_a10": a10,
            "ob_depth_usd5": d5_usd,
            "queue_notional_usd": (a1 * ask if "short" else b1 * bid),
            "queue_to_turnover_30s": (a1 * ask / vol30) if vol30 > 0 else None,
            "tick_size": tick, "qty_step": info.get("qty_step"),
            "min_order_qty": info.get("min_order_qty"),
            "min_notional": info.get("min_notional"),
            "absorption30": absorption30, "spread_bps": spread_bps, "rel_vol30": rel30,
        }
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
            b5 = float(msg.get("b5") or 0.0); a5 = float(msg.get("a5") or 0.0)
            b10 = float(msg.get("b10") or 0.0); a10 = float(msg.get("a10") or 0.0)
            d5 = float(msg.get("d5_usd") or 0.0)
        except Exception:  # noqa: BLE001
            return
        if bid <= 0 or ask <= 0 or ask < bid:
            return
        books_buf[sym].append((ts, bid, ask, b1, a1, b5, a5, b10, a10, d5))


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
