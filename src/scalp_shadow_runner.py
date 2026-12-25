"""Общий бумажный движок scalp shadow-пейперов (v1-v6) с честным исполнением.

Изолированные состояния: data/paper/scalp_shadow{,_v2.._v6}/state.json.
Сделки считаются на строгой модели: вход лимитом с учётом очереди/объёма,
выход лимитом внутри спреда, при широком спреде вместо рынка — перестановка
и ожидание, затем принудительный выход по рынку.
"""
from __future__ import annotations

import json
import math
import sys
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.notify import notify  # noqa: E402
from src import scalp_screen as SC  # noqa: E402
from src import strict_execution as SE  # noqa: E402
from src import execution_variants as EV  # noqa: E402

START_BALANCE = 200.0
SIZE_USD = float(SC.CFG.get("execution", {}).get("order_usd", 10.0))
TRADE_LOG_KEEP = 500
RISK = SC.CFG.get("risk", {})
MAX_CONCURRENT = int(RISK.get("max_concurrent_positions", 5))
DAILY_LOSS_PCT = float(RISK.get("daily_loss_limit_pct", 1.0))
MIN_TURNOVER_60S = float(RISK.get("min_turnover_usd_60s", 500.0))
REQUIRE_OB_OK = bool(RISK.get("require_ob_quality_ok", True))
EXEC = SC.CFG.get("execution", {})
REALISTIC = bool(EXEC.get("realistic", True))
EXIT_INSIDE_TICKS = int(EXEC.get("exit_inside_ticks", 1))
SPREAD_AWARE_TIMEOUT = bool(EXEC.get("spread_aware_timeout", True))
TAKER_MAX_SPREAD_BPS = float(EXEC.get("taker_max_spread_bps", 40.0))
MAX_EXTRA_EXIT_STAGES = int(EXEC.get("max_extra_exit_stages", 2))
MAX_QUEUE_RATIO = float(EXEC.get("max_queue_ratio", 1.0))
ALLOW_PARTIAL = bool(EXEC.get("allow_partial", True))


_MSG_LIMIT = 3000  # байт: оставляем запас до лимита ntfy 4096


def notify_trades_batch(version: str, trades: list[dict], balance: float,
                        trade_count: int, win_count: int) -> None:
    """Одна сводка на версию за запуск (внутри — все новые сделки списком)."""
    if not trades:
        return
    header = (f"Версия: {version}\n"
              f"Кошелёк {version}: ${balance:.2f} · сделок {trade_count} · "
              f"win {win_count}/{trade_count}")
    side_ru = {"short": "шорт", "long": "лонг"}
    lines = []
    for tr in trades:
        line = (f"{tr['symbol']} {side_ru.get(tr['side'], tr['side'])} "
                f"{tr['net_bps']:+.1f}бп {tr['pnl_usd']:+.2f}$")
        if tr.get("balance_after") is not None:
            line += f" → ${tr['balance_after']:.2f}"
        lines.append(line)
    chunks: list[list[str]] = []
    cur: list[str] = []
    size = len(header.encode("utf-8")) + 120
    for line in lines:
        b = len((line + "\n").encode("utf-8"))
        if cur and size + b > _MSG_LIMIT:
            chunks.append(cur); cur = []; size = len(header.encode("utf-8")) + 120
        cur.append(line); size += b
    if cur:
        chunks.append(cur)
    total = len(trades)
    total_pnl = sum(float(t["pnl_usd"]) for t in trades)
    start = 1
    for chunk in chunks:
        end = start + len(chunk) - 1
        if len(chunks) == 1:
            title = f"Пейпер {version}: {total} сделок · ${balance:.2f}"
            body = (header + f"\nСделки за запуск: {total} · PnL {total_pnl:+.2f}$\n"
                    + "\n".join(chunk))
        else:
            title = f"Пейпер {version}: сделки {start}–{end} из {total}"
            body = (header + f"\nСделки {start}–{end} из {total} · "
                    f"PnL за запуск {total_pnl:+.2f}$\n" + "\n".join(chunk))
        notify(title, body, tags="chart_with_upwards_trend")
        start = end + 1


def _load_instruments() -> dict:
    try:
        from src.instrument_info import get_instruments
        return get_instruments()
    except Exception:  # noqa: BLE001
        return {}


def _next_date(ds: str) -> str:
    return (datetime.fromisoformat(ds).replace(tzinfo=timezone.utc)
            + timedelta(days=1)).strftime("%Y-%m-%d")


def run_paper(version: str, state_dir: Path, condition: str, model: str,
              side: str, horizon_sec: int, target_col: str,
              frozen_at_ms: int, candidate_extra: dict | None = None) -> int:
    state_dir = Path(state_dir)
    state_dir.mkdir(parents=True, exist_ok=True)
    state_file = state_dir / "state.json"
    trades_file = state_dir / "trades.jsonl"
    candidate = {"condition": condition, "model": model, "side": side,
                 "horizon_sec": horizon_sec, "realistic_execution": REALISTIC}
    if candidate_extra:
        candidate.update(candidate_extra)
    st = json.loads(state_file.read_text()) if state_file.exists() else {
        "balance": START_BALANCE, "trade_count": 0, "win_count": 0,
        "pnl": 0.0, "processed_until": int(frozen_at_ms),
        "start_ts": int(frozen_at_ms), "last_ts": {}, "trades": [],
        "candidate": candidate,
    }
    st["candidate"] = candidate
    st.setdefault("start_ts", int(frozen_at_ms))
    events = SC.load_events()
    if events.height == 0:
        print(f"{version}: no events", flush=True)
        return 0
    watermark = int(st.get("processed_until") or 0)
    ev = events.filter(pl.col("ts_ms") > watermark)
    if ev.height == 0:
        state_file.write_text(json.dumps(st, ensure_ascii=False, indent=1))
        print(f"{version}: no new events", flush=True)
        return 0
    try:
        sub = SC.condition_mask(ev, condition).sort(["ts_ms", "symbol"])
    except Exception as e:  # noqa: BLE001
        print(f"{version}: bad condition: {e}", flush=True)
        return 0
    # дешёвые фильтры до тяжёлой строгой симуляции
    if "tr_vol_usd_60s" in sub.columns:
        sub = sub.filter(pl.col("tr_vol_usd_60s").is_finite()
                         & (pl.col("tr_vol_usd_60s") >= MIN_TURNOVER_60S))
    if REQUIRE_OB_OK and "ob_quality" in sub.columns:
        sub = sub.filter(pl.col("ob_quality") == "ok")
    instruments = _load_instruments()
    if instruments:
        allowed = {s for s, info in instruments.items()
                   if info.get("status") == "Trading"
                   and float(info.get("min_notional") or 0.0) <= SIZE_USD}
        sub = sub.filter(pl.col("symbol").is_in(list(allowed)))
    rows = sub.to_dicts()
    # строгая симуляция по группам (symbol, UTC-дата), сырьё грузим один раз
    outcomes: dict[tuple[str, int], dict] = {}
    groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for r in rows:
        ts = int(r["ts_ms"])
        ds = datetime.fromtimestamp(ts / 1000, tz=timezone.utc).strftime("%Y-%m-%d")
        groups[(r["symbol"], ds)].append(r)
    for (sym, ds), grp in groups.items():
        tr, ob = SE.load_market_slice(sym, [ds, _next_date(ds)])
        tick = float((instruments.get(sym) or {}).get("tick_size") or 0.0)
        for r in grp:
            ts = int(r["ts_ms"])
            outcomes[(sym, ts)] = EV.simulate_variant(
                sym, ts, horizon_sec, side, tr, ob, tick=tick,
                entry_inside_ticks=0, exit_inside_ticks=EXIT_INSIDE_TICKS,
                spread_aware_timeout=SPREAD_AWARE_TIMEOUT,
                taker_max_spread_bps=TAKER_MAX_SPREAD_BPS,
                max_extra_exit_stages=MAX_EXTRA_EXIT_STAGES,
                max_queue_ratio=MAX_QUEUE_RATIO, allow_partial=ALLOW_PARTIAL,
                order_usd=SIZE_USD)
    cooldown_ms = int(SC.CFG["costs"]["cooldown_sec"]) * 1000
    last_ts = {k: int(v) for k, v in (st.get("last_ts") or {}).items()}
    new_trades = []
    max_seen = max(watermark, int(ev["ts_ms"].max()))
    state_trades = list(st.get("trades") or [])
    def _tms(t: dict) -> int:
        return int(datetime.fromisoformat(t["ts"]).timestamp() * 1000)
    horizon_ms = horizon_sec * 1000
    first_new_ts = int(sub["ts_ms"].min()) if sub.height else 0
    active: list[int] = []
    for t in state_trades:
        expiry = _tms(t) + int(t.get("horizon_sec", horizon_sec)) * 1000
        if expiry > first_new_ts:
            active.append(expiry)
    cur_day = None
    day_start_balance = 0.0
    day_pnl = 0.0
    skipped = {"stop": 0, "liquidity": 0, "quality": 0, "instrument": 0,
               "concurrent": 0, "unfilled": 0}
    for row in rows:
        ts = int(row["ts_ms"]); sim = row["symbol"]
        if ts - int(last_ts.get(sim, -10**18)) < cooldown_ms:
            continue
        day = ts // 86_400_000
        if cur_day != day:
            if cur_day is None:
                existing_today = sum(float(t.get("pnl_usd") or 0.0)
                                     for t in state_trades
                                     if _tms(t) // 86_400_000 == day)
                day_start_balance = float(st["balance"]) - existing_today
                day_pnl = existing_today
            else:
                day_start_balance = float(st["balance"])
                day_pnl = 0.0
            cur_day = day
        if day_pnl <= -(DAILY_LOSS_PCT / 100.0) * day_start_balance - 1e-12:
            skipped["stop"] += 1
            continue
        active = [e for e in active if e > ts]
        if len(active) >= MAX_CONCURRENT:
            skipped["concurrent"] += 1
            continue
        res = outcomes.get((sim, ts)) or {}
        if not res.get("entry_filled") or res.get("net_bps") is None:
            skipped["unfilled"] += 1
            continue
        net_bps = float(res["net_bps"])
        weight = max(float(res.get("weight") or 1.0), 0.0)
        if weight <= 0:
            skipped["unfilled"] += 1
            continue
        pnl = SIZE_USD * net_bps / 1e4 * weight
        last_ts[sim] = ts
        st["balance"] = round(st["balance"] + pnl, 4)
        st["pnl"] = round(st["pnl"] + pnl, 4)
        st["trade_count"] += 1
        st["win_count"] += int(net_bps > 0)
        day_pnl += pnl
        active.append(ts + horizon_ms)
        tr = {"ts": datetime.fromtimestamp(ts / 1000, tz=timezone.utc).isoformat(),
              "symbol": sim, "model": model, "side": side,
              "horizon_sec": horizon_sec, "net_bps": round(net_bps, 3),
              "pnl_usd": round(pnl, 4), "fill_weight": round(weight, 4),
              "exit_mode": res.get("exit_mode"),
              "balance_after": st["balance"]}
        new_trades.append(tr)
    st["processed_until"] = max_seen
    st["last_ts"] = last_ts
    st["trades"] = (list(st.get("trades") or []) + new_trades)[-TRADE_LOG_KEEP:]
    state_file.write_text(json.dumps(st, ensure_ascii=False, indent=1))
    if new_trades:
        with open(trades_file, "a") as f:
            for tr in new_trades:
                f.write(json.dumps(tr, ensure_ascii=False) + "\n")
        notify_trades_batch(version, new_trades, st["balance"],
                            st["trade_count"], st["win_count"])
    print(f"{version}: processed {len(new_trades)} trades; balance "
          f"{st['balance']:.2f}; total {st['trade_count']}, win {st['win_count']}"
          + (f"; skipped {skipped}" if any(skipped.values()) else ""), flush=True)
    return 0
