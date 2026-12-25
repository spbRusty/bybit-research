"""Общий бумажный движок scalp shadow-пейперов v2/v3/v4 (и уведомления для всех).

Изолированные состояния: data/paper/scalp_shadow{,_v2,_v3,_v4}/state.json.
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.notify import notify  # noqa: E402
from src import scalp_screen as SC  # noqa: E402

START_BALANCE = 500.0
SIZE_USD = 10.0
TRADE_LOG_KEEP = 500


_MSG_LIMIT = 3000  # байт: оставляем запас до лимита ntfy 4096


def notify_trades_batch(version: str, trades: list[dict], balance: float,
                        trade_count: int, win_count: int) -> None:
    """Одна сводка на версию за запуск (внутри — все новые сделки списком).

    ntfy.sh ограничивает частоту и дневной объём сообщений: по одному
    уведомлению на сделку при десятках сделок за запуск даёт HTTP 429.
    Сообщение режется на части, если не влезает в лимит размера.
    """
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
    for i, chunk in enumerate(chunks, 1):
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


def run_paper(version: str, state_dir: Path, condition: str, model: str,
              side: str, horizon_sec: int, target_col: str,
              frozen_at_ms: int, candidate_extra: dict | None = None) -> int:
    state_dir = Path(state_dir)
    state_dir.mkdir(parents=True, exist_ok=True)
    state_file = state_dir / "state.json"
    trades_file = state_dir / "trades.jsonl"
    candidate = {"condition": condition, "model": model, "side": side,
                 "horizon_sec": horizon_sec}
    if candidate_extra:
        candidate.update(candidate_extra)
    st = json.loads(state_file.read_text()) if state_file.exists() else {
        "balance": START_BALANCE, "trade_count": 0, "win_count": 0,
        "pnl": 0.0, "processed_until": int(frozen_at_ms), "last_ts": {},
        "trades": [], "candidate": candidate,
    }
    st["candidate"] = candidate
    events = SC.load_events()
    if events.height == 0 or target_col not in events.columns:
        print(f"{version}: no events/target", flush=True)
        return 0
    watermark = int(st.get("processed_until") or 0)
    ev = events.filter(pl.col("ts_ms") > watermark)
    if ev.height == 0:
        state_file.write_text(json.dumps(st, ensure_ascii=False, indent=1))
        print(f"{version}: no new events", flush=True)
        return 0
    try:
        sub = (SC.condition_mask(ev, condition)
               .filter(pl.col(target_col).is_finite())
               .sort(["symbol", "ts_ms"]))
    except Exception as e:  # noqa: BLE001
        print(f"{version}: bad condition: {e}", flush=True)
        return 0
    cooldown_ms = int(SC.CFG["costs"]["cooldown_sec"]) * 1000
    last_ts = {k: int(v) for k, v in (st.get("last_ts") or {}).items()}
    new_trades = []
    max_seen = max(watermark, int(ev["ts_ms"].max()))
    for row in sub.iter_rows(named=True):
        ts = int(row["ts_ms"]); sim = row["symbol"]
        if ts - int(last_ts.get(sim, -10**18)) < cooldown_ms:
            continue
        net_bps = float(row[target_col])
        pnl = SIZE_USD * net_bps / 1e4
        last_ts[sim] = ts
        st["balance"] = round(st["balance"] + pnl, 4)
        st["pnl"] = round(st["pnl"] + pnl, 4)
        st["trade_count"] += 1
        st["win_count"] += int(net_bps > 0)
        tr = {"ts": datetime.fromtimestamp(ts / 1000, tz=timezone.utc).isoformat(),
              "symbol": sim, "model": model, "side": side,
              "horizon_sec": horizon_sec, "net_bps": round(net_bps, 3),
              "pnl_usd": round(pnl, 4),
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
          f"{st['balance']:.2f}; total {st['trade_count']}, win {st['win_count']}",
          flush=True)
    return 0
