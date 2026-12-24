"""Shadow-paper скальпинг-кандидата v2 (v1 + фильтр tr_rel_vol_30s > 10.387514).

Изоляция: data/paper/scalp_shadow_v2/state.json (v1 не трогает).
Стартует строго с нуля после заморозки/скана фильтров: initial processed_until
= 24.12.2026 16:15:55 МСК (последнее событие на момент запуска), поэтому счёт
форвардный без реплея истории.
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from config.settings import DATA  # noqa: E402
from src.notify import notify  # noqa: E402
from src import scalp_screen as SC  # noqa: E402

STATE_DIR = DATA / "paper" / "scalp_shadow_v2"
STATE_FILE = STATE_DIR / "state.json"
TRADES_FILE = STATE_DIR / "trades.jsonl"
COOLDOWN_SEC = int(SC.CFG["costs"]["cooldown_sec"])
START_BALANCE = 500.0
SIZE_USD = 10.0
TRADE_LOG_KEEP = 500
FROZEN_AT_MS = 1798118155000  # 2026-12-24 16:15:55 МСК, старт форварда v2

MODEL = "maker_maker"
SIDE = "short"
HORIZON_SEC = 180
CONDITION = ("(pl.col('tr_absorption_30s') gt 1.56595) & "
             "(pl.col('ob_spread_bps') gt 19.9667) & "
             "(pl.col('tr_rel_vol_30s') gt 10.387514)")
TARGET_COL = "net_maker_maker_short_180s"


def main() -> int:
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    st = json.loads(STATE_FILE.read_text()) if STATE_FILE.exists() else {
        "balance": START_BALANCE, "trade_count": 0, "win_count": 0, "pnl": 0.0,
        "processed_until": FROZEN_AT_MS, "last_ts": {}, "trades": [],
        "candidate": {"condition": CONDITION, "model": MODEL, "side": SIDE,
                      "horizon_sec": HORIZON_SEC,
                      "filter": "tr_rel_vol_30s gt 10.387514",
                      "disc_net": 13.17, "val_net": 15.12, "oos_net": 18.68,
                      "source": "scalp_filters_20261224T131817Z.json"}}
    events = SC.load_events()
    if events.height == 0 or TARGET_COL not in events.columns:
        print("no events/target", flush=True)
        return 0
    watermark = int(st.get("processed_until") or 0)
    ev = events.filter(pl.col("ts_ms") > watermark)
    if ev.height == 0:
        STATE_FILE.write_text(json.dumps(st, ensure_ascii=False, indent=1))
        print("no new events", flush=True)
        return 0
    try:
        expr = CONDITION.replace(" gt ", " > ").replace(" lt ", " < ")
        cond = eval(expr, {"pl": pl})
        sub = ev.filter(cond).filter(pl.col(TARGET_COL).is_finite()).sort(["symbol", "ts_ms"])
    except Exception as e:  # noqa: BLE001
        print("bad condition:", e, flush=True)
        return 0
    last_ts = {k: int(v) for k, v in (st.get("last_ts") or {}).items()}
    new_trades = []
    max_seen = watermark
    for row in sub.iter_rows(named=True):
        ts = int(row["ts_ms"]); sim = row["symbol"]
        max_seen = max(max_seen, ts)
        if ts - int(last_ts.get(sim, -10**18)) < COOLDOWN_SEC * 1000:
            continue
        net_bps = float(row[TARGET_COL])
        pnl = SIZE_USD * net_bps / 1e4
        last_ts[sim] = ts
        st["balance"] = round(st["balance"] + pnl, 4)
        st["pnl"] = round(st["pnl"] + pnl, 4)
        st["trade_count"] += 1
        st["win_count"] += int(net_bps > 0)
        tr = {"ts": datetime.fromtimestamp(ts / 1000, tz=timezone.utc).isoformat(),
              "symbol": sim, "model": MODEL, "side": SIDE, "horizon_sec": HORIZON_SEC,
              "net_bps": round(net_bps, 3), "pnl_usd": round(pnl, 4)}
        new_trades.append(tr)
    st["processed_until"] = max(watermark, max_seen)
    st["last_ts"] = last_ts
    st["trades"] = (list(st.get("trades") or []) + new_trades)[-TRADE_LOG_KEEP:]
    STATE_FILE.write_text(json.dumps(st, ensure_ascii=False, indent=1))
    if new_trades:
        with open(TRADES_FILE, "a") as f:
            for tr in new_trades:
                f.write(json.dumps(tr, ensure_ascii=False) + "\n")
        notify("Scalp shadow v2: новые сделки",
               f"Кандидат: {CONDITION}\n{MODEL} {SIDE} {HORIZON_SEC}s\n"
               f"Сделок: {len(new_trades)}; pnl {sum(t['pnl_usd'] for t in new_trades):+.2f}$\n"
               f"Баланс: {st['balance']:.2f}$; всего сделок: {st['trade_count']}, "
               f"win {st['win_count']}/{st['trade_count']}", tags="chart_with_upwards_trend")
    print(f"v2 processed {len(new_trades)} trades; balance {st['balance']:.2f}; "
          f"total {st['trade_count']}, win {st['win_count']}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
