"""Shadow-paper скальпинг-кандидата. Изоляция: data/paper/scalp_shadow/state.json.

Читает последний scalp_screen_*.json; торгует ТОЛЬКО при verdict == CANDIDATE.
Входит по условию кандидата, фиксирует net-доходность из события (maker/taker
таргеты уже со спредом и комиссией, fill проверен по трейдам) и ведёт отдельный
бумажный счёт. Никогда не трогает data/paper/portfolio|shadow.
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from config.settings import DATA, RESULTS_DIR  # noqa: E402
from src.notify import notify  # noqa: E402
from src import scalp_screen as SC  # noqa: E402

STATE_DIR = DATA / "paper" / "scalp_shadow"
STATE_FILE = STATE_DIR / "state.json"
TRADES_FILE = STATE_DIR / "trades.jsonl"
COOLDOWN_SEC = int(SC.CFG["costs"]["cooldown_sec"])
START_BALANCE = 500.0   # реалистичный капитал
SIZE_USD = 10.0      # 2% от $500 на сделку
TRADE_LOG_KEEP = 500


def _target_col(model: str, side: str, h: int) -> str:
    if model == "taker":
        return f"net_taker_{side}_{h}s"
    if model == "maker_taker":
        return f"net_maker_taker_{side}_{h}s"
    return f"net_maker_maker_{side}_{h}s"


def load_candidate() -> tuple[dict | None, str | None]:
    files = sorted(RESULTS_DIR.glob("scalp_screen_*.json"))
    if not files:
        return None, None
    d = json.loads(files[-1].read_text())
    if d.get("verdict") != "CANDIDATE" or not d.get("candidates"):
        return None, files[-1].name
    def floor(c: dict) -> float:
        vals = [c.get("disc", {}).get("net_bps"),
                c.get("validation", {}).get("net_bps"),
                c.get("oos", {}).get("net_bps")]
        vals = [v for v in vals if isinstance(v, (int, float))]
        return min(vals) if vals else -1e9
    # Пин текущего кандидата: не переключаться на другой, пока он в списке
    # (эксперимент идёт непрерывно по одному правилу).
    try:
        cur = json.loads(STATE_FILE.read_text()).get("candidate") or {}
        ccond = cur.get("condition")
        cside = cur.get("side"); cm = cur.get("model"); ch = cur.get("horizon_sec")
        if ccond:
            same = [c for c in d["candidates"]
                    if c.get("condition") == ccond and c.get("model") == cm
                    and c.get("side") == cside and int(c.get("horizon_sec", -1)) == int(ch)]
            if same:
                return same[0], files[-1].name
    except (OSError, ValueError):
        pass
    return max(d["candidates"], key=floor), files[-1].name


def main() -> int:
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    st = json.loads(STATE_FILE.read_text()) if STATE_FILE.exists() else {
        "balance": START_BALANCE, "trade_count": 0, "win_count": 0, "pnl": 0.0,
        "processed_until": 0, "last_ts": {}, "trades": [], "candidate": None}
    cand, src_file = load_candidate()
    if cand is None:
        print("no CANDIDATE — scalp paper idle", flush=True)
        return 0
    model, side, h = cand["model"], cand["side"], int(cand["horizon_sec"])
    col = _target_col(model, side, h)
    st["candidate"] = {"condition": cand["condition"], "model": model, "side": side,
                       "horizon_sec": h, "source": src_file,
                       "disc_net": cand.get("disc", {}).get("net_bps"),
                       "val_net": cand.get("validation", {}).get("net_bps"),
                       "oos_net": cand.get("oos", {}).get("net_bps")}
    events = SC.load_events()
    if events.height == 0 or col not in events.columns:
        print("no events/target", flush=True)
        return 0
    watermark = int(st.get("processed_until") or 0)
    ev = events.filter(pl.col("ts_ms") > watermark)
    if ev.height == 0:
        print("no new events", flush=True)
        return 0
    try:
        # condition в отчёте — человекочитаемая ("pl.col('x') gt 1.2"); в polars-выражение
        expr = cand["condition"].replace(" gt ", " > ").replace(" lt ", " < ")
        cond = eval(expr, {"pl": pl})
        sub = ev.filter(cond).filter(pl.col(col).is_finite()).sort(["symbol", "ts_ms"])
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
        net_bps = float(row[col])
        pnl = SIZE_USD * net_bps / 1e4
        last_ts[sim] = ts
        st["balance"] = round(st["balance"] + pnl, 4)
        st["pnl"] = round(st["pnl"] + pnl, 4)
        st["trade_count"] += 1
        st["win_count"] += int(net_bps > 0)
        tr = {"ts": datetime.fromtimestamp(ts / 1000, tz=timezone.utc).isoformat(),
              "symbol": sim, "model": model, "side": side, "horizon_sec": h,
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
        notify("Scalp shadow paper: новые сделки",
               f"Кандидат: {cand['condition']}\n{model} {side} {h}s\n"
               f"Сделок: {len(new_trades)}; pnl {sum(t['pnl_usd'] for t in new_trades):+.2f}$\n"
               f"Баланс: {st['balance']:.2f}$; всего сделок: {st['trade_count']}, "
               f"win {st['win_count']}/{st['trade_count']}", tags="chart_with_upwards_trend")
    print(f"processed {len(new_trades)} trades; balance {st['balance']:.2f}; "
          f"total {st['trade_count']}, win {st['win_count']}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
