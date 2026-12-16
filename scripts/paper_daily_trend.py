"""Paper: дневной тренд BTC+ETH (SMA50, vol-target 35%, 20 б.п. круг).

Запуск раз в сутки после закрытия дневной свечи (00:15 UTC). Сигнал считается
по закрытым барам; ребаланс на close с издержками 10 б.п. на сторону.
"""
from __future__ import annotations

import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

import httpx
import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from config.settings import DATA  # noqa: E402
from src.notify import notify  # noqa: E402

STATE_DIR = DATA / "paper_daily_trend"
SYMBOLS = ("BTCUSDT", "ETHUSDT")
SMA_WIN = 50
VOL_TARGET = 0.35
FEE_SIDE = 0.001  # 10 б.п. на сторону = 20 б.п. круг
URL = "https://api.bybit.com/v5/market/kline"


def fetch_daily(sym: str, limit: int = 200) -> pl.DataFrame:
    r = httpx.get(URL, params={"category": "linear", "symbol": sym,
                               "interval": "D", "limit": limit}, timeout=15)
    j = r.json()
    if j.get("retCode") != 0:
        raise RuntimeError(j.get("retMsg"))
    rows = [(int(k[0]), float(k[4])) for k in j["result"]["list"]]
    d = pl.DataFrame(rows, schema=["ts", "close"], orient="row")
    d = d.with_columns(pl.from_epoch("ts", time_unit="ms").alias("t")).sort("t")
    today = datetime.now(timezone.utc).replace(
        tzinfo=None, hour=0, minute=0, second=0, microsecond=0)
    return d.filter(pl.col("t") < today)


def fetch_instruments(sym: str) -> dict:
    """Минимальный лот/шаг/минимальный номинал инструмента (Bybit linear)."""
    r = httpx.get("https://api.bybit.com/v5/market/instruments-info",
                  params={"category": "linear", "symbol": sym}, timeout=15)
    it = r.json()["result"]["list"][0]
    lot = it["lotSizeFilter"]
    return {"min_qty": float(lot["minOrderQty"]),
            "qty_step": float(lot["qtyStep"]),
            "min_notional": float(lot.get("minNotionalValue", 5.0))}


def target_pos(px: np.ndarray) -> float:
    if len(px) < SMA_WIN + 1:
        return 0.0
    sma = px[-SMA_WIN:].mean()
    vol = np.diff(px[-31:]) / px[-31:-1]
    ann = vol.std() * np.sqrt(365)
    if px[-1] <= sma:
        return 0.0
    return float(min(1.0, VOL_TARGET / max(ann, 0.05)))


def main() -> int:
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    st_path = STATE_DIR / "state.json"
    st = json.loads(st_path.read_text()) if st_path.exists() else {
        "balance": 1000.0, "qty": {s: 0.0 for s in SYMBOLS},
        "equity": 1000.0, "last_date": None, "entry": {}}
    today = datetime.now(timezone.utc).date().isoformat()
    if st.get("last_date") == today:
        print("already ran today", today)
        return 0
    prices, sigs, inst = {}, {}, {}
    for s in SYMBOLS:
        d = fetch_daily(s)
        px = d["close"].to_numpy()
        prices[s] = float(px[-1])
        sigs[s] = target_pos(px)
        inst[s] = fetch_instruments(s)
        last_t = str(d["t"][-1])
    pos_val = {s: st["qty"][s] * prices[s] for s in SYMBOLS}
    equity = st["balance"] + sum(pos_val.values())
    old_qty = dict(st["qty"])
    entry = dict(st.get("entry") or {})
    turnover = 0.0
    events = []
    for s in SYMBOLS:
        # банкролл: на символ не больше 50% капитала, размер по vol-target
        target_val = equity * 0.5 * sigs[s]
        f = inst[s]
        min_val = max(f["min_notional"], f["min_qty"] * prices[s])
        if target_val < min_val:
            new_qty = 0.0
        else:
            qty = target_val / prices[s]
            if f["qty_step"] > 0:
                qty = math.floor(qty / f["qty_step"]) * f["qty_step"]
            new_qty = qty if (qty >= f["min_qty"] - 1e-12
                              and qty * prices[s] >= f["min_notional"]) else 0.0
        target_val = new_qty * prices[s]
        delta = target_val - pos_val[s]
        was_open = old_qty[s] > 0
        now_open = new_qty > 0
        if abs(delta) < 1e-9 and was_open == now_open:
            continue
        fee = abs(delta) * FEE_SIDE
        st["balance"] -= delta + fee
        st["qty"][s] = new_qty
        turnover += abs(delta)
        with open(STATE_DIR / "trades.jsonl", "a") as f:
            f.write(json.dumps({"date": today, "symbol": s, "delta_usd": round(delta, 2),
                                "price": prices[s], "fee": round(fee, 2)}) + "\n")
        if not was_open and now_open:
            entry[s] = {"price": prices[s], "date": today, "usd": round(target_val, 2)}
            events.append(("OPEN", s, target_val, fee, None))
        elif was_open and not now_open:
            e = entry.pop(s, None)
            pnl_pct = (prices[s] / e["price"] - 1) * 100 if e and e.get("price") else None
            pnl_usd = ((prices[s] / e["price"] - 1) * e.get("usd", 0)
                       if e and e.get("price") else None)
            events.append(("CLOSE", s, 0.0, fee, (pnl_pct, pnl_usd, e)))
    equity_new = st["balance"] + sum(st["qty"][s] * prices[s] for s in SYMBOLS)
    st["equity"] = round(equity_new, 2)
    st["entry"] = entry
    st["last_date"] = today
    st_path.write_text(json.dumps(st, indent=1))
    with open(STATE_DIR / "equity.jsonl", "a") as f:
        f.write(json.dumps({"date": today, "equity": round(equity_new, 2),
                            "sigs": {s: round(sigs[s], 3) for s in SYMBOLS}}) + "\n")
    # ntfy на каждое открытие/закрытие позиции
    for kind, s, val, fee, extra in events:
        if kind == "OPEN":
            title = f"Paper дневной тренд: ОТКРЫТ {s}"
            msg = (f"Лонг {s} по {prices[s]:.4g}\n"
                   f"Объём: ${val:.0f} · комиссия ${fee:.2f} (10 б.п.)\n"
                   f"Сигнал: close > SMA50, vol-target {sigs[s] * 100:.0f}%\n"
                   f"Мин. лот: {inst[s]['min_qty']:g} / номинал ${inst[s]['min_notional']:g}\n"
                   f"Капитал: ${equity_new:.2f}")
        else:
            pnl_pct, pnl_usd, e = extra
            pnl_txt = (f"PnL: {pnl_pct:+.2f}% (${pnl_usd:+.2f}) с {e['date']}"
                       if pnl_pct is not None else "PnL: n/a")
            title = f"Paper дневной тренд: ЗАКРЫТ {s}"
            msg = (f"Позиция {s} закрыта по {prices[s]:.4g}\n{pnl_txt}\n"
                   f"Комиссия ${fee:.2f}\nКапитал: ${equity_new:.2f}")
        notify(title, msg, tags="chart_with_upwards_trend")
    print(f"{today}: equity={equity_new:.2f} sigs={sigs} turnover={turnover:.1f}$ "
          f"last_bar={last_t} events={[e[0] + ':' + e[1] for e in events]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
