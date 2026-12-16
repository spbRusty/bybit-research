"""Paper: дневной тренд BTC+ETH (SMA50, vol-target 35%, 20 б.п. круг).

Запуск раз в сутки после закрытия дневной свечи (00:15 UTC). Сигнал считается
по закрытым барам; ребаланс на close с издержками 10 б.п. на сторону.
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import httpx
import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from config.settings import DATA  # noqa: E402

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
        "equity": 1000.0, "last_date": None}
    today = datetime.now(timezone.utc).date().isoformat()
    if st.get("last_date") == today:
        print("already ran today", today)
        return 0
    prices, sigs = {}, {}
    for s in SYMBOLS:
        d = fetch_daily(s)
        px = d["close"].to_numpy()
        prices[s] = float(px[-1])
        sigs[s] = target_pos(px)
        last_t = str(d["t"][-1])
    # текущая стоимость позиций
    pos_val = {s: st["qty"][s] * prices[s] for s in SYMBOLS}
    equity = st["balance"] + sum(pos_val.values())
    # целевые веса: 50% капитала на символ * сигнал
    turnover = 0.0
    for s in SYMBOLS:
        target_val = equity * 0.5 * sigs[s]
        delta = target_val - pos_val[s]
        if abs(delta) < 1e-9:
            continue
        fee = abs(delta) * FEE_SIDE
        new_qty = target_val / prices[s]
        st["balance"] -= delta + fee
        st["qty"][s] = new_qty
        turnover += abs(delta)
        with open(STATE_DIR / "trades.jsonl", "a") as f:
            f.write(json.dumps({"date": today, "symbol": s, "delta_usd": round(delta, 2),
                                "price": prices[s], "fee": round(fee, 2)}) + "\n")
    # переоценка
    equity_new = st["balance"] + sum(st["qty"][s] * prices[s] for s in SYMBOLS)
    st["equity"] = round(equity_new, 2)
    st["last_date"] = today
    st_path.write_text(json.dumps(st, indent=1))
    with open(STATE_DIR / "equity.jsonl", "a") as f:
        f.write(json.dumps({"date": today, "equity": round(equity_new, 2),
                            "sigs": {s: round(sigs[s], 3) for s in SYMBOLS}}) + "\n")
    print(f"{today}: equity={equity_new:.2f} sigs={sigs} turnover={turnover:.1f}$ last_bar={last_t}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
