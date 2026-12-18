"""Paper: дневной тренд, корзина из 8 ликвидных перпов (Donchian 20/10, vol-target 35%, 20 б.п. круг).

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
SYMBOLS = ("SOLUSDT", "XRPUSDT", "NEARUSDT", "HYPEUSDT",
           "XAUUSDT", "NVDAUSDT", "ZECUSDT", "SOXLUSDT")
WEIGHT = 1.0 / len(SYMBOLS)  # равные веса; BTC/ETH не входят — мин. лот > $12.5
DON_ENTRY = 20  # вход: close > макс(close) за предыдущие 20 дней
DON_EXIT = 10   # выход: close < мин(close) за предыдущие 10 дней
VOL_TARGET = 0.35
FEE_SIDE = 0.001  # 10 б.п. на сторону = 20 б.п. круг
START_EQUITY = 500.0  # тестовый кошелёк, без плеча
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


def donchian_signal(px: np.ndarray, was_on: bool) -> tuple[bool, float]:
    """Donchian 20/10: вход на 20-дн максимуме, выход на 10-дн минимуме.

    Возвращает (позиция_вкл, размер_доли) где размер = vol-target 35%.
    """
    n = len(px)
    if n < max(DON_ENTRY, DON_EXIT) + 31:
        return False, 0.0
    close = float(px[-1])
    if was_on:
        on = close >= float(px[-(DON_EXIT + 1):-1].min())
    else:
        on = close > float(px[-(DON_ENTRY + 1):-1].max())
    if not on:
        return False, 0.0
    r = np.diff(px[-31:]) / px[-31:-1]
    ann = r.std() * np.sqrt(365)
    return True, float(min(1.0, VOL_TARGET / max(ann, 0.05)))


def main() -> int:
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    st_path = STATE_DIR / "state.json"
    st = json.loads(st_path.read_text()) if st_path.exists() else {
        "balance": START_EQUITY, "qty": {s: 0.0 for s in SYMBOLS},
        "equity": START_EQUITY, "last_date": None, "entry": {}, "on": {}}
    today = datetime.now(timezone.utc).date().isoformat()
    if st.get("last_date") == today:
        print("already ran today", today)
        return 0
    prices, sigs, inst = {}, {}, {}
    on_prev = st.get("on") or {}
    on_new = {}
    for s in SYMBOLS:
        d = fetch_daily(s)
        px = d["close"].to_numpy()
        prices[s] = float(px[-1])
        on_s, pos_s = donchian_signal(px, bool(on_prev.get(s, False)))
        sigs[s] = pos_s
        on_new[s] = on_s
        inst[s] = fetch_instruments(s)
        last_t = str(d["t"][-1])
    st["on"] = on_new
    pos_val = {s: st["qty"][s] * prices[s] for s in SYMBOLS}
    equity = st["balance"] + sum(pos_val.values())
    old_qty = dict(st["qty"])
    entry = dict(st.get("entry") or {})
    turnover = 0.0
    events = []
    for s in SYMBOLS:
        # банкролл: равный вес корзины (1/8), размер по vol-target, без плеча
        cap_val = equity * WEIGHT
        target_val = cap_val * sigs[s]
        f = inst[s]
        step, min_q, min_n = f["qty_step"], f["min_qty"], f["min_notional"]
        new_qty = 0.0
        skipped = None
        if sigs[s] > 0:
            q = target_val / prices[s]
            if step > 0:
                q = math.floor(q / step) * step
            if (q >= min_q - 1e-12 and q * prices[s] >= min_n - 1e-9
                    and q * prices[s] <= cap_val + 1e-9):
                new_qty = round(q, 10)
            else:
                # мин. лот больше расчётного размера — риск-менеджмент важнее,
                # позицию не открываем (округление вверх завысило бы риск)
                skipped = (target_val, min_q * prices[s])
                print(f"{s}: сигнал {sigs[s]:.2f}, расчёт ${target_val:.2f} < "
                      f"мин. лота ${min_q * prices[s]:.2f} — пропуск")
        target_val = new_qty * prices[s]
        delta = target_val - pos_val[s]
        was_open = old_qty[s] > 0
        now_open = new_qty > 0
        if abs(delta) < 1e-9 and was_open == now_open and not skipped:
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
        elif skipped and not was_open:
            events.append(("SKIP", s, skipped[0], 0.0, skipped[1]))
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
        if kind == "SKIP":
            title = f"Paper дневной тренд: сигнал {s}, но пропуск"
            msg = (f"Сигнал Donchian 20/10 есть, но расчётный размер ${val:.2f} "
                   f"меньше мин. лота ${extra:.2f}.\n"
                   f"Риск не нарушаем — позиция не открыта.\nКапитал: ${equity_new:.2f}")
            notify(title, msg, tags="warning")
            continue
        if kind == "OPEN":
            title = f"Paper дневной тренд: ОТКРЫТ {s}"
            msg = (f"Лонг {s} по {prices[s]:.4g}\n"
                   f"Объём: ${val:.0f} · комиссия ${fee:.2f} (10 б.п.)\n"
                   f"Сигнал: Donchian 20/10, vol-target {sigs[s] * 100:.0f}%\n"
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
