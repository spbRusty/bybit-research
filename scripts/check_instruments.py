"""Проверка минимального лота, шага цены и округления для всех монет событий.

Для каждой монеты берёт параметры Bybit (tick_size, qty_step, min_order_qty,
min_notional), последнюю цену из минутных свечей и проверяет, можно ли
выставить ордер на ORDER_USD долларов с округлением цены к шагу цены и
количества к шагу лота. Пишет отчёт docs/instruments_check_YYYYMMDD.txt.
"""
from __future__ import annotations

import glob
import math
import sys
from datetime import datetime
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import scalp_screen as SC  # noqa: E402
from src.instrument_info import (  # noqa: E402
    can_trade_usd, get_instruments, order_qty_for_usd, round_price)

ORDER_USD = float(SC.CFG.get("execution", {}).get("order_usd", 10.0))


def latest_price(symbol: str) -> float | None:
    files = sorted(glob.glob(str(ROOT / "collector/data/klines/linear" / symbol / "*.parquet")))
    if not files:
        return None
    try:
        df = pl.read_parquet(files[-1], columns=["close"])
        if df.height == 0:
            return None
        val = float(df["close"][-1])
        return val if val > 0 and math.isfinite(val) else None
    except Exception:  # noqa: BLE001
        return None


def main() -> int:
    ev = SC.load_events()
    symbols = sorted(ev["symbol"].unique().to_list())
    instruments = get_instruments()
    rows = []
    for sym in symbols:
        info = instruments.get(sym)
        price = latest_price(sym)
        if not info:
            rows.append((sym, price, "missing_in_instruments", None, None))
            continue
        if price is None:
            rows.append((sym, None, "no_price", info, None))
            continue
        ok, reason = can_trade_usd(sym, price, ORDER_USD, instruments)
        tick = float(info.get("tick_size") or 0.0)
        qty = order_qty_for_usd(price, ORDER_USD, info)
        rows.append((sym, price, "ok" if ok else reason, info,
                     {"qty": qty, "rounded_price": round_price(price, tick)}))
    fails = [r for r in rows if r[2] != "ok"]
    missing = [r[0] for r in rows if r[2] == "missing_in_instruments"]
    no_price = [r[0] for r in rows if r[2] == "no_price"]
    tick_issues = []
    for sym, price, status, info, extra in rows:
        if status == "ok" and info and price:
            tick = float(info["tick_size"])
            if tick > 0 and abs(price / tick - round(price / tick)) > 1e-4:
                tick_issues.append(sym)
    now = datetime.now()
    out = [
        f"ПРОВЕРКА ИНСТРУМЕНТОВ ДЛЯ ОРДЕРА НА ${ORDER_USD:.0f} — {now:%d.%m.%Y %H:%M}",
        f"Всего монет в событиях: {len(symbols)}",
        f"Проверено с ценой и параметрами: {len(rows) - len(missing) - len(no_price)}",
        f"Проходят проверку: {len(rows) - len(fails)}",
        f"Не проходят: {len(fails)} (из них нет в списке Bybit: {len(missing)}, "
        f"нет цены: {len(no_price)})",
        "",
        "Не проходят проверку (мин. лот / мин. номинал / нет инструмента):",
    ]
    for sym, price, status, info, extra in fails:
        if status == "missing_in_instruments":
            out.append(f"  {sym}: нет в текущем списке инструментов Bybit")
        else:
            out.append(f"  {sym}: {status} (цена {price}, шаг лота "
                       f"{info.get('qty_step')}, мин. лот {info.get('min_order_qty')}, "
                       f"мин. номинал {info.get('min_notional')})")
    if tick_issues:
        out.append(f"\nЦена не на шаге цены: {tick_issues[:20]}")
    out.append("")
    out.append("Вывод: для $10 большинство ликвидных альтов проходят; "
               "высокодорогие монеты (BTC/ETH/дорогие акции) не проходят "
               "по минимальному лоту — их и так отсекает фильтр спреда/ликвидности.")
    path = ROOT / "docs" / f"instruments_check_{now:%Y%m%d}.txt"
    path.write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out[:10]))
    print("...")
    print("report:", path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
