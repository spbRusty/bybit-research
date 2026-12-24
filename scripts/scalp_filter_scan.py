"""Скан фильтров к замороженному кандидату v1 (absorption+spread, maker_maker short 180s).

Новые признаки проверяются ТОЛЬКО как дополнительные условия к базовому правилу:
пороги по discovery, единая BH-поправка на число фильтров, затем val/OOS.
"""
from __future__ import annotations

import json
import math
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from config.settings import RESULTS_DIR  # noqa: E402
from src import scalp_screen as SC  # noqa: E402

FILTER_FEATURES = [
    "ob_spread_rel_60m", "ob_b1_chg_5s_pct", "ob_a1_chg_5s_pct",
    "tr_big_share_30s", "tr_big_cvd_30s", "tr_count_30s",
    "tr_since_trade_sec", "tr_since_big_sec",
    "ob_microprice_bps", "ob_imbalance_5", "tr_rel_vol_30s", "ob_imb_chg_30s",
]
HOUR_BUCKETS = [(0, 8), (8, 13), (13, 21), (21, 24)]


def parse_base(cond: str) -> tuple[str, float, str, float]:
    m = re.findall(r"pl\.col\('([^']+)'\)\s+(gt|lt)\s+(-?[0-9.eE+-]+)", cond)
    (f1, op1, t1), (f2, op2, t2) = m[0], m[1]
    return f1, float(t1), f2, float(t2)


def _cmp(v: np.ndarray, op: str, thr: float) -> np.ndarray:
    return (v > thr) if op == "gt" else (v < thr)


def main() -> int:
    ev = SC.load_events()
    dates = sorted(ev.with_columns(
        pl.from_epoch(pl.col("ts_ms"), time_unit="ms").dt.strftime("%Y-%m-%d").alias("d"))["d"].unique().to_list())
    per = SC.chrono_periods(dates)
    ts = ev["ts_ms"].to_numpy().astype(np.int64); syms = ev["symbol"].to_numpy()
    dm = (ts >= per["discovery"][0]) & (ts < per["discovery"][1])
    vm = (ts >= per["validation"][0]) & (ts < per["validation"][1])
    om = (ts >= per["oos"][0]) & (ts < per["oos"][1])
    st = json.loads((ROOT / "data/paper/scalp_shadow/state.json").read_text())
    cond = st["candidate"]["condition"]
    f1, t1, f2, t2 = parse_base(cond)
    print("base:", cond, "| periods:", {k: v[2] for k, v in per.items()}, flush=True)

    base = _cmp(SC._to_arr(ev, f1), "gt", t1) & _cmp(SC._to_arr(ev, f2), "gt", t2)
    net = SC._to_arr(ev, "net_maker_maker_short_180s")
    gross = SC._gross_arr(ev, "maker_maker", "short", 180)
    finite = np.isfinite(net)

    def evalf(mask: np.ndarray, label: dict) -> dict:
        out = dict(label)
        for pname, pm in (("disc", dm), ("val", vm), ("oos", om)):
            base_m = mask & pm & base & finite
            idx = np.where(base_m)[0]
            if len(idx) == 0:
                out[pname] = {"n": 0}; continue
            idx = SC.cooldown_keep(syms, ts, idx, SC.COOLDOWN_SEC)
            y = net[idx]; g = gross[idx]
            n = len(idx)
            if n < 2:
                out[pname] = {"n": n}; continue
            mu = float(y.mean()); sd = float(y.std(ddof=1))
            t = mu / (sd / math.sqrt(n)) if sd > 0 else 0.0
            p = 2 * (1 - 0.5 * (1 + math.erf(abs(t) / math.sqrt(2))))
            out[pname] = {"n": n, "net": round(mu, 2), "gross": round(float(g.mean()), 2),
                          "t": round(t, 2), "p": p,
                          "n_symbols": int(len(np.unique(syms[idx])))}
        return out

    rows = []
    # --- новые признаки как фильтры (пороги только по discovery) ---
    for f in FILTER_FEATURES:
        if f not in ev.columns:
            continue
        v = SC._to_arr(ev, f)
        dv = v[dm & np.isfinite(v)]
        if len(dv) < 100:
            continue
        qs = {q: float(np.quantile(dv, q)) for q in (0.1, 0.2, 0.8, 0.9)}
        for q, op in ((0.9, "gt"), (0.8, "gt"), (0.2, "lt"), (0.1, "lt")):
            thr = qs[q]
            mask = _cmp(v, op, thr)
            r = evalf(mask, {"filter": f, "op": op, "threshold": round(thr, 6)})
            rows.append(r)
    # --- час суток: фиксированные окна ---
    if "hour_utc" in ev.columns:
        h = SC._to_arr(ev, "hour_utc")
        for a, b in HOUR_BUCKETS:
            r = evalf((h >= a) & (h < b), {"filter": "hour_utc", "op": "in", "threshold": f"[{a},{b})"})
            rows.append(r)

    # BH по discovery p-value всех фильтров
    pv = np.array([r["disc"].get("p", 1.0) if r["disc"].get("n", 0) >= 30 else 1.0 for r in rows])
    qv = SC.bh_qvalues(pv)
    for r, q in zip(rows, qv):
        r["bh_q"] = round(float(q), 4)
    base_row = evalf(np.ones(len(ev), bool), {"filter": "BASE (без фильтра)", "op": "-", "threshold": "-"})
    bq = 1.0
    base_row["bh_q"] = None
    rows.sort(key=lambda r: -r["disc"].get("net", -1e9))
    ts_s = datetime.now(tz=timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / f"scalp_filters_{ts_s}.json"
    path.write_text(json.dumps({"created_at": ts_s, "base_candidate": cond,
                                "base": base_row, "filters": rows}, ensure_ascii=False, indent=1))
    print(f"{'фильтр':34s} {'disc n':>6s} {'net':>7s} {'t':>5s} {'q':>6s} | {'val n':>6s} {'net':>7s} | {'oos n':>6s} {'net':>7s}")
    for r in [base_row] + rows[:15]:
        d, v, o = r["disc"], r["val"], r["oos"]
        print(f"{r['filter']+' '+r['op']+' '+str(r['threshold']):34s} {d.get('n',0):6d} {d.get('net',0):+7.2f} "
              f"{d.get('t',0):+5.2f} {str(r.get('bh_q')):>6s} | {v.get('n',0):6d} {v.get('net',0):+7.2f} | "
              f"{o.get('n',0):6d} {o.get('net',0):+7.2f}")
    npos = sum(1 for r in rows if r.get("bh_q", 1) <= 0.05 and r["disc"].get("n", 0) >= 30
               and r["disc"].get("net", -1) > 0 and r["val"].get("net", -1) > 0 and r["oos"].get("net", -1) > 0)
    print(f"\nфильтров с плюсом во всех окнах и q<=0.05: {npos}; results -> {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
