"""Скальпинг-скринер событийных фич (30s-5m): discovery -> validation -> oos.

Пороги/квантили считаются ТОЛЬКО на discovery; единая BH-поправка на все
гипотезы; cooldown-дедупликация по символу (300с) до t-статистики (без
искусственного деления t на sqrt(h)); HAC / cluster bootstrap / block
bootstrap; проверка устойчивости и концентрации по символам.
"""
from __future__ import annotations

import argparse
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
from config.settings import DATA, RESULTS_DIR, load_toml  # noqa: E402
from src.notify import notify  # noqa: E402

CFG = load_toml("scalp_research.toml")
GATES = CFG["gates"]
PER = CFG["periods"]
HORIZONS = [int(h) for h in CFG["horizons"]["sec"]]
COOLDOWN_SEC = int(CFG["costs"]["cooldown_sec"])
TAKER_FEE = float(CFG["costs"]["taker_fee_round_trip"])
MAKER_FEE = float(CFG["costs"]["maker_fee_round_trip"])
MAKER_TAKER_FEE = float(CFG["costs"]["maker_taker_fee_round_trip"])
EVENTS_DIR = DATA / "events" / "scalp_events"

# Безразмерные/нормированные/относительные фичи для скринера (без сырых USD/монет)
FEATURES = [
    "tr_rel_vol_30s", "tr_cvd_10s", "tr_cvd_30s", "tr_cvd_60s",
    "tr_ret_10s_bps", "tr_ret_30s_bps", "tr_ret_60s_bps",
    "tr_vwap_dev_30s_bps", "tr_absorption_30s",
    "liq_imb_30s", "liq_rel_30s",
    "ob_spread_bps", "ob_microprice_bps", "ob_imbalance_1", "ob_imbalance_5",
    "ob_imbalance_10", "ob_rel_depth_5", "ob_imb_chg_5s", "ob_imb_chg_30s",
    "ob_depth_chg_5_30s_pct",
    "fut_funding_rate", "fut_basis_bps", "fut_oi_chg_1m_pct", "fut_oi_chg_5m_pct",
    # состояния рынка (1m свечи; 0/1)
    "state_squeeze", "state_accumulation", "state_impulse_up",
    "state_impulse_down", "state_distribution", "state_breakout_up",
    # новые (24.12): крупные сделки, интенсивность, лучший уровень, час суток
    "ob_spread_rel_60m", "ob_b1_chg_5s_pct", "ob_a1_chg_5s_pct",
    "tr_big_share_30s", "tr_big_cvd_30s", "tr_count_30s",
    "tr_since_trade_sec", "tr_since_big_sec", "hour_utc",
]

# Ограниченные 2-условные комбинации (высокий/низкий экстремум первого и второго)
PAIRS = [
    ("tr_cvd_30s", "ob_imbalance_5"),
    ("liq_imb_30s", "ob_microprice_bps"),
    ("liq_imb_30s", "ob_imbalance_5"),
    ("tr_absorption_30s", "ob_spread_bps"),
    ("tr_absorption_30s", "ob_rel_depth_5"),
    ("fut_oi_chg_5m_pct", "tr_cvd_30s"),
    ("tr_rel_vol_30s", "ob_spread_bps"),
    ("ob_imb_chg_30s", "tr_cvd_30s"),
    ("state_squeeze", "tr_rel_vol_30s"),
    ("state_accumulation", "tr_cvd_30s"),
    ("state_impulse_up", "ob_imbalance_5"),
]

MODELS = ("taker", "maker_taker", "maker_maker")


def _norm_symbol(s: str) -> str:
    return s.upper().replace("-", "").replace("/", "")


def condition_mask(df: pl.DataFrame, cond: str) -> pl.DataFrame:
    """Фильтр событий по условию кандидата с явной проверкой конечности значений.

    В Polars NaN > числа даёт True (NaN считается больше любого числа), поэтому
    без проверки is_finite в пропуски данных (например, первые 30 минут новых
    суток) могли проходить ложные сигналы.
    """
    expr = cond.replace(" gt ", " > ").replace(" lt ", " < ")
    cols = re.findall(r"pl\.col\('([^']+)'\)", cond)
    finite = pl.all_horizontal([pl.col(c).is_finite() for c in cols])
    return df.filter(eval(expr, {"pl": pl}) & finite)


def load_events() -> pl.DataFrame:
    files = sorted(EVENTS_DIR.glob("*.parquet"))
    if not files:
        return pl.DataFrame()
    df = pl.concat([pl.read_parquet(f) for f in files], how="diagonal_relaxed")
    return df.sort(["symbol", "ts_ms"])


def chrono_periods(dates: list[str]) -> dict[str, tuple[int, int, list[str]]]:
    """Хронологический split 60/20/20 по дням + purge (мс)."""
    ds = sorted(set(dates))
    n = len(ds)
    if n == 0:
        return {}
    n_disc = max(1, int(round(n * float(PER["discovery_share"]))))
    n_val = max(1, int(round(n * float(PER["validation_share"]))))
    if n_disc + n_val >= n:
        n_disc = max(1, n - 2); n_val = 1 if n >= 3 else 0
    disc = ds[:n_disc]
    val = ds[n_disc:n_disc + n_val]
    oos = ds[n_disc + n_val:]
    purge_ms = int(float(PER["purge_minutes"]) * 60_000)

    def b(day: str) -> int:
        return int(datetime.fromisoformat(day).replace(tzinfo=timezone.utc).timestamp() * 1000)

    out = {}
    for name, days in (("discovery", disc), ("validation", val), ("oos", oos)):
        if not days:
            out[name] = (0, 0, [])
            continue
        start = b(days[0])
        end = b(sorted(set(days))[-1]) + 86_400_000
        if name == "discovery":
            end -= purge_ms       # purge-буфер перед validation
        elif name == "validation":
            end -= purge_ms
        out[name] = (start, end, days)
    return out


def bh_qvalues(pvals: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values (q-values), nan -> 1."""
    p = np.where(np.isfinite(pvals), pvals, 1.0).astype(np.float64)
    n = len(p)
    if n == 0:
        return p
    order = np.argsort(p)
    ranked = p[order] * n / np.arange(1, n + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    q = np.empty(n)
    q[order] = np.clip(ranked, 0.0, 1.0)
    return q


def cooldown_keep(syms: np.ndarray, ts: np.ndarray, idx: np.ndarray,
                  cooldown_sec: float = COOLDOWN_SEC) -> np.ndarray:
    """Greedy cooldown по символу (idx отсортированы по (symbol, ts))."""
    if len(idx) == 0:
        return idx
    keep = [idx[0]]
    last_sym = syms[idx[0]]
    last_ts = ts[idx[0]]
    cd = cooldown_sec * 1000.0
    for k in idx[1:]:
        sy = syms[k]
        if sy != last_sym or (ts[k] - last_ts) >= cd:
            keep.append(k)
            last_sym = sy
            last_ts = ts[k]
    return np.asarray(keep, dtype=np.int64)


def hac_t(x: np.ndarray, lags: int = 5) -> float:
    """t-статистика среднего с Newey-West (HAC) поправкой."""
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 10:
        return 0.0
    mu = x.mean()
    e = x - mu
    gamma0 = float((e * e).sum() / n)
    var = gamma0
    for l in range(1, min(lags, n - 1) + 1):
        gl = float((e[l:] * e[:-l]).sum() / n)
        var += 2.0 * (1.0 - l / (lags + 1.0)) * gl
    if var <= 0:
        return 0.0
    return float(mu / math.sqrt(var / n))


def cluster_bootstrap_ci(x: np.ndarray, symbols: np.ndarray, n_boot: int = 100,
                         seed: int = 0) -> tuple[float, float]:
    x = np.asarray(x, float); symbols = np.asarray(symbols)
    uniq = np.unique(symbols)
    if len(uniq) < 2 or len(x) == 0:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    idx_by = {s: np.where(symbols == s)[0] for s in uniq}
    means = []
    for _ in range(n_boot):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        vals = np.concatenate([x[idx_by[s]] for s in pick])
        means.append(vals.mean())
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def block_bootstrap_ci(x: np.ndarray, block: int = 30, n_boot: int = 100,
                       seed: int = 1) -> tuple[float, float]:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < block * 2:
        return (float("nan"), float("nan"))
    nb = len(x) // block
    blocks = x[:nb * block].reshape(nb, block).mean(axis=1)
    rng = np.random.default_rng(seed)
    means = [rng.choice(blocks, size=nb, replace=True).mean() for _ in range(n_boot)]
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def _to_arr(df: pl.DataFrame, col: str) -> np.ndarray:
    if col not in df.columns:
        return np.full(df.height, np.nan)
    return df[col].to_numpy().astype(np.float64)


def build_conditions(disc: pl.DataFrame) -> tuple[list[dict], dict]:
    """Пороги только по discovery. Возвращает список условий и словарь порогов."""
    thr: dict[str, dict[str, float]] = {}
    conds: list[dict] = []
    for f in FEATURES:
        if f not in disc.columns:
            continue
        v = disc[f].drop_nulls().drop_nans().to_numpy()
        if len(v) < 50:
            continue
        qs = {q: float(np.quantile(v, float(q))) for q in (0.1, 0.2, 0.8, 0.9)}
        thr[f] = qs
        for q, key, op in ((0.9, "q90", "gt"), (0.8, "q80", "gt"), (0.1, "q10", "lt"), (0.2, "q20", "lt")):
            conds.append({"id": f"{f}_{key}", "feature": f, "op": op,
                          "threshold": qs[q], "cond": f"pl.col('{f}') {op} {qs[q]:.6g}"})
    for a, b in PAIRS:
        if a not in thr or b not in thr:
            continue
        ta, tb = thr[a], thr[b]
        for key, q, op, sign in (("hi_hi", 0.9, "gt", 1), ("lo_lo", 0.1, "lt", -1)):
            va, vb = ta[q], tb[q]
            conds.append({
                "id": f"{a}_x_{b}_{key}", "feature": a, "op": op, "threshold": va,
                "feature2": b, "threshold2": vb,
                "cond": (f"(pl.col('{a}') {op} {va:.6g}) & (pl.col('{b}') {op} {vb:.6g})")})
    return conds, thr


def _mask_for(df: pl.DataFrame, cond: dict) -> np.ndarray:
    v = _to_arr(df, cond["feature"])
    m = (v > cond["threshold"]) if cond["op"] == "gt" else (v < cond["threshold"])
    if "feature2" in cond:
        v2 = _to_arr(df, cond["feature2"])
        m2 = (v2 > cond["threshold2"]) if cond["op"] == "gt" else (v2 < cond["threshold2"])
        m = m & m2
    return m


def _target_cols(model: str, side: str, h: int) -> tuple[str, str]:
    s = "long" if side == "long" else "short"
    if model == "taker":
        return f"net_taker_{s}_{h}s", f"gross_taker_{s}_{h}s"
    if model == "maker_taker":
        return f"net_maker_taker_{s}_{h}s", None
    return f"net_maker_maker_{s}_{h}s", None


def _gross_arr(df: pl.DataFrame, model: str, side: str, h: int) -> np.ndarray:
    net_c, gross_c = _target_cols(model, side, h)
    if model == "taker":
        return _to_arr(df, gross_c)
    fee_bps = MAKER_TAKER_FEE * 1e4 if model == "maker_taker" else MAKER_FEE * 1e4
    return _to_arr(df, net_c) + fee_bps


def _fill_stats(df: pl.DataFrame) -> dict:
    out = {}
    for model in ("taker", "maker_taker", "maker_maker"):
        tot = 0; filled = 0
        for side in ("long", "short"):
            for h in HORIZONS:
                col = _target_cols(model, side, h)[0]
                if col not in df.columns:
                    continue
                arr = _to_arr(df, col)
                tot += len(arr); filled += int(np.isfinite(arr).sum())
        out[model] = round(filled / tot, 4) if tot else None
    return out


def _stats_for(df: pl.DataFrame, syms: np.ndarray, ts: np.ndarray,
               cond_mask: np.ndarray, period_mask: np.ndarray,
               net: np.ndarray, gross: np.ndarray,
               cooldown_sec: float) -> dict:
    finite = np.isfinite(net)
    base_mask = cond_mask & period_mask & finite
    idx = np.where(base_mask)[0]
    if len(idx) == 0:
        return {"n": 0}
    idx = cooldown_keep(syms, ts, idx, cooldown_sec)
    y = net[idx]; g = gross[idx]; sy = syms[idx]
    n = len(idx)
    if n < 2:
        return {"n": n}
    t = float(y.mean() / (y.std(ddof=1) / math.sqrt(n))) if y.std(ddof=1) > 0 else 0.0
    counts = np.unique(sy, return_counts=True)[1]
    return {
        "n": int(n), "n_symbols": int(len(counts)),
        "gross_bps": float(np.nanmean(g)), "net_bps": float(y.mean()),
        "t_stat": t, "p_value": float(2 * (1 - _norm_cdf(abs(t)))) if math.isfinite(t) else 1.0,
        "conc": float(counts.max() / n),
        "_idx": idx,
    }


def _norm_cdf(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def _diagnosis(best_disc: dict, passed_all: list) -> str:
    if passed_all:
        return "CANDIDATE"
    if not best_disc:
        return "no_signal"
    if best_disc.get("gross_bps", 0) > 0 and best_disc.get("net_bps", 0) <= 0:
        return "cost_sensitive"
    if best_disc.get("net_bps", 0) > 0 and not best_disc.get("stable", True):
        return "unstable"
    return "no_signal"


def run_screen(events: pl.DataFrame | None = None, notify_enabled: bool = True) -> dict:
    if events is None:
        events = load_events()
    if events.height == 0:
        res = {"created_at": datetime.now(tz=timezone.utc).isoformat(), "verdict": "NO_CANDIDATE",
               "diagnosis": "no_data", "reason": "no scalp_events", "n_events": 0}
        return res
    events = events.with_columns(pl.col("ts_ms").cast(pl.Int64))
    dates = sorted(events.with_columns(
        pl.from_epoch(pl.col("ts_ms"), time_unit="ms").dt.strftime("%Y-%m-%d").alias("d"))["d"].unique().to_list())
    periods = chrono_periods(dates)
    disc_mask = (events["ts_ms"].to_numpy() >= periods["discovery"][0]) & (events["ts_ms"].to_numpy() < periods["discovery"][1])
    val_mask = (events["ts_ms"].to_numpy() >= periods["validation"][0]) & (events["ts_ms"].to_numpy() < periods["validation"][1])
    oos_mask = (events["ts_ms"].to_numpy() >= periods["oos"][0]) & (events["ts_ms"].to_numpy() < periods["oos"][1])
    disc = events.filter(pl.Series(disc_mask)).with_columns(pl.col("ts_ms"))
    syms = events["symbol"].cast(pl.Utf8).to_numpy()
    ts = events["ts_ms"].to_numpy().astype(np.int64)

    if disc.height < 10:
        res = {"created_at": datetime.now(tz=timezone.utc).isoformat(), "verdict": "NO_CANDIDATE",
               "diagnosis": "insufficient_data", "n_events": int(events.height),
               "periods": {k: v[2] for k, v in periods.items()}}
        return res

    conds, thr = build_conditions(disc)
    cond_masks = [_mask_for(events, c) for c in conds]

    rows = []   # результаты discovery по всем (cond, side, horizon, model)
    cache = {}  # (cond_i, model, side, h) -> stats discovery
    for ci, cond in enumerate(conds):
        cm = cond_masks[ci]
        for model in MODELS:
            for side in ("long", "short"):
                for h in HORIZONS:
                    net_c, _ = _target_cols(model, side, h)
                    net = _to_arr(events, net_c)
                    gross = _gross_arr(events, model, side, h)
                    st = _stats_for(events, syms, ts, cm, disc_mask,
                                    net, gross, COOLDOWN_SEC)
                    if st.get("n", 0) < 2:
                        continue
                    key = (ci, model, side, h)
                    cache[key] = st
                    rows.append((key, st))

    # ----- BH по всем discovery-гипотезам (единая поправка) -----
    pvals = np.array([st["p_value"] for _, st in rows], dtype=float)
    qvals = bh_qvalues(pvals)
    for (key, st), q in zip(rows, qvals):
        st["bh_q"] = float(q)

    # ----- survivors discovery (первичные гейты) -----
    min_n = int(GATES["min_events"])
    min_sym = int(GATES["min_unique_symbols"])
    min_t = float(GATES["min_t_stat"])
    bh_q = float(GATES["bh_q"])

    def disc_pass(st: dict) -> bool:
        return (st.get("n", 0) >= min_n and st.get("n_symbols", 0) >= min_sym
                and st.get("net_bps", 0) > 0 and st.get("bh_q", 1) <= bh_q
                and abs(st.get("t_stat", 0)) >= min_t
                and st.get("conc", 1) <= float(GATES["max_symbol_concentration"]))

    survivors = [(k, st) for k, st in rows if disc_pass(st)]
    # устойчивость: доля положительных подпериодов (дни) на discovery/val/oos
    detailed = []
    for key, st in survivors:
        ci, model, side, h = key
        net_c, _ = _target_cols(model, side, h)
        net = _to_arr(events, net_c)
        gross = _gross_arr(events, model, side, h)
        cm = cond_masks[ci]
        vst = _stats_for(events, syms, ts, cm, val_mask, net, gross, COOLDOWN_SEC)
        ost = _stats_for(events, syms, ts, cm, oos_mask, net, gross, COOLDOWN_SEC)
        # t_hac, bootstrap (на discovery cooldown-выборке)
        idx = st.get("_idx", np.array([], dtype=int))
        y = net[idx]
        y = y[np.isfinite(y)]
        t_hac = hac_t(y, lags=5)
        ci_lo, ci_hi = cluster_bootstrap_ci(y, syms[idx], n_boot=60)
        blo, bhi = block_bootstrap_ci(y, block=30, n_boot=60)
        # стабильность: доля положительных дней по всем периодам
        pos_share = _positive_day_share(events, cm, periods, net, syms)
        passes_val = vst.get("n", 0) >= 10 and vst.get("net_bps", 0) > 0
        passes_oos = ost.get("n", 0) >= 10 and ost.get("net_bps", 0) > 0
        passes_stab = pos_share >= float(GATES["stability_pos_share"])
        passed = (passes_val and passes_oos and passes_stab and t_hac >= min_t)
        cond = conds[ci]
        item = {
            "model": model, "side": side, "horizon_sec": h,
            "condition": cond["cond"], "condition_id": cond["id"],
            "disc": {k: v for k, v in st.items() if not k.startswith("_")},
            "t_hac": float(t_hac),
            "cluster_ci": [ci_lo, ci_hi], "block_ci": [blo, bhi],
            "validation": {k: v for k, v in vst.items() if not k.startswith("_")},
            "oos": {k: v for k, v in ost.items() if not k.startswith("_")},
            "stability_pos_share": float(pos_share),
            "passed": bool(passed),
        }
        detailed.append(item)

    # ----- топы по discovery (gross/net) с n >= min_events + детали val/oos -----
    fill_rates = _fill_stats(disc)
    detail_cache = {}

    def detail(key, st):
        if key in detail_cache:
            return detail_cache[key]
        ci, model, side, h = key
        net_c, _ = _target_cols(model, side, h)
        net = _to_arr(events, net_c)
        gross = _gross_arr(events, model, side, h)
        cm = cond_masks[ci]
        vst = _stats_for(events, syms, ts, cm, val_mask, net, gross, COOLDOWN_SEC)
        ost = _stats_for(events, syms, ts, cm, oos_mask, net, gross, COOLDOWN_SEC)
        idx = st.get("_idx", np.array([], dtype=int))
        y = net[idx]; y = y[np.isfinite(y)]
        t_hac = hac_t(y, lags=5)
        ci_lo, ci_hi = cluster_bootstrap_ci(y, syms[idx], n_boot=60) if len(y) else (float("nan"), float("nan"))
        blo, bhi = block_bootstrap_ci(y, block=30, n_boot=60) if len(y) else (float("nan"), float("nan"))
        pos_share = _positive_day_share(events, cm, periods, net, syms)
        item = {
            "model": model, "side": side, "horizon_sec": h,
            "condition": conds[ci]["cond"], "condition_id": conds[ci]["id"],
            "n": st["n"], "n_symbols": st["n_symbols"],
            "gross_bps": round(st["gross_bps"], 3), "net_bps": round(st["net_bps"], 3),
            "t_stat": round(st["t_stat"], 2), "bh_q": round(st.get("bh_q", 1.0), 4),
            "t_hac": round(float(t_hac), 2),
            "fill_rate": fill_rates.get(model),
            "cluster_ci": [round(ci_lo, 4), round(ci_hi, 4)],
            "block_ci": [round(blo, 4), round(bhi, 4)],
            "stability_pos_share": round(float(pos_share), 3),
            "validation": {k: (round(v, 3) if isinstance(v, float) else v)
                           for k, v in vst.items() if not k.startswith("_")},
            "oos": {k: (round(v, 3) if isinstance(v, float) else v)
                    for k, v in ost.items() if not k.startswith("_")},
        }
        detail_cache[key] = item
        return item

    eligible = [(k, st) for k, st in rows if st.get("n", 0) >= min_n]
    top_gross = [detail(k, st) for k, st in
                 sorted(eligible, key=lambda kv: -kv[1]["gross_bps"])[:10]]
    top_net = [detail(k, st) for k, st in
               sorted(eligible, key=lambda kv: -kv[1]["net_bps"])[:10]]
    candidates = [d for d in detailed if d["passed"]]
    verdict = "CANDIDATE" if candidates else "NO_CANDIDATE"
    best_disc = max(({"gross_bps": st["gross_bps"], "net_bps": st["net_bps"],
                      "model": k[1], "side": k[2], "h": k[3]} for k, st in eligible),
                    key=lambda x: x["gross_bps"], default={})
    if best_disc:
        best_disc["stable"] = any(
            abs(d["disc"]["gross_bps"] - best_disc["gross_bps"]) < 1e-6 and
            d["oos"].get("net_bps", -1) > 0 for d in detailed)
    diagnosis = _diagnosis(best_disc, candidates)
    result = {
        "created_at": datetime.now(tz=timezone.utc).isoformat(),
        "strategy": "event_scalping_30s_5m",
        "verdict": verdict, "diagnosis": diagnosis,
        "periods": {k: v[2] for k, v in periods.items()},
        "periods_complete": all(len(v[2]) >= 1 for v in periods.values()),
        "n_events": int(events.height),
        "n_hypotheses": len(rows),
        "n_survivors_discovery": len(detailed),
        "n_candidates": len(candidates),
        "gates": dict(GATES),
        "fill_rates": fill_rates,
        "top_10_by_gross": top_gross,
        "top_10_by_net": top_net,
        "candidates": candidates,
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(tz=timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = RESULTS_DIR / f"scalp_screen_{ts}.json"
    path.write_text(json.dumps(result, ensure_ascii=False, indent=1, default=str))
    result["_path"] = str(path)
    if notify_enabled:
        try:
            body = (f"Вердикт: {verdict} ({diagnosis})\n"
                    f"событий: {events.height}, гипотез: {len(rows)}, "
                    f"пережили discovery: {len(detailed)}\n"
                    f"периоды: " + ", ".join(f"{k}: {len(v)}д" for k, v in
                                             ((k, v[2]) for k, v in periods.items())) + "\n"
                    f"топ gross: {top_gross[0]['gross_bps']:+.2f} б.п. "
                    f"(net {top_gross[0]['net_bps']:+.2f}, {top_gross[0]['model']})")
            notify(f"Scalp screen: {verdict}", body, tags="chart_with_upwards_trend")
        except Exception:
            pass
    return result


def _positive_day_share(events: pl.DataFrame, cond_mask: np.ndarray,
                        periods: dict, net: np.ndarray, syms: np.ndarray) -> float:
    """Доля дней (с cooldown-выборкой) с положительным средним net по всем периодам."""
    days = None
    from datetime import datetime as _dt, timezone as _tz
    ts_arr = events["ts_ms"].to_numpy().astype(np.int64)
    days = np.array([_dt.fromtimestamp(t / 1000, _tz.utc).date().isoformat() for t in ts_arr])
    pos = 0; tot = 0
    for name in ("discovery", "validation", "oos"):
        a, b, _ = periods.get(name, (0, 0, []))
        if a == 0 and b == 0:
            continue
        pm = (ts_arr >= a) & (ts_arr < b)
        idx = np.where(cond_mask & pm & np.isfinite(net))[0]
        if len(idx) == 0:
            continue
        idx = cooldown_keep(syms, ts_arr, idx, COOLDOWN_SEC)
        for d in np.unique(days[idx]):
            vals = net[idx[days[idx] == d]]
            if len(vals):
                tot += 1
                pos += int(vals.mean() > 0)
    return pos / tot if tot else 0.0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-notify", action="store_true")
    a = ap.parse_args(argv)
    res = run_screen(notify_enabled=not a.no_notify)
    print(json.dumps({k: res[k] for k in ("verdict", "diagnosis", "n_events",
                                           "n_hypotheses", "n_survivors_discovery",
                                           "n_candidates", "fill_rates") if k in res},
                     ensure_ascii=False, indent=1))
    if res.get("top_10_by_gross"):
        print("\nтоп-5 по gross (discovery):")
        for x in res["top_10_by_gross"][:5]:
            print(f"  {x['model']:11s} {x['side']:5s} {x['horizon_sec']:>3}s  "
                  f"gross {x['gross_bps']:+.2f} net {x['net_bps']:+.2f} "
                  f"t={x['t_stat']:+.2f} n={x['n']}  {x['condition']}")
    if res.get("top_10_by_net"):
        print("\nтоп-5 по net (discovery):")
        for x in res["top_10_by_net"][:5]:
            print(f"  {x['model']:11s} {x['side']:5s} {x['horizon_sec']:>3}s  "
                  f"net {x['net_bps']:+.2f} q={x['bh_q']:.3f} t={x['t_stat']:+.2f} "
                  f"n={x['n']}  {x['condition']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
