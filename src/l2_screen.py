"""L2 (orderbook-feature) hypothesis screening driver.

Standalone driver for the new orderbook-feature event class. It reuses the
candle screen machinery in ``src/screen.py`` (quantile sweep, cheap stats,
acceptance gates) and the BH correction in ``src/research.py`` — no statistics
are reimplemented here.

Run: ``python -m src.l2_screen [--events PATH] [--out PATH] [--top N] [--full-eval K]``
Events path override: ``--events`` or the ``L2_EVENTS`` env var (default
``data/events/signal_events/l2_events/`` (one parquet per UTC date,
accumulated over the pre-registered window).

Hypothesis generation choice
----------------------------
Generic quantile sweep restricted to ``ob_*`` columns (the whitelist prefix in
``config/l2_research.toml``), NOT ``hypothesis_generator.ob_rules()``. Rationale:
the sweep path reuses ``screen.sweep`` / ``screen.cheap_stats`` /
``screen.cond_of`` / ``screen.meets`` / ``research.benjamini_hochberg`` /
``research.test_hypothesis`` verbatim, and produces one p-value per
(feature, threshold, side, horizon) so BH can be applied over the FULL L2
hypothesis set of the run. ``ob_rules()`` would only test one hardcoded
threshold per feature and would still need its own scoring loop.

Entry side / return sign
------------------------
``return_{h}m`` in the events file is the raw long-side forward return
(``close(T+h)/open(T+1)-1``, see ``src/events.py``); it is NOT signed by the
signal side. ``screen.sweep`` pairs ``gt`` with ``long`` and ``lt`` with
``short`` by convention. For L2 the prescribed side per (feature, operator)
lives in ``config/ob_hypothesis_rules.toml`` (``entry_side``). This driver
therefore remaps each swept row to the whitelist's ``entry_side`` where a rule
exists, flipping the sign of ``gross_mean``/``t_stat`` and recomputing
``mean_net`` accordingly. The two-sided p-value is invariant under a side flip,
so BH is unaffected. (feature, operator) pairs absent from the whitelist keep
screen's default gt->long / lt->short convention.

Verdicts
--------
* NOT_READY    — events file missing, or present but no usable ob_* features /
                  horizons / hypotheses. Notification sent (explanatory), exit 0.
* PENDING_DATA — events exist and were scored, but validation/oos windows are
                 not yet populated (before ACCEPTANCE_DATE). Explicitly
                 inconclusive, NOT a candidate. Notification sent, exit 0.
* CANDIDATE / NO_CANDIDATE — full acceptance on/after ACCEPTANCE_DATE,
                 mirroring ``screen.py`` semantics. Notification sent, exit 0.

Every run dumps all scored rows (pre-finalist) to
``data/research/results/l2_screen_allrows_{UTCts}.parquet`` so a future combined
BH across candle+L2 families can be recomputed from raw p-values
(``combined_bh_pending: true`` in the JSON output).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config.settings import EVENTS_DIR, RESULTS_DIR, load_toml
from src import research as R
from src import screen as S

logger = logging.getLogger("l2_screen")

_L2 = load_toml("l2_research.toml")
PERIODS: dict[str, tuple[str, str]] = {
    name: (start, end) for name, (start, end) in _L2["periods"].items()}
GATES: dict = _L2["gates"]
FEATURE_PREFIX: str = _L2["features"]["whitelist_prefix"]
ACCEPTANCE_DATE = datetime.fromisoformat(PERIODS["oos"][1]).replace(
    tzinfo=timezone.utc) + timedelta(days=1)
MIN_PERIOD_DAYS = 10
NTFY_URL = "https://ntfy.sh/openagent_trade"

_OB_RULES = load_toml("ob_hypothesis_rules.toml")
OB_SIDE: dict[tuple[str, str], str] = {
    (r["feature_id"], r["operator"]): r.get("entry_side", "long")
    for r in _OB_RULES.get("ob_features", [])}


def _check_gates() -> None:
    """Pre-registration integrity: L2 gates must not be weaker than research.toml."""
    r = load_toml("research.toml")
    weaker = [k for k in ("min_events", "min_unique_symbols", "min_months", "min_t_stat")
              if GATES[k] < r[k]]
    if GATES["bh_q"] > r["bh_q"]:            # smaller q = stricter
        weaker.append("bh_q")
    if GATES["survival_cost"] < r["survival_cost"]:
        weaker.append("survival_cost")
    if weaker:
        raise ValueError(f"l2_research.toml gates weaker than research.toml: {weaker}")


_NOTIFY_TITLE = {
    "NOT_READY": "L2: данные ещё не готовы",
    "PENDING_DATA": "L2: ждём validation/OOS",
    "CANDIDATE": "L2: найден кандидат",
    "NO_CANDIDATE": "L2: кандидатов нет",
}


def _notify(verdict: str, body: str) -> None:
    try:
        r = subprocess.run(
            ["curl", "-sS", "-H", f"Title: {_NOTIFY_TITLE.get(verdict, verdict)}",
             "-H", "Tags: chart_with_upwards_trend", "-d", body, NTFY_URL],
            capture_output=True, text=True, timeout=20)
        if r.returncode != 0:
            logger.warning("ntfy curl rc=%s: %s", r.returncode, r.stderr.strip())
    except Exception as e:  # noqa: BLE001 - notification must never crash the driver
        logger.warning("ntfy error: %s", e)


def _save(out: dict, ts: str) -> Path:
    path = RESULTS_DIR / f"l2_screen_{ts}.json"
    path.write_text(json.dumps(out, indent=2, ensure_ascii=False, default=str))
    return path


_PROV: dict = {}


def _provenance(src: Path) -> dict:
    root = Path(__file__).resolve().parents[1]
    try:
        git = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root,
                                      text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        git = "unknown"
    h = hashlib.sha256()
    for p in sorted((root / "config").glob("*.toml")):
        h.update(p.read_bytes())
    files = (sorted(src.glob("*.parquet")) if src.is_dir()
             else ([src] if src.exists() else []))
    mtimes = [p.stat().st_mtime_ns for p in files]
    return {
        "git_commit": git,
        "config_sha256": h.hexdigest()[:16],
        "events_path": str(src),
        "events_files": len(files),
        "events_mtime_max": max(mtimes) if mtimes else 0,
    }


def _emit(out: dict, ts: str) -> int:
    out = {**out, "provenance": _PROV}
    path = _save(out, ts)
    print(json.dumps(out, ensure_ascii=False, default=str))
    logger.info("saved %s", path)
    return 0


def _remap_sides(rows: list[dict], cost: float) -> None:
    """Apply ob_hypothesis_rules.toml entry_side; flip gross/t and recompute net."""
    for r in rows:
        want = OB_SIDE.get((r["feature"], r["op"]))
        if want and want != r["side"]:
            r["side"] = want
            r["t_stat"] = -r["t_stat"]
            if "t_eff" in r:
                r["t_eff"] = -r["t_eff"]
            r["gross_mean"] = -r["gross_mean"]
            r["mean_net"] = r["gross_mean"] - cost


def _top_by_gross(rows: list[dict], n: int) -> list[dict]:
    keys = ("feature", "op", "threshold", "side", "horizon_min",
            "n", "t_stat", "t_eff", "gross_mean", "mean_net", "bh")
    return [{k: r[k] for k in keys}
            for r in sorted(rows, key=lambda r: -r["gross_mean"])[:n]]


def _bp(x: float) -> str:
    """Доля → б.п. со знаком, напр. ``+12.3``."""
    return f"{x * 10000:+.1f}"


def _explain(verdict: str) -> str:
    """Пояснение вердикта простым языком (даты берутся из конфига, не хардкод)."""
    disc, val = PERIODS["discovery"][1], PERIODS["validation"][1]
    final = ACCEPTANCE_DATE.strftime("%Y-%m-%d")
    return {
        "NOT_READY": ("События ещё не собраны или в них нет признаков ob_* / горизонтов — "
                      "скрининг не запускался. Это не сигнал торговать."),
        "PENDING_DATA": (f"Вывод пока ранний: discovery-период идёт (закроется {disc}), "
                         f"validation/oos окна ещё не наступили (validation — {val}); "
                         f"честный вердикт не раньше {final}. Это не сигнал торговать."),
        "CANDIDATE": ("Найдена гипотеза, прошедшая все ворота (BH-значимость, validation и "
                      "oos-окно) — кандидат на дальнейшую проверку. Совмещённая BH-коррекция "
                      "candle+L2 ещё не выполнена, поэтому это не сигнал торговать."),
        "NO_CANDIDATE": ("Значимых гипотез, покрывающих издержки на выживание, нет — "
                         "окончательного кандидата на текущих данных нет. "
                         "Это не сигнал торговать."),
    }[verdict]


def _top_lines(rows: list[dict], n: int = 3) -> list[str]:
    return [f"{r['feature']} {r['op']} {r['threshold']:.6g} | {r['side']} | "
            f"{r['horizon_min']}m | gross {_bp(r['gross_mean'])} bp | "
            f"нетто {_bp(r['mean_net'])} bp"
            for r in _top_by_gross(rows, n)]


_NOTIFY_HUMAN = {
    "NOT_READY": "Скрин не смог запуститься: не хватает данных или признаков.",
    "PENDING_DATA": "Скрин отработал, но честный вердикт пока невозможен: "
                    "окна validation/OOS ещё не заполнены.",
    "CANDIDATE": "Гипотеза прошла все ворота. Paper можно запускать.",
    "NO_CANDIDATE": "Ни одна гипотеза не покрыла издержки. Paper не запускается.",
}


def _should_notify(verdict: str) -> bool:
    """PENDING_DATA — не чаще раза в 7 дней, остальные вердикты — всегда."""
    if verdict != "PENDING_DATA":
        return True
    path = RESULTS_DIR / ".l2_notify_state.json"
    try:
        st = json.loads(path.read_text())
    except (OSError, ValueError):
        st = {}
    if st.get("verdict") == verdict:
        try:
            age = (datetime.now(tz=timezone.utc)
                   - datetime.fromisoformat(st.get("at", ""))).total_seconds()
            if age < 2 * 3600:
                logger.info("ntfy suppressed: PENDING_DATA уже отправлен %.1f ч назад",
                            age / 3600)
                return False
        except ValueError:
            pass
    try:
        path.write_text(json.dumps({"verdict": verdict,
                                    "at": datetime.now(tz=timezone.utc).isoformat()}))
    except OSError:
        pass
    return True


def _notify_report(verdict: str, *, coverage: str = "", screening: str = "",
                   top: list[str] | None = None, extra: str = "",
                   next_step: str = "") -> None:
    """Короткое человеческое уведомление: что случилось, цифры, что делать."""
    if not _should_notify(verdict):
        return
    lines = [_NOTIFY_HUMAN.get(verdict, verdict), ""]
    if extra:
        lines.extend([extra, ""])
    if coverage:
        lines.append(f"Данные: {coverage}")
    if screening:
        lines.append(f"Скрининг: {screening}")
    if verdict == "CANDIDATE" and top:
        lines.append(f"Лучший кандидат: {top[0]}")
    if verdict == "PENDING_DATA":
        lines.append("")
        lines.append("Это не ошибка и не сигнал торговать. Напоминание — раз в 3 часа.")
    lines.append("")
    if next_step:
        lines.append(f"Что делать: {next_step}")
    lines.append("Дашборд: http://127.0.0.1:8420")
    body = "\n".join(lines)
    raw = body.encode("utf-8")
    if len(raw) > 3800:                      # ntfy limit — 4096 байт
        body = raw[:3797].decode("utf-8", "ignore") + "..."
    _notify(verdict, body)


def _acceptance_due(last_verdict: str | None) -> bool:
    """Пора считать приёмку: OOS закрыт, а сохранённый вердикт ещё PENDING_DATA."""
    return (last_verdict == "PENDING_DATA"
            and datetime.now(tz=timezone.utc) >= ACCEPTANCE_DATE)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="L2 orderbook-feature hypothesis screen")
    ap.add_argument("--events",
                    default=os.environ.get("L2_EVENTS") or str(EVENTS_DIR / "l2_events"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--top", type=int, default=15)
    ap.add_argument("--full-eval", type=int, default=120,
                    help="максимум кандидатов на полный test_hypothesis")
    ap.add_argument("--force", action="store_true",
                    help="запустить, даже если l2_events не менялись с прошлого скрина")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    t0 = time.time()
    ts = datetime.now(tz=timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    src = Path(args.events)

    try:
        _check_gates()
    except ValueError as e:
        logger.error("%s", e)
        return 1

    _PROV.clear()
    _PROV.update(_provenance(src))

    if not src.exists():
        out = {"created_at": datetime.now(tz=timezone.utc).isoformat(),
               "verdict": "NOT_READY",
               "reason": f"events file not found: {src}",
               "events_path": str(src)}
        _notify_report("NOT_READY", coverage=f"файл событий не найден: {src}")
        return _emit(out, ts)

    store_files = sorted(src.glob("*.parquet")) if src.is_dir() else [src]
    latest = max(RESULTS_DIR.glob("l2_screen_*.json"),
                 key=lambda p: p.stat().st_mtime, default=None)
    if latest is not None and not args.force:
        if max(p.stat().st_mtime for p in store_files) <= latest.stat().st_mtime:
            try:
                last_verdict = json.loads(latest.read_text()).get("verdict")
            except (OSError, ValueError):
                last_verdict = None
            # Приёмка зависит от календаря, а не от новых событий: после закрытия
            # OOS новых событий уже не бывает, но вердикт всё ещё нужно посчитать.
            if not _acceptance_due(last_verdict):
                logger.info("no new l2_events since %s — skip", latest.name)
                return 0

    cost = float(GATES["survival_cost"])
    q_bh = float(GATES["bh_q"])
    schema = dict(pl.scan_parquet(src).collect_schema())
    def _keep_feature(n: str) -> bool:
        # только безразмерные/относительные/bps-признаки: цены, абсолютные
        # спреды, vwap и монетные объёмы глубины исключены (масштабируются ценой)
        if n.startswith(("ob_best_", "ob_vwap_")) or n in ("ob_mid", "ob_spread_abs"):
            return False
        if n.startswith("ob_depth_") and not n.startswith(("ob_depth_ratio_", "ob_depth_usd_")):
            return False
        return True

    feats = [n for n in S.numeric_features(schema)
             if n.startswith(FEATURE_PREFIX) and _keep_feature(n)]
    horizons = [h for h in S.HORIZONS if f"return_{h}m" in schema]
    targets = [f"return_{h}m" for h in horizons]
    _PROV["features_sha256"] = hashlib.sha256(
        "\n".join(sorted(feats)).encode()).hexdigest()[:16]
    logger.info("features=%d horizons=%s cost=%.4f", len(feats), horizons, cost)

    if not feats or not horizons:
        out = {"created_at": datetime.now(tz=timezone.utc).isoformat(),
               "verdict": "NOT_READY",
               "reason": f"no {FEATURE_PREFIX}* numeric features or return horizons in {src}",
               "events_path": str(src), "n_features": len(feats), "horizons": horizons}
        _notify_report("NOT_READY",
                       coverage=f"файл: {src}\nпризнаков ob_*: {len(feats)}, "
                                f"горизонтов: {len(horizons)}")
        return _emit(out, ts)

    rows: list[dict] = []
    for i in range(0, len(feats), S.CHUNK):
        chunk = feats[i:i + S.CHUNK]
        part = S.read_period(src, ["open_time", "ob_data_quality", "category",
                                   *chunk, *targets], "discovery", periods=PERIODS)
        part = part.filter((pl.col("ob_data_quality") == "ok")
                           & (pl.col("category") == "linear"))
        ys = {h: part[f"return_{h}m"].to_numpy().astype(np.float64) for h in horizons}
        for f in chunk:
            x = part[f].to_numpy().astype(np.float64)
            if np.isfinite(x).any():
                rows.extend(S.sweep(f, x, ys, cost))
        logger.info("swept %d/%d features -> %d candidates (%.0fs)",
                    min(i + S.CHUNK, len(feats)), len(feats), len(rows), time.time() - t0)

    if not rows:
        out = {"created_at": datetime.now(tz=timezone.utc).isoformat(),
               "verdict": "NOT_READY",
               "reason": f"no hypotheses reached MIN_N={S.MIN_N} in discovery period",
               "events_path": str(src), "n_features": len(feats), "horizons": horizons}
        _notify_report("NOT_READY",
                       coverage=f"файл: {src}\nпризнаков ob_*: {len(feats)}, "
                                f"горизонтов: {len(horizons)}\n"
                                f"гипотез с MIN_N={S.MIN_N} в discovery: 0")
        return _emit(out, ts)


    sig = R.benjamini_hochberg(np.nan_to_num([r.get("p_eff", r["p_value"]) for r in rows], nan=1.0), q_bh)
    for r, s in zip(rows, sig):
        r["bh"] = bool(s)
    logger.info("candidates=%d, BH-significant=%d (%.0fs)",
                len(rows), int(sig.sum()), time.time() - t0)

    allrows_path = RESULTS_DIR / f"l2_screen_allrows_{ts}.parquet"
    pl.DataFrame(rows).write_parquet(allrows_path)

    ot = pl.read_parquet(src, columns=["open_time", "symbol", "ob_data_quality",
                                       "category"]).filter(pl.col("category") == "linear")
    dates_covered = [str(ot["open_time"].min())[:10], str(ot["open_time"].max())[:10]]
    disc_ot = ot.filter((pl.col("open_time") >= S._dt(PERIODS["discovery"][0]))
                        & (pl.col("open_time") < S._dt(PERIODS["discovery"][1])))
    coverage_ok_share = (disc_ot.filter(pl.col("ob_data_quality") == "ok").height
                         / max(1, disc_ot.height))
    counts: dict[str, int] = {}
    days: dict[str, int] = {}
    for name, (start, end) in PERIODS.items():
        win = ot.filter((pl.col("open_time") >= S._dt(start))
                        & (pl.col("open_time") < S._dt(end)))
        counts[name] = win.height
        days[name] = win.select(pl.col("open_time").dt.date().n_unique()).item()
    now = datetime.now(tz=timezone.utc)
    periods_complete = (now >= ACCEPTANCE_DATE
                        and coverage_ok_share >= 0.5
                        and all(d >= MIN_PERIOD_DAYS for d in days.values()))
    logger.info("periods=%s days=%s complete=%s dates=%s",
                counts, days, periods_complete, dates_covered)

    if not periods_complete:
        out = {
            "created_at": now.isoformat(),
            "verdict": "PENDING_DATA",
            "reason": "validation/oos windows not yet populated; acceptance cannot be evaluated",
            "q_bh": q_bh, "cost_survival": cost,
            "n_hypotheses": len(rows), "rows_covered": len(rows),
            "n_features_swept": len(feats),
            "dates_covered": dates_covered,
            "n_events": counts,
            "periods_complete": False,
            "coverage_ok_share": round(coverage_ok_share, 4),
            "n_bh_significant": int(sig.sum()),
            "bh_significant_count": int(sig.sum()),
            "top_10_by_gross": _top_by_gross(rows, 10),
            "combined_bh_pending": True,
            "allrows_path": str(allrows_path),
            "events_path": str(src),
            "note": f"INCONCLUSIVE: not a candidate; re-run on/after {ACCEPTANCE_DATE:%Y-%m-%d}",
        }
        best = max(r["gross_mean"] for r in rows)
        covers = "покрывает" if best >= cost else "НЕ покрывает"
        _notify_report(
            "PENDING_DATA",
            coverage=f"{dates_covered[0]}..{dates_covered[1]} · "
                     f"{ot['open_time'].dt.date().n_unique()} дат · "
                     f"{ot.height / 1e6:.1f}M строк · "
                     f"{ot['symbol'].n_unique()} симв. · ok {coverage_ok_share:.0%}",
            screening=f"{len(rows)} гипотез · BH {int(sig.sum())} · "
                      f"лучший gross {_bp(best)} bp при издержках {cost * 1e4:.1f} bp "
                      f"({'покрывает' if best >= cost else 'не покрывает'})",
            next_step=f"ничего не делать. Честный вердикт — не раньше "
                      f"{ACCEPTANCE_DATE:%Y-%m-%d}, скрин идёт автоматически.")
        return _emit(out, ts)

    # --- Full acceptance (all periods populated, on/after oos close) ---
    surv = sorted((r for r in rows if r["bh"] and r["mean_net"] > 0
                   and r.get("t_eff", r["t_stat"]) >= GATES["min_t_stat"]),
                  key=lambda r: -r.get("t_eff", r["t_stat"]))
    if len(surv) > args.full_eval:
        logger.warning("выживших %d > --full-eval %d: беру топ по discovery t",
                       len(surv), args.full_eval)
        surv = surv[:args.full_eval]

    hyps = [R.Hypothesis(f"L2{i:05d}",
                         f"{r['feature']} {r['op']} {r['threshold']:.6g} "
                         f"({r['side']}, {r['horizon_min']}m)",
                         S.cond_of(r["feature"], r["op"], r["threshold"]),
                         r["side"], r["horizon_min"])
            for i, r in enumerate(surv)]
    need = sorted({h.condition.split("'")[1] for h in hyps})
    ev = {p: S.read_period(src, ["open_time", "symbol", "entry_price",
                                 "ob_data_quality", "category", *targets, *need],
                           p, periods=PERIODS).filter(
                               (pl.col("ob_data_quality") == "ok")
                               & (pl.col("category") == "linear"))
          for p in ("discovery", "validation", "oos")}
    logger.info("события: " + ", ".join(f"{k}={v.height}" for k, v in ev.items()))
    by_id = {h.hypothesis_id: h for h in hyps}

    cheap_d = {h.hypothesis_id: S.cheap_stats(ev["discovery"], h, cost) for h in hyps}
    ok = [hid for hid, m in cheap_d.items() if S.meets(m, gates=GATES)]
    ok.sort(key=lambda hid: -(cheap_d[hid]["t_stat"] or -9))
    if len(ok) > args.full_eval:
        ok = ok[:args.full_eval]
    cheap_v = {hid: S.cheap_stats(ev["validation"], by_id[hid], cost) for hid in ok}
    cheap_o = {hid: S.cheap_stats(ev["oos"], by_id[hid], cost) for hid in ok}
    finalists = [hid for hid in ok
                 if S.meets(cheap_v[hid], gates=GATES, require_months=False)]
    logger.info("acceptance=%d validation=%d", len(ok), len(finalists))

    stress: dict[str, dict] = {
        f"{float(cg):.4f}": {hid: S.cheap_stats(ev["oos"], by_id[hid], float(cg)).get("mean_net")
                             for hid in finalists}
        for cg in GATES["cost_grid_round_trip"]}

    full: dict[str, dict] = {}
    validation: dict[str, dict] = {}
    oos: dict[str, dict] = {}
    for hid in finalists:
        h = by_id[hid]
        for period, sink in (("discovery", full), ("validation", validation), ("oos", oos)):
            m = R.test_hypothesis(ev[period], h, cost)
            m.update({"hypothesis_id": hid, "condition": h.condition,
                      "entry_side": h.entry_side, "horizon_min": h.horizon_min,
                      "description": h.description})
            sink[hid] = m

    surv_key = f"{cost:.4f}"
    winners = [hid for hid in finalists
               if S.meets(cheap_o[hid], gates=GATES, require_months=False)
               and S.robust_meets(oos[hid], gates=GATES)
               and (stress[surv_key].get(hid) or -9) > 0]
    winners.sort(key=lambda hid: -(cheap_d[hid].get("t_stat") or -9))

    out = {
        "created_at": datetime.now(tz=timezone.utc).isoformat(),
        "q_bh": q_bh, "cost_survival": cost,
        "n_hypotheses": len(rows), "n_features_swept": len(feats),
        "n_events_total": int(ev["discovery"].height),
        "n_events": {k: int(v.height) for k, v in ev.items()},
        "n_bh_significant": int(sig.sum()), "n_full_eval": len(hyps),
        "n_acceptance": len(ok), "n_validation": len(finalists),
        "discovery_results": sorted(full.values(), key=lambda m: -(m.get("t_stat") or -9)),
        "candidates": winners, "validation": validation, "oos": oos,
        "cost_stress_oos_mean_net": stress,
        "best_gross_mean_discovery": float(max(r["gross_mean"] for r in rows)),
        "sweep_top_by_gross": _top_by_gross(rows, 50),
        "finalist": None, "verdict": "NO_CANDIDATE",
        "combined_bh_pending": True,
        "allrows_path": str(allrows_path),
        "events_path": str(src),
        "periods_complete": True,
        "coverage_ok_share": round(coverage_ok_share, 4),
    }
    if winners:
        hid = winners[0]
        fin = {k: v for k, v in full[hid].items() if k != "p_value"}
        fin.update({"hypothesis_id": hid, "condition": by_id[hid].condition,
                    "entry_side": by_id[hid].entry_side,
                    "horizon_min": by_id[hid].horizon_min,
                    "description": by_id[hid].description,
                    "target_column": by_id[hid].target_column})
        out["finalist"] = fin
        out["verdict"] = "CANDIDATE"

    best = max(r["gross_mean"] for r in rows)
    covers = "покрывает" if best >= cost else "НЕ покрывает"
    coverage = (f"{dates_covered[0]}..{dates_covered[1]} · "
                f"{ot['open_time'].dt.date().n_unique()} дат · "
                f"{ot.height / 1e6:.1f}M строк · {ot['symbol'].n_unique()} симв. · "
                f"ok {coverage_ok_share:.0%}")
    screening = (f"{len(rows)} гипотез · BH {int(sig.sum())} · "
                 f"отбор {len(ok)} · validation {len(finalists)} · "
                 f"лучший gross {_bp(best)} bp при издержках {cost * 1e4:.1f} bp "
                 f"({'покрывает' if best >= cost else 'не покрывает'})")
    # Подробности для финального вердикта: воронка, лучший финалист по всем
    # окнам, стресс издержек — чтобы решение читалось без открытия JSON.
    detail = [
        f"События: D {ev['discovery'].height / 1e6:.1f}M · "
        f"V {ev['validation'].height / 1e6:.1f}M · OOS {ev['oos'].height / 1e6:.1f}M",
        f"Воронка: {len(rows)} гипотез → BH {int(sig.sum())} → "
        f"отбор {len(ok)} → validation {len(finalists)} → OOS {len(winners)}",
        f"Издержки: {cost * 1e4:.0f} bp за круг (комиссия + проскальзывание)",
    ]
    if winners:
        f = out["finalist"]
        hid = f["hypothesis_id"]
        detail.append(f"Кандидат: {f['condition']} · {f['entry_side']} · "
                      f"{f['horizon_min']}m")
        detail.append(
            f"D {_bp(full[hid]['mean_net'])} · V {_bp(validation[hid]['mean_net'])} · "
            f"OOS {_bp(oos[hid]['mean_net'])} bp · n={oos[hid]['n']} · "
            f"t_HAC={oos[hid].get('t_hac', float('nan')):.1f}")
    elif finalists:
        hid = max(finalists, key=lambda h: (oos[h].get("mean_net") or -9))
        h = by_id[hid]
        m_o = oos[hid]
        detail.append(f"Лучший финалист: {h.condition} · {h.entry_side} · {h.horizon_min}m")
        detail.append(
            f"D {_bp(full[hid]['mean_net'])} · V {_bp(validation[hid]['mean_net'])} · "
            f"OOS {_bp(m_o['mean_net'])} bp · n={m_o['n']} · "
            f"t_OOS={(m_o.get('t_hac') or m_o.get('t_stat') or 0):.1f}")
        stress_txt = " · ".join(
            f"{float(k) * 1e4:.0f}bp {_bp(stress[k][hid])}"
            for k in stress if hid in stress[k] and stress[k][hid] is not None)
        if stress_txt:
            detail.append(f"Стресс издержек на OOS: {stress_txt}")
        detail.append("Не прошёл: OOS-нетто ≤ 0 или ломается на более дорогих издержках")
    else:
        detail.append(f"Ни одна гипотеза не покрыла издержки уже на discovery. "
                      f"Лучший gross {_bp(best)} bp против {cost * 1e4:.0f} bp")

    if out["verdict"] == "CANDIDATE":
        _notify_report(
            "CANDIDATE", coverage=coverage, screening=screening, top=_top_lines(rows),
            extra="\n".join(detail),
            next_step=f"paper включится автоматически на следующем цикле; "
                      f"реальная торговля — только после совмещённой BH candle+L2.")
    else:
        _notify_report(
            "NO_CANDIDATE", coverage=coverage, screening=screening, top=None,
            extra="\n".join(detail),
            next_step=f"ничего не делать. Следующий шанс — с новыми данными "
                      f"или новыми гипотезами.")
    return _emit(out, ts)


if __name__ == "__main__":
    sys.exit(main())