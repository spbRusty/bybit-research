"""Исследовательский контур (ТЗ §30-31, §33-34).

Гипотезы H001..: условие на признаки события + направление + горизонт.
Проверка: mean будущей доходности после издержек, t-статистика (scipy),
поправка Бенджамини–Хохберга при множественном тестировании (§31),
разделение выборок discovery/validation/oos (§33), сетка издержек (§34).
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field, asdict
from datetime import datetime, timedelta, timezone

import numpy as np
import polars as pl
from scipy import stats

from config.settings import RESULTS_DIR, HYPOTHESES_DIR
from config.settings import load_toml
from src.registry import Provenance
from src.stats import dependency_stats

logger = logging.getLogger(__name__)

_R = load_toml("research.toml")
_F = load_toml("features.toml")

# Purge между периодами: метка события — entry open(T+1) -> close(T+1+h).
# Сдвигаем конец каждого периода, кроме последнего, на h_max + 2 минуты,
# чтобы доходность не пересекала границу discovery/validation/oos.
_PURGE = timedelta(minutes=int(max(_F.get("future_horizons_min", [0]))) + 2)

D_v2 = datetime.fromisoformat


# --------------------------------------------------------------------------
# Гипотезы (§30)
# --------------------------------------------------------------------------

@dataclass
class Hypothesis:
    hypothesis_id: str
    description: str
    condition: str           # polars-выражение над колонками события
    entry_side: str          # long | short
    horizon_min: int
    target_column: str = None  # колонка будущей доходности, по умолчанию return_{h}m
    stop_loss: float | None = None  # SL fraction (e.g. 0.0003 = 3 bps)
    mae_column: str = None   # колонка MAE для SL (по умолчанию mae_{h}m)
    version: str = "1.0"
    status: str = "CANDIDATE"
    created_at: str = field(default_factory=lambda: datetime.now(tz=timezone.utc).isoformat())

    def __post_init__(self):
        if self.target_column is None:
            self.target_column = f"return_{self.horizon_min}m"
        if self.stop_loss is not None and self.mae_column is None:
            self.mae_column = f"mae_{self.horizon_min}m"

    def to_record(self) -> dict:
        return asdict(self)


HYPOTHESES: list[Hypothesis] = [
    Hypothesis("H001", "Всплеск объёма + зелёная свеча -> продолжение вверх",
               "(pl.col('relative_volume') > 3.0) & pl.col('is_green')",
               "long", 5),
    Hypothesis("H002", "Всплеск объёма + красная свеча -> продолжение вниз",
               "(pl.col('relative_volume') > 3.0) & ~pl.col('is_green')",
               "short", 5),
    Hypothesis("H003", "Всплеск диапазона -> импульс продолжается",
               "pl.col('relative_range') > 3.0", "long", 10),
    Hypothesis("H004", "Всплеск диапазона + верхняя тень -> откат вниз",
               "(pl.col('relative_range') > 3.0) & (pl.col('upper_wick') > 0.002)",
               "short", 15),
    Hypothesis("H005", "Всплеск объёма в американскую сессию (14-21 UTC)",
               "(pl.col('relative_volume') > 3.0) & pl.col('hour_utc').is_between(14, 21)",
               "long", 5),
    Hypothesis("H006", "Азия (0-6 UTC): тихий объём -> восстановление",
               "(pl.col('relative_volume') < 0.7) & pl.col('hour_utc').is_between(0, 6)",
               "long", 30),
    Hypothesis("H007", "Всплеск объёма + большая верхняя тень -> разворот вниз",
               "(pl.col('relative_volume') > 2.0) & (pl.col('upper_wick') > 0.003)",
               "short", 10),
    Hypothesis("H008", "Всплеск объёма + большая нижняя тень -> разворот вверх",
               "(pl.col('relative_volume') > 2.0) & (pl.col('lower_wick') > 0.003)",
               "long", 10),
]


# --------------------------------------------------------------------------
# Статистика (§31)
# --------------------------------------------------------------------------

def test_hypothesis(events: pl.DataFrame, hyp: Hypothesis, cost: float) -> dict:
    """События -> подвыборка по условию -> метрики net-доходности.

    net_ret = side * return_{h}m - cost (круговой оборот).
    """
    base = {"n": 0, "n_symbols": 0, "n_months": 0, "t_stat": np.nan,
            "p_value": np.nan, "mean_net": np.nan, "median_net": np.nan,
            "winrate": np.nan, "ev_annualized": np.nan, "error": ""}
    try:
        cond = eval(hyp.condition, {"pl": pl})
    except Exception as e:
        base["error"] = f"condition: {e}"
        return base
    # NaN отбрасываем: иначе t/mean_net = NaN и метрики непригодны.
    sub = events.filter(cond).filter(
        pl.col(hyp.target_column).is_finite() &
        pl.col("entry_price").is_finite())
    sub = sub.sort("open_time")
    n = sub.height
    if n == 0:
        return base
    side = 1.0 if hyp.entry_side == "long" else -1.0
    if hyp.stop_loss is not None and hyp.mae_column in sub.columns:
        sub = sub.filter(pl.col(hyp.mae_column).is_finite())
        raw_ret = sub[hyp.target_column].to_numpy() * side
        mae = sub[hyp.mae_column].to_numpy() * side  # MAE for our side
        sl_hit = mae < -hyp.stop_loss
        ret = np.where(sl_hit, -hyp.stop_loss, raw_ret) - cost
    else:
        ret: np.ndarray = sub[hyp.target_column].to_numpy() * side - cost
    t, p = stats.ttest_1samp(ret, 0.0)
    # Зависимость наблюдений (§26): block bootstrap, cluster bootstrap, HAC.
    dep = dependency_stats(ret, sub["symbol"].to_list())
    return {**base,
            "n": n,
            "n_symbols": int(sub["symbol"].n_unique()),
            "n_months": int(sub["open_time"].dt.strftime("%Y-%m").n_unique()),
            "t_stat": float(t), "p_value": float(p),
            "mean_net": float(ret.mean()), "median_net": float(np.median(ret)),
            "winrate": float((ret > 0).mean()),
            "ev_annualized": float(ret.mean()) * 1440 * 365 / hyp.horizon_min,
            "bootstrap_ci": dep["block_bootstrap_ci"],
            "cluster_ci": dep["cluster_bootstrap_ci"],
            "t_hac": dep["t_hac"], "p_hac": dep["p_hac"]}


def benjamini_hochberg(p_values: np.ndarray, q: float) -> np.ndarray:
    """Поправка БХ (§31): булев массив значимых при q (контроль FDR)."""
    p = np.asarray(p_values, dtype=float)
    m = p.size
    if m == 0:
        return np.zeros(0, dtype=bool)
    order = np.argsort(p)
    ranked = p[order] * m / (np.arange(1, m + 1))
    k = 0
    for i in range(m - 1, -1, -1):
        if ranked[i] <= q:
            k = i + 1
            break
    sig = np.zeros(m, dtype=bool)
    sig[order[:k]] = True
    return sig


def benjamini_hochberg_cumulative(
    p_values: np.ndarray,
    prior_p_values: list[float] | None,
    q: float,
) -> tuple[np.ndarray, int, int]:
    """BH по текущему прогону вместе со всеми прошлыми тестами цикла.

    Возвращает (значимость текущих, число прошлых тестов, всего тестов).
    Это не строгий online-FDR, но кумулятивная поправка вместо учёта только
    внутри одного эксперимента.
    """
    prior = np.asarray(prior_p_values or [], dtype=float)
    prior = prior[np.isfinite(prior)]
    current = np.asarray(p_values, dtype=float)
    combined = np.concatenate([prior, current]) if prior.size else current
    sig = benjamini_hochberg(combined, q)
    return sig[prior.size:], int(prior.size), int(combined.size)


# --------------------------------------------------------------------------
# Прогон (§33-34)
# --------------------------------------------------------------------------

def period_bounds() -> dict[str, tuple[datetime, datetime]]:
    """Границы периодов с purge на стыках (конец каждого, кроме последнего)."""
    rows = list(_R["sample_periods"])
    out: dict[str, tuple[datetime, datetime]] = {}
    for i, (name, start, end) in enumerate(rows):
        end_dt = D_v2(end)
        if i < len(rows) - 1:
            end_dt -= _PURGE
        out[name] = (D_v2(start), end_dt)
    return out


def split_periods(events: pl.DataFrame,
                  oos_end: str | None = None) -> dict[str, pl.DataFrame]:
    """Разбиение событий на discovery/validation/oos.

    OOS заморожен: границы берутся только из config/research.toml.
    `oos_end` оставлен для совместимости вызовов и игнорируется — расширение
    holdout превращало его в ещё одну обучающую выборку.
    """
    out: dict[str, pl.DataFrame] = {}
    for name, (start_dt, end_dt) in period_bounds().items():
        out[name] = events.filter(
            (pl.col("open_time") >= start_dt) & (pl.col("open_time") < end_dt))
    return out


def run_research(events: pl.DataFrame,
                 q: float | None = None,
                 cost_survival: float | None = None,
                 hypotheses: list[Hypothesis] | None = None,
                 oos_end: str | None = None,
                 prior_p_values: list[float] | None = None) -> dict:
    """Полный прогон: discovery sweep -> БХ -> validation -> oos -> результат.

    prior_p_values: p-values всех прошлых тестов текущего цикла контроллера;
    BH считается по ним вместе с текущим прогоном. OOS заморожен, oos_end
    игнорируется.
    """
    q = q or _R["bh_q"]
    cost_survival = cost_survival or _R["survival_cost"]
    hypotheses = hypotheses if hypotheses is not None else HYPOTHESES
    periods = split_periods(events, oos_end=oos_end)
    disc, val, oos = periods["discovery"], periods["validation"], periods["oos"]

    rows = []
    for i, hyp in enumerate(hypotheses):
        logger.info("research: %d/%d %s", i + 1, len(hypotheses), hyp.hypothesis_id)
        m = test_hypothesis(disc, hyp, cost_survival)
        m.update({"hypothesis_id": hyp.hypothesis_id, "description": hyp.description,
                  "entry_side": hyp.entry_side, "horizon_min": hyp.horizon_min})
        rows.append(m)
    df = pl.DataFrame(rows).sort("t_stat", descending=True)

    p_arr = np.nan_to_num(df["p_value"].to_numpy(), nan=1.0)
    sig_bh, n_prior, n_total = benjamini_hochberg_cumulative(
        p_arr, prior_p_values, q)

    mask = (sig_bh &
            (df["n"].to_numpy() >= _R["min_events"]) &
            (df["n_symbols"].to_numpy() >= _R["min_unique_symbols"]) &
            (df["n_months"].to_numpy() >= _R["min_months"]) &
            (df["t_stat"].to_numpy() >= _R["min_t_stat"]) &
            (df["mean_net"].to_numpy() > 0))
    candidates = df.filter(pl.Series(mask))

    # Провенанс (§32): тимстэмп, версии, период, издержки, seed — воспроизводимость
    p = Provenance(
        data_version="1.0", config_version="1.0",
        cost_assumptions=list(_R.get("cost_grid_round_trip", [])),
        random_seed=42,
    )
    out = {
        "created_at": datetime.now(tz=timezone.utc).isoformat(),
        "provenance": p.to_dict(),
        "q_bh": q, "cost_survival": cost_survival, "n_hypotheses": len(hypotheses),
        "n_events_total": events.height,
        "n_events": {k: v.height for k, v in periods.items()},
        "n_prior_tests": n_prior, "n_tests_total": n_total,
        "discovery_p_values": [float(x) for x in p_arr],
        "oos_end_actual": str(max(periods["oos"]["open_time"])) if periods["oos"].height else None,
        "discovery_results": df.to_dicts(),
        "candidates": candidates.select("hypothesis_id").to_series().to_list() if candidates.height else [],
        "validation": {}, "oos": {},
        "verdict": "NO_CANDIDATE",
    }

    for cid in out["candidates"]:
        hyp = next(h for h in hypotheses if h.hypothesis_id == cid)
        mv = test_hypothesis(val, hyp, cost_survival)
        mo = test_hypothesis(oos, hyp, cost_survival)
        out["validation"][cid] = mv
        out["oos"][cid] = mo

    return out


def save_result(result: dict) -> str:
    rid = f"research_{datetime.now(tz=timezone.utc):%Y%m%dT%H%M%SZ}"
    (RESULTS_DIR / f"{rid}.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))
    (HYPOTHESES_DIR / "hypotheses_v1.json").write_text(
        json.dumps([h.to_record() for h in HYPOTHESES], indent=2, ensure_ascii=False))
    return rid


def load_latest_result() -> dict | None:
    files = sorted(RESULTS_DIR.glob("research_*.json"))
    return json.loads(files[-1].read_text()) if files else None