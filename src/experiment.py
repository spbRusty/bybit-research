"""Experiment — единица работы Research Controller (docs/research_controller_design.md §1).

Неизменяемая запись эксперимента плюс чистые builder'ы, которые превращают
оси поиска (§2) в первоклассные `research.Hypothesis`. Никакого I/O и никакой
зависимости от pipeline — это позволяет тестировать выбор контроллера без данных.

`hypothesis_specs=None` означает «не инжектировать»: pipeline строит гипотезы
сам (baseline + generator + mr). Так делаются семейства `baseline/generator/ob`,
которым для порогов нужны фактические события.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone

MODES = (
    "BASELINE",
    "THRESHOLD_SWEEP",
    "HORIZON_SWEEP",
    "REGIME_SWEEP",
    "CONDITIONAL",
    "FAMILY_SWITCH",
)

# Поля Hypothesis, участвующие в config_hash и в персистентной записи спека.
# created_at/status исключены намеренно: иначе хеш и дедупликация недетерминированы.
_SPEC_FIELDS = (
    "hypothesis_id",
    "condition",
    "entry_side",
    "horizon_min",
    "target_column",
    "stop_loss",
    "version",
)


def utc_now_iso(now: datetime | None = None) -> str:
    return (now or datetime.now(tz=timezone.utc)).isoformat()


def spec_record(hyp) -> dict:
    """Детерминированная запись Hypothesis для хеша/персистентности."""
    return {f: getattr(hyp, f) for f in _SPEC_FIELDS}


def compute_experiment_hash(mode: str, parameters: dict,
                            hypothesis_specs: list[dict]) -> str:
    """sha256 от mode + sorted(parameters) + hypothesis_specs, БЕЗ результатов.

    Результаты (discovery/validation/OOS) не участвуют: повторный расчёт того же
    спека даёт тот же хеш, а ledger дедуплицирует конфигурации (§4). OOS в выборе
    следующего эксперимента не участвует (инвариант 6/7).
    """
    payload = {
        "mode": mode,
        "parameters": parameters,
        "hypothesis_specs": hypothesis_specs,
    }
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


def make_experiment_id(existing_ids, now: datetime | None = None) -> str:
    ts = (now or datetime.now(tz=timezone.utc)).strftime("%Y%m%dT%H%M%SZ")
    base = f"EXP_{ts}"
    if base not in existing_ids:
        return base
    i = 1
    while f"{base}_{i}" in existing_ids:
        i += 1
    return f"{base}_{i}"


# --------------------------------------------------------------------------
# Experiment record (§1)
# --------------------------------------------------------------------------

@dataclass
class Experiment:
    experiment_id: str
    parent_experiment_id: str | None
    cycle_id: str
    config_hash: str
    mode: str
    parameters: dict
    hypothesis_specs: list[dict]
    created_at_utc: str
    dataset_boundary: dict
    status: str = "RUNNING"          # RUNNING|DONE|FAILED|SKIPPED
    discovery_result: dict | None = None
    validation_result: dict | None = None
    oos_result: dict | None = None
    critic_result: dict | None = None
    final_verdict: str | None = None
    reject_diagnosis: dict | None = None
    acceptance_report: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)

    @staticmethod
    def from_dict(d: dict) -> "Experiment":
        fields = {f for f in Experiment.__dataclass_fields__}
        return Experiment(**{k: v for k, v in d.items() if k in fields})


# --------------------------------------------------------------------------
# Оси поиска -> Hypothesis (§2)
# --------------------------------------------------------------------------

def condition_for(column: str, operator: str, threshold: float) -> str:
    """Условие признака (НЕ приёмки). Поддерживаются gt/lt из дискретных сеток."""
    if operator == "gt":
        return f"pl.col('{column}') > {threshold:.6g}"
    if operator == "lt":
        return f"pl.col('{column}') < {threshold:.6g}"
    raise ValueError(f"Unsupported operator for sweep: {operator}")


def mr_hypotheses(thresholds: list[float], horizons: list[int]) -> list:
    """MR-семья: close/SMA120-1 < thr + green -> long (единый источник с orchestrator)."""
    from src.research import Hypothesis

    hyps = []
    for thr in thresholds:
        for h in horizons:
            hyps.append(Hypothesis(
                hypothesis_id=f"MR_SMA120_t{abs(thr) * 100:.0f}p_h{h}",
                description=f"MR: close/SMA120-1 < {thr} + green -> long {h}m",
                condition=f"(pl.col('mr_sma120') < {thr}) & pl.col('is_green')",
                entry_side="long",
                horizon_min=h,
            ))
    return hyps


def _slug(text: str) -> str:
    return "".join(c if c.isalnum() else "_" for c in text).strip("_")


def build_hypothesis_specs(mode: str, parameters: dict) -> list | None:
    """Строит список Hypothesis для режима/осей. None => отдать pipeline штатную генерацию.

    Sweep-режимы тестируют объявленную сетку по одному признаку (условие), не
    трогая приёмочные пороги. FAMILY_SWITCH=mr строится явно (данные не нужны),
    остальные семейства собирает pipeline (им нужны фактические события для порогов).
    """
    if mode == "BASELINE":
        return None
    if mode == "FAMILY_SWITCH":
        fam = parameters.get("family")
        if fam == "mr":
            return mr_hypotheses(parameters.get("thresholds", []),
                                 parameters.get("horizons", [5, 10, 30]))
        # Явные наборы вместо None: иначе контроллер трижды подряд запускал
        # штатную генерацию (baseline+generator+ob) как один и тот же эксперимент.
        if fam == "baseline":
            from src import research as _r
            return list(_r.HYPOTHESES)
        if fam == "generator":
            return _static_generator_hypotheses(parameters.get("horizons", [5, 10, 30]))
        if fam == "ob":
            return _static_ob_hypotheses()
        return None

    from src.research import Hypothesis

    column = parameters["column"]
    cond = condition_for(column, parameters["operator"], parameters["threshold"])
    side = parameters["entry_side"]

    if mode == "REGIME_SWEEP":
        cond = f"({cond}) & ({parameters['regime_condition']})"
    elif mode == "CONDITIONAL":
        cond = f"({cond}) & ({parameters['second_condition']})"
    elif mode not in ("THRESHOLD_SWEEP", "HORIZON_SWEEP"):
        raise ValueError(f"Unknown mode: {mode}")

    if mode == "HORIZON_SWEEP":
        horizons = [parameters["horizon"]]
    else:
        horizons = list(parameters["horizons"])

    tag = _slug(mode)
    hyps = []
    for h in horizons:
        hyps.append(Hypothesis(
            hypothesis_id=f"RC_{tag}_{_slug(column)}_{h}",
            description=f"[{mode}] {cond} -> {side} @ {h}m",
            condition=cond,
            entry_side=side,
            horizon_min=h,
        ))
    return hyps

# Явные пороги для режима FAMILY_SWITCH (без обращения к данным/событиям).
_GEN_STATIC_THR = {
    "relative_volume_60": ("gt", 2.0), "relative_range": ("gt", 2.0),
    "volume_zscore": ("gt", 2.0), "dist_rolling_high_60": ("gt", 0.0),
    "dist_rolling_low_60": ("lt", 0.0), "breakout_20": ("gt", 0.5),
    "roc_20": ("gt", 0.0), "rsi_14": ("gt", 70.0),
    "corr_btc_60": ("gt", 0.3), "btc_trend_regime": ("gt", 0.0),
}
_OB_STATIC_THR = {
    ("ob_spread_bps", "gt"): 5.0, ("ob_spread_bps", "lt"): 1.0,
    ("ob_imbalance_1", "gt"): 0.5, ("ob_imbalance_1", "lt"): -0.5,
    ("ob_imbalance_5", "gt"): 0.4, ("ob_imbalance_5", "lt"): -0.4,
    ("ob_imbalance_10", "gt"): 0.3, ("ob_imbalance_10", "lt"): -0.3,
    ("ob_top1_share", "gt"): 0.65, ("ob_top1_share", "lt"): 0.35,
    ("ob_depth_change_5_1", "gt"): 0.0, ("ob_depth_change_5_1", "lt"): 0.0,
    ("ob_depth_change_10_1", "gt"): 0.0, ("ob_depth_change_10_1", "lt"): 0.0,
    ("ob_spread_change_1", "gt"): 0.0, ("ob_spread_change_1", "lt"): 0.0,
}


def _static_generator_hypotheses(horizons: list[int]) -> list:
    from src.hypothesis_generator import default_rules
    from src.research import Hypothesis

    out = []
    for rule in default_rules():
        if rule.feature_id not in _GEN_STATIC_THR:
            continue  # пороги этих признаков вычисляются по данным discovery
        op, thr = _GEN_STATIC_THR[rule.feature_id]
        if op != rule.operator:
            thr = 30.0  # rsi_14 lt
        cond = f"pl.col('{rule.feature_id}') {'>' if op == 'gt' else '<'} {thr:.6g}"
        for h in (rule.horizons or tuple(horizons)):
            out.append(Hypothesis(
                hypothesis_id=f"HG_{rule.feature_id}_{op}_{rule.entry_side}_{h}",
                description=f"FAMILY_SWITCH generator: {cond} -> {rule.entry_side} @ {h}m",
                condition=cond, entry_side=rule.entry_side, horizon_min=int(h)))
    return out


def _static_ob_hypotheses() -> list:
    from src.hypothesis_generator import ob_rules
    from src.research import Hypothesis

    out = []
    for rule in ob_rules():
        thr = _OB_STATIC_THR.get((rule.feature_id, rule.operator))
        if thr is None:
            continue
        cond = f"pl.col('{rule.feature_id}') {'>' if rule.operator == 'gt' else '<'} {thr:.6g}"
        for h in (rule.horizons or (5, 10)):
            out.append(Hypothesis(
                hypothesis_id=f"OB_{rule.feature_id}_{rule.operator}_{rule.entry_side}_{h}",
                description=f"FAMILY_SWITCH ob: {cond} -> {rule.entry_side} @ {h}m",
                condition=cond, entry_side=rule.entry_side, horizon_min=int(h)))
    return out
