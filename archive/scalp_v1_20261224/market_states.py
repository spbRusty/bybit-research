"""Состояния рынка (накопление/импульс/распределение/пробой) по 1m свечам.

Строго причинно: все окна считаются по прошлым/текущим барам (rolling),
reference-окна (24ч) сдвинуты на shift(1), чтобы не заглядывать в будущее.
"""
from __future__ import annotations

import polars as pl

STATE_COLS = [
    "state_squeeze", "state_accumulation", "state_impulse_up",
    "state_impulse_down", "state_distribution", "state_breakout_up",
    "st_compression", "st_vol_z", "st_range60", "st_ret60", "st_ret240",
]


def compute_minute_states(df: pl.DataFrame) -> pl.DataFrame:
    """df: open_time, high, low, close, turnover (1m, один символ, sorted)."""
    if df.height == 0:
        return pl.DataFrame()
    c = pl.col("close")
    h = pl.col("high")
    l = pl.col("low")
    turn = pl.col("turnover")
    ret1 = c / c.shift(1) - 1.0
    vol60 = turn.rolling_sum(60, min_samples=60)
    base_vol = vol60.rolling_mean(1440, min_samples=720).shift(1)
    vol_z = vol60 / base_vol
    range60 = (h.rolling_max(60, min_samples=60) - l.rolling_min(60, min_samples=60)) / c
    base_range = range60.rolling_mean(1440, min_samples=720).shift(1)
    compression = range60 / base_range
    ret30 = c / c.shift(30) - 1.0
    ret60 = c / c.shift(60) - 1.0
    ret240 = c / c.shift(240) - 1.0
    prev_hi60 = h.rolling_max(60, min_samples=60).shift(1)
    out = df.with_columns([
        compression.alias("st_compression"),
        vol_z.alias("st_vol_z"),
        range60.alias("st_range60"),
        ret60.alias("st_ret60"),
        ret240.alias("st_ret240"),
        ret30.alias("_ret30"),
        c.alias("_c"),
        prev_hi60.alias("_prev_hi60"),
    ]).select(["open_time", "st_compression", "st_vol_z", "st_range60", "st_ret60", "st_ret240", "_ret30", "_c", "_prev_hi60"])
    out = out.with_columns([
        ((pl.col("st_compression") < 0.6) & (pl.col("st_vol_z") < 1.2)).alias("state_squeeze"),
        ((pl.col("st_compression") < 0.6) & (pl.col("st_vol_z") < 1.2)
         & (pl.col("st_ret240").abs() < 0.01)).alias("state_accumulation"),
        ((pl.col("_ret30") > 0.003) & (pl.col("st_vol_z") > 2.0)).alias("state_impulse_up"),
        ((pl.col("_ret30") < -0.003) & (pl.col("st_vol_z") > 2.0)).alias("state_impulse_down"),
        ((pl.col("st_ret240") > 0.01) & (pl.col("st_vol_z") > 1.5)
         & (pl.col("_ret30").abs() < 0.001)).alias("state_distribution"),
        ((pl.col("st_compression").shift(1) < 0.7) & (pl.col("_c") > pl.col("_prev_hi60"))
         & (pl.col("st_vol_z") > 1.5)).alias("state_breakout_up"),
    ])
    out = out.with_columns([
        pl.when(pl.col(c).is_null()).then(None).otherwise(pl.col(c).cast(pl.Float32)).alias(c)
        for c in ("state_squeeze", "state_accumulation", "state_impulse_up",
                  "state_impulse_down", "state_distribution", "state_breakout_up")
    ]).with_columns([
        pl.col(c).fill_null(0.0).cast(pl.Float32) for c in STATE_COLS[:6]
    ])
    return out.select(["open_time"] + STATE_COLS)
