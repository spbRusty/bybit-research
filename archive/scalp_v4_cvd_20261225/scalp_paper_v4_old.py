"""Shadow-paper v4: v1 + направление впитывания tr_cvd_30s > 0."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from config.settings import DATA  # noqa: E402
from src.scalp_shadow_runner import run_paper  # noqa: E402

STATE_DIR = DATA / "paper" / "scalp_shadow_v4"
FROZEN_AT_MS = 1798118155000  # 2026-12-24 16:15:55 МСК, старт форварда v4
CONDITION = ("(pl.col('tr_absorption_30s') gt 1.56595) & "
             "(pl.col('ob_spread_bps') gt 19.9667) & "
             "(pl.col('tr_cvd_30s') gt 0.0)")
EXTRA = {"filter": "tr_cvd_30s gt 0.0", "disc_net": 18.56,
         "val_net": 12.50, "oos_net": 19.29,
         "source": "анализ форвардных сделок 2026-12-24"}


def main() -> int:
    return run_paper("v4", STATE_DIR, CONDITION, "maker_maker", "short", 180,
                     "net_maker_maker_short_180s", FROZEN_AT_MS, EXTRA)


if __name__ == "__main__":
    sys.exit(main())
