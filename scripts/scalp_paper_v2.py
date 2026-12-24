"""Shadow-paper v2: v1 + фильтр tr_rel_vol_30s > 10.387514 (из скана фильтров)."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from config.settings import DATA  # noqa: E402
from src.scalp_shadow_runner import run_paper  # noqa: E402

STATE_DIR = DATA / "paper" / "scalp_shadow_v2"
FROZEN_AT_MS = 1798118155000  # 2026-12-24 16:15:55 МСК, старт форварда v2
CONDITION = ("(pl.col('tr_absorption_30s') gt 1.56595) & "
             "(pl.col('ob_spread_bps') gt 19.9667) & "
             "(pl.col('tr_rel_vol_30s') gt 10.387514)")
EXTRA = {"filter": "tr_rel_vol_30s gt 10.387514", "disc_net": 13.17,
         "val_net": 15.12, "oos_net": 18.68,
         "source": "scalp_filters_20261224T131817Z.json"}


def main() -> int:
    return run_paper("v2", STATE_DIR, CONDITION, "maker_maker", "short", 180,
                     "net_maker_maker_short_180s", FROZEN_AT_MS, EXTRA)


if __name__ == "__main__":
    sys.exit(main())
