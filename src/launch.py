"""Совместимая обёртка: взлёт ракеты и топливный баланс миссии.

Расчёты — в `mission.physics.vehicle` (динамика ступеней) и
`mission.flight` (программа выведения, импульсы, отстыковки). Здесь остаётся
привычная точка запуска: `python3 src/launch.py` печатает протокол, рисует
рисунки 6–7 и пишет `out/launch.json`.
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from main import dump_launch, print_balance, print_launch  # noqa: E402
from mission.model import build_mission  # noqa: E402
from mission.view.figures import fig_launch, fig_mass  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description="Взлёт ракеты и топливный баланс")
    ap.add_argument("--out", default=None, help="каталог для рисунков и launch.json")
    args = ap.parse_args()

    from mission.config import OUT
    out = args.out or OUT
    mission = build_mission()
    fig_launch(mission, os.path.join(out, "fig6_launch.png"))
    fig_mass(mission, os.path.join(out, "fig7_mass.png"))
    print_launch(mission)
    print_balance(mission)
    dump_launch(mission)
    print(f"\nМодель взлёта и баланса сохранены в: {out} "
          f"(fig6_launch.png, fig7_mass.png, launch.json)")


if __name__ == "__main__":
    main()
