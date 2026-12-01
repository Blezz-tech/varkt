"""Совместимая обёртка: расчёт модели перелёта и пролёта.

Сам расчёт живёт в пакете `mission` (слой `mission.physics`), сборка — в
`mission.model`. Этот файл оставлен для привычного запуска:
`python3 src/sim.py` печатает протокол расчёта рисунков 1–5 и пишет
`out/summary.json`.
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from main import print_flyby, print_transfer, print_verification  # noqa: E402
from mission.model import build_mission  # noqa: E402
from mission.view.figures import (  # noqa: E402
    fig_design_map, fig_oberth, fig_scaling, fig_trajectory, fig_verify,
)


def main() -> None:
    ap = argparse.ArgumentParser(description="Модель перелёта и пролёта у Юпитера")
    ap.add_argument("--out", default=None, help="каталог для рисунков и summary.json")
    args = ap.parse_args()

    mission = build_mission()

    # Рисунки 1–5 и сводка (те же файлы, что и у общей программы)
    from mission.config import OUT
    out = args.out or OUT
    fig_trajectory(mission, os.path.join(out, "fig1_trajectory.png"))
    fig_design_map(mission, os.path.join(out, "fig2_design_map.png"))
    d_rk4, d_formula = fig_verify(mission, os.path.join(out, "fig3_verification.png"))
    fig_oberth(mission, os.path.join(out, "fig4_oberth.png"))
    fig_scaling(mission, os.path.join(out, "fig5_scaling.png"))

    print_transfer(mission)
    print_flyby(mission)
    print_verification(
        mission,
        dict(delta_rk4_soi_deg=d_rk4, delta_formula_deg=d_formula),
    )

    from main import dump_artifacts, write_checks
    checks = dict(delta_rk4_soi_deg=d_rk4, delta_formula_deg=d_formula)
    dump_artifacts(mission, checks)
    write_checks(mission, checks, out)
    print(f"\nРезультаты и 5 графиков сохранены в: {out}")


if __name__ == "__main__":
    main()
