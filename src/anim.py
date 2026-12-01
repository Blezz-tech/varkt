"""Совместимая обёртка: анимация миссии.

Кадр строит слой отображения (`mission.view.video`), геометрию полёта —
`mission.view.scene`, физику — `mission.physics`.

Запуск:  python3 src/anim.py [--out out/mission.mp4] [--fps 30] [--seconds 22]
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from mission.config import OUT  # noqa: E402
from mission.model import build_mission  # noqa: E402
from mission.view.video import render_video  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description="Анимация полёта миссии")
    ap.add_argument("--out", default=os.path.join(OUT, "mission.mp4"))
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--seconds", type=int, default=22)
    args = ap.parse_args()
    render_video(build_mission(), args.out, fps=args.fps, seconds=args.seconds)


if __name__ == "__main__":
    main()
