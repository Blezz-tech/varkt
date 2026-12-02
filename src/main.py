"""Миссия «Земля — Юпитер»: расчёт, рисунки, сводки и ролик полёта.

Подкоманды:
  report — рисунки 1–8, summary.json, launch.json, checks.json и сводки;
  video  — ролик полёта out/mission.mp4;
  all    — всё сразу (поведение по умолчанию).

Модель и отображение лежат в `src/modules/` (пакет `mission`), эта точка
входа только разбирает аргументы и вызывает нужный сценарий.
Запуск:  python3 src/main.py [report|video|all] [опции]
"""

from __future__ import annotations

import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "modules"))

from mission.config import OUT  # noqa: E402
from mission.model import build_mission  # noqa: E402


def cmd_report() -> None:
    """Рисунки, JSON-сводки и текстовый протокол расчёта."""
    from mission.report import build_report

    build_report(build_mission())


def cmd_video(args) -> bool:
    """Собрать ролик; False, если в окружении нет кодировщика ffmpeg."""
    from mission.view.video import render_video

    try:
        render_video(build_mission(), args.out, fps=args.fps, seconds=args.seconds)
    except RuntimeError as e:
        print(f"Видео пропущено: {e}")
        return False
    return True


def cmd_all(args) -> None:
    """Отчёт целиком плюс ролик: так собираются материалы сдачи."""
    from mission.report import build_report
    from mission.view.video import render_video

    mission = build_mission()
    build_report(mission)
    try:
        render_video(mission, args.out, fps=args.fps, seconds=args.seconds)
        tail = f", видео {args.out}"
    except RuntimeError as e:
        print(f"Видео пропущено: {e}")
        tail = " (без видео)"
    print(f"\nГотово: рисунки и сводки в {OUT}{tail}")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Миссия Земля — Юпитер: расчёт и показ полёта")
    ap.add_argument("command", nargs="?", default="all", choices=["report", "video", "all"],
                    help="что выполнить (по умолчанию all)")
    ap.add_argument("--out", default=os.path.join(OUT, "mission.mp4"), help="путь к видео")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--seconds", type=int, default=22)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "report":
        cmd_report()
        return 0
    if args.command == "video":
        return 0 if cmd_video(args) else 1
    cmd_all(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
