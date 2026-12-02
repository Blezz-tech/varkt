"""Программный комплекс миссии «Земля — Юпитер».

Слои пакета:
  mission.config       — константы (единый источник для всех слоёв);
  mission.physics      — расчёты: орбиты, перелёт, гипербола пролёта, атмосфера,
                         массовый баланс, справочные данные «Вояджера-2»;
  mission.flight       — полётный контроль: программа крена, порядок включений и
                         отстыковок, журнал событий, расписание фаз;
  mission.view         — отображение: рисунки отчёта, сцена, кадр, видео;
  mission.model        — сборка миссии из физики и полётного плана;
  mission.report       — текстовые сводки и JSON-файлы для отчёта.

Точка входа — `src/main.py`.
"""

__all__ = ["build_mission", "Mission"]


def __getattr__(name):
    if name in ("Mission", "build_mission"):
        from mission.model import Mission, build_mission
        return {"Mission": Mission, "build_mission": build_mission}[name]
    raise AttributeError(name)
