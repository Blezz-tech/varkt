"""Отображение: рисунки отчёта, сцена полёта, видео и живое окно.

Слой только читает данные миссии и не меняет физику.
"""

from mission.view import theme
from mission.view.figures import build_all_figures
from mission.view.scene import Scene, build_scene
from mission.view.video import render_video

__all__ = ["Scene", "build_all_figures", "build_scene", "render_video", "theme"]
