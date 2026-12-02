"""Отображение: рисунки отчёта, сцена полёта, видео и живое окно.

Слой только читает данные миссии и не меняет физику. Тяжёлые подмодули
(видео, живое окно) подгружаются по месту: расчёт отчёта не требует ffmpeg.
"""

from mission.view import theme
from mission.view.figures import build_all_figures
from mission.view.scene import Scene, build_scene

__all__ = ["Scene", "build_all_figures", "build_scene", "theme"]


def __getattr__(name):
    """Ленивый доступ к видеорендеру: `mission.view.render_video`."""
    if name == "render_video":
        from mission.view.video import render_video

        return render_video
    raise AttributeError(name)
