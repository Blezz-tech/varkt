"""Покадровый рендер полёта в mp4: общий план, врезки и информационные панели.

Ролик не считает физику сам: каждый кадр берётся из `sampling.sample_frame`
(положение аппарата, планет, камера, врезки, панель), поэтому на экране
ровно то, что посчитала модель миссии.
"""

from __future__ import annotations

import os
import shutil

import numpy as np

import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter, FuncAnimation
from matplotlib.patches import Circle

from mission.config import (
    A_EARTH, A_JUPITER, A_SATURN, E_SATURN, OUT, R_EARTH, R_JUPITER, V_ORBIT_TARGET,
)
from mission.view import theme as th
from mission.view.scene import EXAG, MAIN_ASPECT, Scene, build_scene
from mission.view.sampling import FrameState, layout, sample_frame


def _ffmpeg_path() -> str:
    """Путь к ffmpeg: встроенный из imageio-ffmpeg, иначе системный.

    Рендер видео — единственное место, где нужен внешний кодировщик, поэтому
    зависимость подключается по требованию, а не при импорте модуля.
    """
    try:
        import imageio_ffmpeg
    except ImportError:  # в окружении без пакета остаётся системный ffmpeg
        exe = shutil.which("ffmpeg")
        if exe is None:
            raise RuntimeError(
                "видео не собрать без кодировщика ffmpeg. Варианты: "
                "pip install imageio-ffmpeg (пакет для venv) либо системный ffmpeg "
                "(в nix-shell он подключается сам, см. shell.nix). "
                "Остальные материалы собираются без него: python3 src/main.py report"
            ) from None
        return exe
    exe = imageio_ffmpeg.get_ffmpeg_exe()
    os.environ["PATH"] = os.path.dirname(exe) + os.pathsep + os.environ.get("PATH", "")
    return exe


def _fade_artists(ax):
    """Все художники врезки, включая метки-тики и стрелки annotate."""
    arts = list(ax.lines) + list(ax.patches) + list(ax.texts)
    for t in ax.texts:
        ap = getattr(t, "arrow_patch", None)
        if ap is not None:
            arts.append(ap)
    for axis in (ax.xaxis, ax.yaxis):
        arts.extend(axis.get_ticklines())
    return arts


def _alpha_base(ax) -> dict:
    """Базовые прозрачности художников врезки (для плавных переходов)."""
    return {id(c): (c.get_alpha() if c.get_alpha() is not None else 1.0)
            for c in _fade_artists(ax)}


def set_ax_alpha(ax, base: dict, a: float) -> None:
    """Плавно показать/скрыть врезку целиком (фон, рамка, подписи, содержимое)."""
    ax.patch.set_alpha(a)
    for sp in ax.spines.values():
        sp.set_alpha(a)
    ax.title.set_alpha(a)
    ax.xaxis.label.set_alpha(a)
    ax.yaxis.label.set_alpha(a)
    for t in list(ax.get_xticklabels()) + list(ax.get_yticklabels()):
        t.set_alpha(a)
    for c in _fade_artists(ax):
        c.set_alpha(a * base.get(id(c), 1.0))


class _Stage:
    """Художники кадра: главный план, две врезки и служебные подписи.

    Сцена содержит только геометрию, поэтому все линии создаются один раз,
    а кадр меняет лишь их данные и видимость.
    """

    def __init__(self, fig, scene: Scene):
        self.fig = fig
        self.scene = scene
        self._main_plan()
        self._earth_inset()
        self._jupiter_inset()
        self.base_e = _alpha_base(self.ax_e)
        self.base_j = _alpha_base(self.ax_j)
        self.info = fig.text(0.70, 0.50, "", va="top", fontsize=9.8, family="monospace")
        self.phase_txt = fig.text(0.70, 0.045, "", fontsize=9.8)
        self.jupiter_history: list[np.ndarray] = []
        bar = fig.add_axes([0.055, 0.055, 0.60, 0.015])
        bar.set_xlim(0, 1)
        bar.set_ylim(0, 1)
        bar.axis("off")
        bar.add_patch(plt.Rectangle((0, 0), 1, 1, color="#e8eaed"))
        self.prog = bar.add_patch(plt.Rectangle((0, 0), 0, 1, color="#1a73e8"))

    def _main_plan(self) -> None:
        """Главный план: орбиты планет, точка встречи, следы и отметки тел."""
        ax = self.ax = self.fig.add_axes([0.055, 0.13, 0.60, 0.80])
        ax.set_aspect("equal")
        ax.set_xlim(-2350, 2350)
        ax.set_ylim(-1980, 1420)
        ax.set_xlabel("x, млн км")
        ax.set_ylabel("y, млн км")
        ax.set_title("Непрерывный полёт: старт с Земли → орбита → Юпитер → уход из системы")

        th_axis = np.linspace(0, 2 * np.pi, 600)
        ax.plot(A_EARTH * np.cos(th_axis) / 1e9, A_EARTH * np.sin(th_axis) / 1e9,
                color=th.C_LIGHT_BLUE, lw=1.1, label="орбита Земли")
        ax.plot(A_JUPITER * np.cos(th_axis) / 1e9, A_JUPITER * np.sin(th_axis) / 1e9,
                color=th.C_GREEN, lw=1.2, label="орбита Юпитера")
        b_ee = A_SATURN * np.sqrt(1.0 - E_SATURN ** 2)
        xe, ye = A_SATURN * np.cos(th_axis) - A_SATURN * E_SATURN, b_ee * np.sin(th_axis)
        om = np.radians(260)
        ax.plot((xe * np.cos(om) - ye * np.sin(om)) / 1e9,
                (xe * np.sin(om) + ye * np.cos(om)) / 1e9,
                color=th.C_GRAY, lw=1.1, ls="--", label="орбита Сатурна")
        ax.plot([-A_JUPITER / 1e9], [0.0], marker="X", ms=9, color=th.C_RED,
                mec="#202124", mew=0.8, zorder=3, label="точка встречи")
        ax.plot([0], [0], "o", ms=13, color=th.C_YELLOW, label="Солнце (звезда)")

        self.jupiter_trail, = ax.plot([], [], color=th.C_GREEN, lw=2.5, alpha=0.35,
                                      label="путь Юпитера по орбите")
        self.line_t, = ax.plot([], [], color=th.C_RED, lw=1.9,
                               label="межпланетный перелёт Земля → Юпитер")
        self.line_p, = ax.plot([], [], color=th.C_ORANGE, lw=2.3,
                               label="траектория ухода из системы")
        self.earth_dot, = ax.plot([], [], "o", ms=6.5, color=th.C_BLUE, zorder=4, label="Земля")
        self.jupiter_dot, = ax.plot([], [], "o", ms=10.5, color=th.C_GREEN, mec="#1b5e20",
                                    mew=1.1, zorder=5, label="Юпитер")
        self.ship, = ax.plot([], [], "o", ms=8.5, color="white", mec="#202124", mew=1.5,
                             zorder=6, label="КА")
        ax.legend(loc="upper right", fontsize=7.0)

    def _earth_inset(self) -> None:
        """Врезка «Система Земли»: диск, орбита 100 км (высота ×20) и трек выведения."""
        ax_e = self.ax_e = self.fig.add_axes([0.70, 0.56, 0.28, 0.36])
        ax_e.set_aspect("equal", adjustable="box")
        ax_e.set_xlim(-5.6, 5.6)
        ax_e.set_ylim(2.4, 10.6)
        ax_e.grid(False)
        ax_e.set_title("Система Земли: вывод на орбиту 100 км (h ×20)", fontsize=9.2)
        ax_e.tick_params(labelsize=7.5)
        ax_e.set_xlabel("x, тыс. км", fontsize=8)
        ax_e.set_ylabel("y, тыс. км", fontsize=8)
        r_ring = (R_EARTH + EXAG * V_ORBIT_TARGET) / 1e6
        ax_e.add_patch(Circle((0, 0), R_EARTH / 1e6, color=th.C_BLUE, alpha=0.9, zorder=2))
        ax_e.add_patch(Circle((0, 0), r_ring, fill=False, ls="--", color="#5f6368",
                              lw=1.2, zorder=3))
        ax_e.text(0.0, 4.3, "Земля", fontsize=8.5, color="white", ha="center", zorder=4)
        ax_e.text(r_ring * 0.40, r_ring * 0.98, "орбита 100 км", fontsize=7.5,
                  color="#5f6368", ha="center", zorder=4)
        self.e_path, = ax_e.plot([], [], color=th.C_ORANGE, lw=3.0, zorder=5)
        self.e_sep, = ax_e.plot([], [], "x", ms=7, color="#5f6368", mew=1.6, zorder=6)
        self.e_ship, = ax_e.plot([], [], "o", ms=6.0, color=th.C_RED, mec="white",
                                 mew=1.2, zorder=7)

    def _jupiter_inset(self) -> None:
        """Врезка «Система Юпитера»: диск, стрелка скорости планеты и ветвь пролёта."""
        ax_j = self.ax_j = self.fig.add_axes([0.70, 0.56, 0.28, 0.36])
        ax_j.set_aspect("equal", adjustable="box")
        ax_j.set_xlim(-700.0, 700.0)
        ax_j.set_ylim(-700.0, 700.0)
        ax_j.grid(False)
        ax_j.set_title("Система Юпитера (h_p = 200 км, δ = 158°)", fontsize=9.2)
        ax_j.tick_params(labelsize=7.5)
        ax_j.set_xlabel("x, тыс. км", fontsize=8)
        ax_j.set_ylabel("y, тыс. км", fontsize=8)
        ax_j.add_patch(Circle((0, 0), R_JUPITER / 1e6, color=th.C_GREEN, alpha=0.9, zorder=3))
        self.v_arrow = ax_j.annotate("", xy=(0, -330), xytext=(0, 0),
                                     arrowprops=dict(arrowstyle="->", color="#1b5e20", lw=1.6))
        self.v_text = ax_j.text(28, -320, "v_Юпитера", fontsize=8, color="#1b5e20")
        ax_j.plot(self.scene.local_flyby[:, 0] / 1e6, self.scene.local_flyby[:, 1] / 1e6,
                  color=th.C_ORANGE, lw=1.0, alpha=0.30, ls="--", zorder=1)
        self.zline, = ax_j.plot([], [], color=th.C_ORANGE, lw=2.0, zorder=4)
        self.zship, = ax_j.plot([], [], "o", ms=8.5, color=th.C_RED, mec="white",
                                mew=1.2, zorder=6)
        self.burn_flash, = ax_j.plot([], [], "*", ms=15, color=th.C_YELLOW, mec=th.C_ORANGE,
                                     zorder=7)


def _draw_trails(stage: _Stage, st: FrameState) -> None:
    """Дорисовать следы до текущего положения аппарата."""
    sc = stage.scene
    paths = {
        "ascent": np.vstack([sc.ascent.path, sc.ascent.coast]),
        "transfer": sc.path_transfer,
        "flyby": sc.path_flyby,
        "escape": sc.path_post,
    }
    if st.trail == "ascent":
        p = paths["ascent"][:st.trail_index + 1]
        stage.e_path.set_data(p[:, 0], p[:, 1])
    elif st.trail == "transfer":
        p = paths["transfer"][:st.trail_index + 1]
        stage.line_t.set_data(p[:, 0] / 1e9, p[:, 1] / 1e9)
    elif st.trail == "escape":
        p = paths["escape"][:st.trail_index + 1]
        stage.line_p.set_data(p[:, 0] / 1e9, p[:, 1] / 1e9)


def _draw_insets(stage: _Stage, st: FrameState) -> None:
    """Показать содержимое той врезки, которая видна в этом кадре."""
    if st.inset == "earth":
        stage.e_ship.set_data([st.inset_ship[0]], [st.inset_ship[1]])
        if st.separation_shown:
            sep = stage.scene.ascent.points[stage.scene.ascent.sep_index]
            stage.e_sep.set_data([sep["x"]], [sep["y"]])
    elif st.inset == "jupiter":
        loc = stage.scene.local_flyby[:st.inset_index + 1] / 1e6
        stage.zline.set_data(loc[:, 0], loc[:, 1])
        stage.zship.set_data([st.inset_ship[0] / 1e6], [st.inset_ship[1] / 1e6])
        if st.burn_flash:
            stage.burn_flash.set_data([st.inset_ship[0] / 1e6], [st.inset_ship[1] / 1e6])
        else:
            stage.burn_flash.set_data([], [])

    if st.phase.key == "flyby":       # рамка врезки следует за удалением от Юпитера
        hw = st.inset_hw
        stage.ax_j.set_xlim(-hw, hw)
        stage.ax_j.set_ylim(-hw, hw)
        stage.v_arrow.xy = (0.0, -0.47 * hw)
        stage.v_text.set_position((0.04 * hw, -0.44 * hw))


def render_video(mission, out_path: str | None = None, fps: int = 30,
                 seconds: int = 22, scene: Scene | None = None) -> str:
    """Отрисовать ролик полёта и вернуть путь к файлу."""
    th.apply_animation_style()
    plt.rcParams["animation.ffmpeg_path"] = _ffmpeg_path()   # раньше расчёта кадров
    sc = scene or build_scene(mission)
    total = layout(mission).total
    out_path = out_path or os.path.join(OUT, "mission.mp4")

    fig = plt.figure(figsize=(12.8, 7.2))
    stage = _Stage(fig, sc)
    n_frames = fps * seconds

    def frame(i: int):
        """Один кадр: состояние из модели, затем перенос на экран."""
        st = sample_frame(sc, mission, total * i / max(1, n_frames - 1))
        cx, cy, hw = st.camera
        stage.ax.set_xlim(cx - hw, cx + hw)
        stage.ax.set_ylim(cy - hw / MAIN_ASPECT, cy + hw / MAIN_ASPECT)
        _draw_trails(stage, st)
        _draw_insets(stage, st)

        set_ax_alpha(stage.ax_e, stage.base_e, st.alpha_earth)
        set_ax_alpha(stage.ax_j, stage.base_j, st.alpha_jupiter)

        stage.jupiter_history.append(st.jupiter / 1e9)
        jh = np.array(stage.jupiter_history)
        stage.jupiter_trail.set_data(jh[:, 0], jh[:, 1])
        stage.earth_dot.set_data([st.earth[0] / 1e9], [st.earth[1] / 1e9])
        stage.jupiter_dot.set_data([st.jupiter[0] / 1e9], [st.jupiter[1] / 1e9])
        if st.zoom < 0.3:             # на крупном плане аппарат не дублируется
            stage.ship.set_data([st.ship[0] / 1e9], [st.ship[1] / 1e9])
        else:
            stage.ship.set_data([], [])

        stage.prog.set_width(i / max(1, n_frames - 1))
        stage.phase_txt.set_text(st.phase_caption)
        stage.info.set_text("\n".join(f"{k:<16}: {v}" for k, v in st.info))
        return []

    anim = FuncAnimation(fig, frame, frames=n_frames, interval=1000 / fps, blit=False)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    writer = FFMpegWriter(fps=fps, bitrate=2600,
                          metadata={"title": "Earth Launch to Jupiter Flyby & System Escape"})
    anim.save(out_path, writer=writer, dpi=100)
    plt.close(fig)
    print(f"Видео сохранено: {out_path}")
    return out_path
