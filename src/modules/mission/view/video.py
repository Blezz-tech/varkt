"""Покадровый рендер полёта в mp4: общий план, врезки и информационные панели.

Видео — один из потребителей сцены. Оно читает моменты фаз из расписания
миссии и журнал событий, поэтому подписи в кадре совпадают с отчётом.
"""

from __future__ import annotations

import math
import os
import shutil

import numpy as np

import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter, FuncAnimation
from matplotlib.patches import Circle

from mission.config import (
    A_EARTH, A_JUPITER, A_SATURN, DAY, E_SATURN, MU_SUN, OUT, R_EARTH, R_JUPITER,
    V_ORBIT_TARGET,
)
from mission.flight.events import EventKind
from mission.view import theme as th
from mission.view.scene import EXAG, Scene, build_scene, sstep
from mission.view.sampling import screen_durations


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


#: Длительности фаз видео, с (сумма — длина ролика по умолчанию)
T0, T1, T2, T3 = 4.0, 6.0, 7.0, 5.0
TOTAL = T0 + T1 + T2 + T3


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


def _ascent_caption(mission, t_now: float) -> str:
    """Текущее действие на участке выведения по журналу событий."""
    caption = "взлёт"
    for ev in mission.log.events:
        if ev.phase != "выведение" or ev.t > t_now + 1e-9:
            continue
        if ev.kind is EventKind.LIFTOFF:
            caption = "взлёт"
        elif ev.kind is EventKind.IGNITION:
            caption = ev.code
        elif ev.kind is EventKind.CUTOFF:
            caption = ev.code.replace("cutoff", "сгорание")
        elif ev.kind is EventKind.SEPARATION:
            caption = ev.label
    return caption


def render_video(mission, out_path: str | None = None, fps: int = 30,
                 seconds: int = 22, scene: Scene | None = None) -> str:
    """Отрисовать ролик полёта и вернуть путь к файлу."""
    th.apply_animation_style()
    plt.rcParams["animation.ffmpeg_path"] = _ffmpeg_path()   # раньше расчёта кадров
    sc = scene or build_scene(mission)
    tr = mission.transfer
    asc = mission.ascent
    out_path = out_path or os.path.join(OUT, "mission.mp4")

    fig = plt.figure(figsize=(12.8, 7.2))
    ax = fig.add_axes([0.055, 0.13, 0.60, 0.80])
    ax.set_aspect("equal")
    ax.set_xlim(-2350, 2350)
    ax.set_ylim(-1980, 1420)
    ax.set_xlabel("x, млн км")
    ax.set_ylabel("y, млн км")
    ax.set_title("Непрерывный полёт: старт с Земли → орбита → Юпитер → уход из системы")

    th_axis = np.linspace(0, 2 * np.pi, 600)
    ax.plot(A_EARTH * np.cos(th_axis) / 1e9, A_EARTH * np.sin(th_axis) / 1e9,
            color="#8ab4f8", lw=1.1, label="орбита Земли")
    ax.plot(A_JUPITER * np.cos(th_axis) / 1e9, A_JUPITER * np.sin(th_axis) / 1e9,
            color="#34a853", lw=1.2, label="орбита Юпитера")
    b_ee = A_SATURN * math.sqrt(1.0 - E_SATURN ** 2)
    xe, ye = A_SATURN * np.cos(th_axis) - A_SATURN * E_SATURN, b_ee * np.sin(th_axis)
    om = math.radians(260)
    ax.plot((xe * math.cos(om) - ye * math.sin(om)) / 1e9,
            (xe * math.sin(om) + ye * math.cos(om)) / 1e9,
            color="#9aa0a6", lw=1.1, ls="--", label="орбита Сатурна")
    ax.plot([-A_JUPITER / 1e9], [0.0], marker="X", ms=9, color="#ea4335",
            mec="#202124", mew=0.8, zorder=3, label="точка встречи")
    ax.plot([0], [0], "o", ms=13, color="#fbbc04", label="Солнце (звезда)")

    jupiter_trail, = ax.plot([], [], color="#34a853", lw=2.5, alpha=0.35,
                             label="путь Юпитера по орбите")
    line_t, = ax.plot([], [], color="#ea4335", lw=1.9, label="межпланетный перелёт Земля → Юпитер")
    line_p, = ax.plot([], [], color="#e37400", lw=2.3, label="траектория ухода из системы")
    earth_dot, = ax.plot([], [], "o", ms=6.5, color="#1a73e8", zorder=4, label="Земля")
    jupiter_dot, = ax.plot([], [], "o", ms=10.5, color="#34a853", mec="#1b5e20", mew=1.1,
                           zorder=5, label="Юпитер")
    ship, = ax.plot([], [], "o", ms=8.5, color="white", mec="#202124", mew=1.5, zorder=6, label="КА")
    ax.legend(loc="upper right", fontsize=7.0)

    # --- Врезка «Система Земли» -------------------------------------------------------
    ax_e = fig.add_axes([0.70, 0.56, 0.28, 0.36])
    ax_e.set_aspect("equal", adjustable="box")
    ax_e.set_xlim(-5.6, 5.6)
    ax_e.set_ylim(2.4, 10.6)
    ax_e.grid(False)
    ax_e.set_title("Система Земли: вывод на орбиту 100 км (h ×20)", fontsize=9.2)
    ax_e.tick_params(labelsize=7.5)
    ax_e.set_xlabel("x, тыс. км", fontsize=8)
    ax_e.set_ylabel("y, тыс. км", fontsize=8)
    r_ring = (R_EARTH + EXAG * V_ORBIT_TARGET) / 1e6
    ax_e.add_patch(Circle((0, 0), R_EARTH / 1e6, color="#1a73e8", alpha=0.9, zorder=2))
    ax_e.add_patch(Circle((0, 0), r_ring, fill=False, ls="--", color="#5f6368", lw=1.2, zorder=3))
    ax_e.text(0.0, 4.3, "Земля", fontsize=8.5, color="white", ha="center", zorder=4)
    ax_e.text(r_ring * 0.40, r_ring * 0.98, "орбита 100 км", fontsize=7.5,
              color="#5f6368", ha="center", zorder=4)
    e_path, = ax_e.plot([], [], color="#e37400", lw=3.0, zorder=5)
    e_sep, = ax_e.plot([], [], "x", ms=7, color="#5f6368", mew=1.6, zorder=6)
    e_ship, = ax_e.plot([], [], "o", ms=6.0, color="#ea4335", mec="white", mew=1.2, zorder=7)

    # --- Врезка «Система Юпитера» -----------------------------------------------------
    ax_j = fig.add_axes([0.70, 0.56, 0.28, 0.36])
    ax_j.set_aspect("equal", adjustable="box")
    ax_j.set_xlim(-700.0, 700.0)
    ax_j.set_ylim(-700.0, 700.0)
    ax_j.grid(False)
    ax_j.set_title("Система Юпитера (h_p = 200 км, δ = 158°)", fontsize=9.2)
    ax_j.tick_params(labelsize=7.5)
    ax_j.set_xlabel("x, тыс. км", fontsize=8)
    ax_j.set_ylabel("y, тыс. км", fontsize=8)
    ax_j.add_patch(Circle((0, 0), R_JUPITER / 1e6, color="#34a853", alpha=0.9, zorder=3))
    v_arrow = ax_j.annotate("", xy=(0, -330), xytext=(0, 0),
                            arrowprops=dict(arrowstyle="->", color="#1b5e20", lw=1.6))
    v_text = ax_j.text(28, -320, "v_Юпитера", fontsize=8, color="#1b5e20")
    ax_j.plot(sc.local_flyby[:, 0] / 1e6, sc.local_flyby[:, 1] / 1e6,
              color="#e37400", lw=1.0, alpha=0.30, ls="--", zorder=1)
    zline, = ax_j.plot([], [], color="#e37400", lw=2.0, zorder=4)
    zship, = ax_j.plot([], [], "o", ms=8.5, color="#ea4335", mec="white", mew=1.2, zorder=6)
    burn_flash, = ax_j.plot([], [], "*", ms=15, color="#fbbc04", mec="#e37400", zorder=7)

    base_e = _alpha_base(ax_e)
    base_j = _alpha_base(ax_j)

    txt = fig.text(0.70, 0.50, "", va="top", fontsize=9.8, family="monospace")
    phase_txt = fig.text(0.70, 0.045, "", fontsize=9.8)
    bar = fig.add_axes([0.055, 0.055, 0.60, 0.015])
    bar.set_xlim(0, 1)
    bar.set_ylim(0, 1)
    bar.axis("off")
    bar.add_patch(plt.Rectangle((0, 0), 1, 1, color="#e8eaed"))
    prog = bar.add_patch(plt.Rectangle((0, 0), 0, 1, color="#1a73e8"))

    # Длительности фаз и замедление у перицентра берутся из расписания миссии
    durations = screen_durations(mission)
    frame_times = dict(T0=durations["ascent"], T1=durations["transfer"],
                       T2=durations["flyby"], T3=durations["escape"])
    slowdown = durations["slowdown"]
    jupiter_history: list[np.ndarray] = []
    n_frames = fps * seconds
    n_asc = len(sc.ascent.points)
    n_coast = len(sc.ascent.coast)
    full_trail = np.vstack([sc.ascent.path, sc.ascent.coast])

    def frame(i: int):
        """Один кадр: состояние по фазе, врезки, панели, прогресс."""
        t_scr = TOTAL * i / max(1, n_frames - 1)
        x0, x1, y0, y1, cam_p = sc.camera(t_scr, frame_times)
        ax.set_xlim(x0, x1)
        ax.set_ylim(y0, y1)

        if t_scr < T0:
            # Фаза 0: вывод на орбиту 100 км (врезка «Система Земли»)
            u = t_scr / T0
            if u <= 0.8:
                k = min(int(round((u / 0.8) * (n_asc - 1))), n_asc - 1)
                cur = sc.ascent.points[k]
            else:
                kc = min(int(round(((u - 0.8) / 0.2) * (n_coast - 1))), n_coast - 1)
                k = n_asc - 1 + kc
                p_c = sc.ascent.coast[kc]
                cur = dict(x=p_c[0], y=p_c[1], t=asc.t_final, h=asc.h_final,
                           v=asc.v_final, m=asc.m_final, gamma_deg=asc.gamma_final_deg)
            e_path.set_data(full_trail[:k + 1, 0], full_trail[:k + 1, 1])
            e_ship.set_data([cur["x"]], [cur["y"]])
            if k >= sc.ascent.sep_index:
                sp = sc.ascent.points[sc.ascent.sep_index]
                e_sep.set_data([sp["x"]], [sp["y"]])
            else:
                e_sep.set_data([], [])
            t_now = cur["t"]
            caption = _ascent_caption(mission, t_now)
            if u > 0.8:
                caption = "выведено: орбита 100 км"
            info = (f"время старта   : {t_now:6.1f} с\n"
                    f"высота         : {cur['h']/1e3:6.1f} км\n"
                    f"скорость       : {cur['v']:6.0f} м/с\n"
                    f"масса          : {cur['m']:8.0f} кг\n"
                    f"программа γ    : {cur['gamma_deg']:5.1f}°\n"
                    f"событие        : {caption}")
            phase = ("Фаза 0: старт с Земли → орбита 100 км\n"
                     "(выведение и отбрасывание ступеней)")
            t_mis0 = -(asc.t_final + mission.controller.hold_s) + u * asc.t_final
            pos_e, pos_j, _ = sc.planet_positions(t_mis0)
            pos = pos_e.copy()
            line_t.set_data([], [])
            line_p.set_data([], [])
            burn_flash.set_data([], [])
            zline.set_data([], [])
            zship.set_data([], [])
            a_e, a_j = 1.0, 0.0
            if t_scr > T0 - 0.4:
                a_e = 1.0 - sstep((t_scr - (T0 - 0.4)) / 0.5)
        elif t_scr < T0 + T1:
            # Фаза 1: межпланетный перелёт
            u = (t_scr - T0) / T1
            k = int(u * (len(sc.t_transfer) - 1))
            t_mis = float(sc.t_transfer[k])
            pos = sc.path_transfer[k]
            line_t.set_data(sc.path_transfer[:k + 1, 0] / 1e9, sc.path_transfer[:k + 1, 1] / 1e9)
            line_p.set_data([], [])
            pos_e, pos_j, ang_j = sc.planet_positions(t_mis)
            burn_flash.set_data([], [])
            d_meet = float(np.linalg.norm(pos - np.array([-A_JUPITER, 0.0]))) / 1e9
            phase = ("Фаза 1: перелёт Земля → Юпитер\n"
                     "(аппарат летит к точке встречи)")
            info = (f"время миссии  : {t_mis/DAY:7.1f} сут\n"
                    f"долгота Юпитера : {math.degrees(ang_j)%360:7.1f}°\n"
                    f"до точки встречи: {d_meet:7.2f} млн км\n"
                    f"Δv старта     : {tr.dv_tmi:7.0f} м/с\n"
                    f"v прилёта     : {tr.v_arr:7.0f} м/с")
            a_j = sstep((t_scr - T0) / 0.6)
            a_e = max(0.0, 1.0 - sstep((t_scr - (T0 - 0.4)) / 0.5))
        elif t_scr < T0 + T1 + T2:
            # Фаза 2: пролёт, замедление у перицентра, наезд камеры
            u = (t_scr - T0 - T1) / T2
            w = 2.0 * u - 1.0
            t_off = sc.flyby_half_window * math.copysign(abs(w) ** slowdown, w)
            k = int(np.searchsorted(sc.t_flyby - tr.tof, t_off))
            k = min(max(k, 0), len(sc.t_flyby) - 1)
            t_mis = float(sc.t_flyby[k])
            pos = sc.path_flyby[k]
            loc = sc.local_flyby[k] / 1e6
            zline.set_data(sc.local_flyby[:k + 1, 0] / 1e6, sc.local_flyby[:k + 1, 1] / 1e6)
            zship.set_data([loc[0]], [loc[1]])
            if abs(t_off) < 0.14 * DAY:
                burn_flash.set_data([loc[0]], [loc[1]])
            else:
                burn_flash.set_data([], [])
            pos_e, pos_j, ang_j = sc.planet_positions(t_mis)
            h_now = (np.linalg.norm(sc.local_flyby[k]) - R_JUPITER) / 1e3
            phase = ("Фаза 2: пролёт Юпитера — крупный план\n"
                     f"(замедление, Оберт {mission.dv_oberth:.1f} м/с)")
            info = (f"время миссии  : {t_mis/DAY:7.1f} сут\n"
                    f"высота над Юпит.: {h_now:7.0f} км\n"
                    f"перицентр h_p : {mission.flyby.h_p_low_km:7.0f} км\n"
                    f"поворот δ     : {mission.flyby.delta_low_deg:7.2f}°\n"
                    f"импульс Оберта: {mission.dv_oberth:7.1f} м/с")
            a_e, a_j = 0.0, 1.0
            r_now_loc = float(np.linalg.norm(sc.local_flyby[k])) / 1e6
            hw = float(np.clip(1.45 * r_now_loc, 280.0, 700.0))
            ax_j.set_xlim(-hw, hw)
            ax_j.set_ylim(-hw, hw)
            v_arrow.xy = (0.0, -0.47 * hw)
            v_text.set_position((0.04 * hw, -0.44 * hw))
        else:
            # Фаза 3: уход из Солнечной системы
            u = (t_scr - T0 - T1 - T2) / T3
            k = int(u * (len(sc.t_post) - 1))
            t_mis = float(sc.t_post[k])
            pos = sc.path_post[k]
            line_p.set_data(sc.path_post[:k + 1, 0] / 1e9, sc.path_post[:k + 1, 1] / 1e9)
            burn_flash.set_data([], [])
            pos_e, pos_j, ang_j = sc.planet_positions(t_mis)
            r_now = float(np.linalg.norm(pos))
            v_loc_esc = math.sqrt(2.0 * MU_SUN / r_now)
            v_now = math.sqrt(2.0 * (sc.eps_sun + MU_SUN / r_now))
            phase = "Фаза 3: уход из Солнечной системы\n(v > v_esc)"
            info = (f"время миссии  : {t_mis/DAY:7.1f} сут\n"
                    f"расст. от зв. : {r_now/1e9:7.1f} млн км\n"
                    f"скорость КА   : {v_now:7.0f} м/с\n"
                    f"2-я косм. зв. : {v_loc_esc:7.0f} м/с\n"
                    f"статус: уход из системы (v > v_esc)")
            a_e, a_j = 0.0, 1.0

        set_ax_alpha(ax_e, base_e, a_e)
        set_ax_alpha(ax_j, base_j, a_j)

        jupiter_history.append(pos_j / 1e9)
        jh = np.array(jupiter_history)
        jupiter_trail.set_data(jh[:, 0], jh[:, 1])

        earth_dot.set_data([pos_e[0] / 1e9], [pos_e[1] / 1e9])
        jupiter_dot.set_data([pos_j[0] / 1e9], [pos_j[1] / 1e9])
        if cam_p < 0.3:
            ship.set_data([pos[0] / 1e9], [pos[1] / 1e9])
        else:
            ship.set_data([], [])
        prog.set_width(i / max(1, n_frames - 1))
        phase_txt.set_text(phase)
        txt.set_text(info)
        return []

    anim = FuncAnimation(fig, frame, frames=n_frames, interval=1000 / fps, blit=False)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    writer = FFMpegWriter(fps=fps, bitrate=2600,
                          metadata={"title": "Earth Launch to Jupiter Flyby & System Escape"})
    anim.save(out_path, writer=writer, dpi=100)
    plt.close(fig)
    print(f"Видео сохранено: {out_path}")
    return out_path
