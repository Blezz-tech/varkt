"""Расчёт состояния кадра: положение аппарата, планет, врезок и панелей.

Один и тот же расчёт используют и видео, и живое окно в браузере, поэтому
кадр в ролике и в интерактивном плеере совпадают.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from mission.config import A_JUPITER, DAY, MU_SUN, R_JUPITER, SOI_JUPITER
from mission.flight.events import EventKind
from mission.view.scene import EXAG, Scene, sstep


@dataclass
class FrameState:
    """Состояние одного кадра: фаза, координаты и значения для панели."""

    phase: str
    t_mission: float
    ship: tuple[float, float]
    earth: tuple[float, float]
    jupiter: tuple[float, float]
    camera: tuple[float, float, float]
    alpha_earth: float = 0.0
    alpha_jupiter: float = 0.0
    ascent_index: int = 0
    ascent_ship: tuple[float, float] = (0.0, 0.0)
    separation_shown: bool = False
    flyby_index: int = 0
    flyby_local: tuple[float, float] = (0.0, 0.0)
    burn_flash: bool = False
    zoom_hw: float = 700.0
    transfer_index: int = 0
    escape_index: int = 0
    caption: str = ""
    info: tuple[tuple[str, str], ...] = ()
    phase_title: str = ""


def screen_durations(mission) -> dict:
    """Длительности фаз на экране: выведение, перелёт, пролёт, уход."""
    keys = {p.key: p for p in mission.timeline.phases}
    return dict(
        ascent=keys["ascent"].duration,
        transfer=keys["transfer"].duration,
        flyby=keys["flyby"].duration,
        escape=keys["escape"].duration,
        slowdown=keys["flyby"].slowdown,
    )


def total_screen_time(mission) -> float:
    d = screen_durations(mission)
    return d["ascent"] + d["transfer"] + d["flyby"] + d["escape"]


def _planet_positions(scene: Scene, t: float):
    return scene.planet_positions(t)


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


def sample_frame(scene: Scene, mission, s: float) -> FrameState:
    """Состояние кадра для момента s на экране (с)."""
    d = screen_durations(mission)
    T0, T1, T2, T3 = d["ascent"], d["transfer"], d["flyby"], d["escape"]
    frame_times = dict(T0=T0, T1=T1, T2=T2, T3=T3)
    x0, x1, y0, y1, cam_p = scene.camera(s, frame_times)
    hw = 0.5 * (x1 - x0)
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    camera = (cx, cy, hw)

    if s < T0:
        u = s / T0
        n_asc = len(scene.ascent.points)
        n_coast = len(scene.ascent.coast)
        if u <= 0.8:
            k = min(int(round((u / 0.8) * (n_asc - 1))), n_asc - 1)
            cur = scene.ascent.points[k]
            coast_index = None
        else:
            k = n_asc - 1
            coast_index = min(int(round(((u - 0.8) / 0.2) * (n_coast - 1))), n_coast - 1)
            p_c = scene.ascent.coast[coast_index]
            cur = dict(x=p_c[0], y=p_c[1], t=mission.ascent.t_final,
                       h=mission.ascent.h_final, v=mission.ascent.v_final,
                       m=mission.ascent.m_final, gamma_deg=mission.ascent.gamma_final_deg)
        idx = k if coast_index is None else len(scene.ascent.path) + coast_index
        t_now = cur["t"]
        caption = _ascent_caption(mission, t_now) if u <= 0.8 else "выведено: орбита 100 км"
        t_mis = -(mission.ascent.t_final + mission.controller.hold_s) + u * mission.ascent.t_final
        pos_e, pos_j, _ = _planet_positions(scene, t_mis)
        alpha_e = 1.0 if s <= T0 - 0.4 else 1.0 - sstep((s - (T0 - 0.4)) / 0.5)
        return FrameState(
            phase="ascent", t_mission=t_mis, ship=tuple(pos_e), earth=tuple(pos_e),
            jupiter=tuple(pos_j), camera=camera, alpha_earth=alpha_e, alpha_jupiter=0.0,
            ascent_index=idx, ascent_ship=(cur["x"], cur["y"]),
            separation_shown=k >= scene.ascent.sep_index,
            caption=caption, phase_title="Фаза 0: старт с Земли → орбита 100 км",
            info=(
                ("время старта", f"{t_now:6.1f} с"),
                ("высота", f"{cur['h']/1e3:6.1f} км"),
                ("скорость", f"{cur['v']:6.0f} м/с"),
                ("масса", f"{cur['m']:8.0f} кг"),
                ("программа γ", f"{cur['gamma_deg']:5.1f}°"),
                ("событие", caption),
            ),
        )

    if s < T0 + T1:
        u = (s - T0) / T1
        k = int(u * (len(scene.t_transfer) - 1))
        t_mis = float(scene.t_transfer[k])
        pos = scene.path_transfer[k]
        pos_e, pos_j, ang_j = _planet_positions(scene, t_mis)
        d_meet = float(np.linalg.norm(pos - np.array([-A_JUPITER, 0.0]))) / 1e9
        return FrameState(
            phase="transfer", t_mission=t_mis, ship=tuple(pos), earth=tuple(pos_e),
            jupiter=tuple(pos_j), camera=camera,
            alpha_earth=max(0.0, 1.0 - sstep((s - (T0 - 0.4)) / 0.5)),
            alpha_jupiter=sstep((s - T0) / 0.6), transfer_index=k,
            phase_title="Фаза 1: перелёт Земля → Юпитер",
            info=(
                ("время миссии", f"{t_mis/DAY:7.1f} сут"),
                ("долгота Юпитера", f"{math.degrees(ang_j) % 360:7.1f}°"),
                ("до точки встречи", f"{d_meet:7.2f} млн км"),
                ("Δv старта", f"{mission.transfer.dv_tmi:7.0f} м/с"),
                ("v прилёта", f"{mission.transfer.v_arr:7.0f} м/с"),
            ),
        )

    if s < T0 + T1 + T2:
        u = (s - T0 - T1) / T2
        w = 2.0 * u - 1.0
        t_off = scene.flyby_half_window * math.copysign(abs(w) ** d["slowdown"], w)
        k = int(np.searchsorted(scene.t_flyby - mission.transfer.tof, t_off))
        k = min(max(k, 0), len(scene.t_flyby) - 1)
        t_mis = float(scene.t_flyby[k])
        pos = scene.path_flyby[k]
        loc = scene.local_flyby[k]
        pos_e, pos_j, _ = _planet_positions(scene, t_mis)
        h_now = (float(np.linalg.norm(loc)) - R_JUPITER) / 1e3
        zoom_hw = float(np.clip(1.45 * float(np.linalg.norm(loc)) / 1e6, 280.0, 700.0))
        return FrameState(
            phase="flyby", t_mission=t_mis, ship=tuple(pos), earth=tuple(pos_e),
            jupiter=tuple(pos_j), camera=camera, alpha_earth=0.0, alpha_jupiter=1.0,
            flyby_index=k, flyby_local=(float(loc[0]), float(loc[1])),
            burn_flash=abs(t_off) < 0.14 * DAY, zoom_hw=zoom_hw,
            phase_title="Фаза 2: пролёт Юпитера — крупный план",
            info=(
                ("время миссии", f"{t_mis/DAY:7.1f} сут"),
                ("высота над Юпитером", f"{h_now:7.0f} км"),
                ("перицентр h_p", f"{mission.flyby.h_p_low_km:7.0f} км"),
                ("поворот δ", f"{mission.flyby.delta_low_deg:7.2f}°"),
                ("импульс Оберта", f"{mission.dv_oberth:7.1f} м/с"),
            ),
        )

    u = (s - T0 - T1 - T2) / max(T3, 1e-9)
    k = int(min(max(u, 0.0), 1.0) * (len(scene.t_post) - 1))
    t_mis = float(scene.t_post[k])
    pos = scene.path_post[k]
    pos_e, pos_j, _ = _planet_positions(scene, t_mis)
    r_now = float(np.linalg.norm(pos))
    v_loc_esc = math.sqrt(2.0 * MU_SUN / r_now)
    v_now = math.sqrt(2.0 * (scene.eps_sun + MU_SUN / r_now))
    return FrameState(
        phase="escape", t_mission=t_mis, ship=tuple(pos), earth=tuple(pos_e),
        jupiter=tuple(pos_j), camera=camera, alpha_jupiter=1.0, escape_index=k,
        phase_title="Фаза 3: уход из Солнечной системы",
        info=(
            ("время миссии", f"{t_mis/DAY:7.1f} сут"),
            ("расстояние от звезды", f"{r_now/1e9:7.1f} млн км"),
            ("скорость КА", f"{v_now:7.0f} м/с"),
            ("2-я космическая звезды", f"{v_loc_esc:7.0f} м/с"),
            ("статус", "уход из системы (v > v_esc)"),
        ),
    )


__all__ = ["FrameState", "SOI_JUPITER", "EXAG", "sample_frame", "screen_durations",
           "total_screen_time"]
