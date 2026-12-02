"""Сцена полёта: геометрия кадра во времени, без рисования.

Сцена переводит модельное время в положение аппарата, планет и камеры.
Ею пользуются и видео (покадровый рендер), и живое окно.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from mission.config import (
    A_EARTH, A_JUPITER, ATM_JUPITER, DAY, MU_JUPITER, MU_SUN, OMEGA_EARTH,
    OMEGA_JUPITER, R_EARTH, R_JUPITER,
)
from mission.flight.timeline import MissionTimeline
from mission.physics.flyby import delta_hyp, hyperbola_local, turn_vinf
from mission.physics.orbital import kepler_ellipse_pos, kepler_hyperbola_pos
from mission.physics.transfer import transfer_state

#: Преувеличение высоты на врезке «Система Земли» (орбита 100 км отделена от диска)
EXAG = 20.0
#: Соотношение сторон основного плана (ширина/высота осей)
MAIN_ASPECT = 4700.0 / 3400.0
#: Камера основного плана
FULL_CX, FULL_CY, FULL_HW = 0.0, -280.0, 2350.0
ZOOM_HW = 220.0


def lerp(a: float, b: float, p: float) -> float:
    return a + (b - a) * p


def sstep(x: float) -> float:
    """Гладкий шаг 0..1 (3x² − 2x³)."""
    x = min(1.0, max(0.0, x))
    return x * x * (3.0 - 2.0 * x)


@dataclass
class AscentTrack:
    """Путь ракеты в кадре врезки «Система Земли»."""

    points: list[dict] = field(default_factory=list)
    path: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))
    coast: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))
    sep_index: int = 0


@dataclass
class Scene:
    """Геометрия миссии: восхождение, перелёт, пролёт и уход из системы."""

    mission: object
    timeline: MissionTimeline
    ascent: AscentTrack
    t_transfer: np.ndarray
    path_transfer: np.ndarray
    t_flyby: np.ndarray
    local_flyby: np.ndarray
    path_flyby: np.ndarray
    t_post: np.ndarray
    path_post: np.ndarray
    flyby_half_window: float
    v_out_norm: float
    eps_sun: float

    # --- Планеты --------------------------------------------------------------------
    def planet_positions(self, t_mission: float):
        """Положения Земли и Юпитера и долгота Юпитера в момент t."""
        tr = self.mission.transfer
        ang_e = OMEGA_EARTH * t_mission
        ang_j = math.pi + OMEGA_JUPITER * (t_mission - tr.tof)
        pos_e = np.array([A_EARTH * math.cos(ang_e), A_EARTH * math.sin(ang_e)])
        pos_j = np.array([A_JUPITER * math.cos(ang_j), A_JUPITER * math.sin(ang_j)])
        return pos_e, pos_j, ang_j

    # --- Камера ---------------------------------------------------------------------
    def camera(self, t_screen: float, frame_times: dict) -> tuple[float, float, float, float, float]:
        """Окно основного плана: общий вид и наезд на Юпитер во время пролёта."""
        cam_on0 = frame_times["T0"] + 0.75 * frame_times["T1"]
        cam_on1 = frame_times["T0"] + frame_times["T1"] + 0.15 * frame_times["T2"]
        cam_off0 = frame_times["T0"] + frame_times["T1"] + 0.85 * frame_times["T2"]
        cam_off1 = frame_times["T0"] + frame_times["T1"] + frame_times["T2"] + 0.25 * frame_times["T3"]
        if t_screen < cam_on0:
            p = 0.0
        elif t_screen < cam_on1:
            p = sstep((t_screen - cam_on0) / (cam_on1 - cam_on0))
        elif t_screen < cam_off0:
            p = 1.0
        elif t_screen < cam_off1:
            p = 1.0 - sstep((t_screen - cam_off0) / (cam_off1 - cam_off0))
        else:
            p = 0.0
        jx, jy = -A_JUPITER / 1e9, 0.0
        cx = lerp(FULL_CX, jx, p)
        cy = lerp(FULL_CY, jy, p)
        hw = lerp(FULL_HW, ZOOM_HW, p)
        return cx - hw, cx + hw, cy - hw / MAIN_ASPECT, cy + hw / MAIN_ASPECT, p


def build_scene(mission, n_transfer: int = 900, n_flyby: int = 1200,
                n_post: int = 1200) -> Scene:
    """Рассчитать геометрию всех участков: восхождение, перелёт, пролёт, уход."""
    tr = mission.transfer
    asc = mission.ascent
    rp = R_JUPITER + ATM_JUPITER

    # --- Восхождение в кадре врезки --------------------------------------------------
    phi = math.pi / 2.0
    points: list[dict] = []
    track = asc.track
    first = track[0]
    r_draw = (R_EARTH + EXAG * first["h"]) / 1e6
    points.append(dict(x=r_draw * math.cos(phi), y=r_draw * math.sin(phi),
                       t=first["t"], h=first["h"], v=first["v"], m=first["m"],
                       gamma_deg=first["gamma_deg"]))
    prev = first
    for row in track[1:]:
        ddt = row["t"] - prev["t"]
        v_bar = 0.5 * (row["v"] + prev["v"])
        g_bar = math.radians(0.5 * (row["gamma_deg"] + prev["gamma_deg"]))
        r_bar = 0.5 * (2.0 * R_EARTH + row["h"] + prev["h"])
        if r_bar > 0.0 and ddt > 0.0:
            phi += v_bar * math.cos(g_bar) * ddt / r_bar
        r_draw = (R_EARTH + EXAG * row["h"]) / 1e6
        points.append(dict(x=r_draw * math.cos(phi), y=r_draw * math.sin(phi),
                           t=row["t"], h=row["h"], v=row["v"], m=row["m"],
                           gamma_deg=row["gamma_deg"]))
        prev = row
    ascent_path = np.array([[p["x"], p["y"]] for p in points])
    sep_index = 0
    for i in range(1, len(points)):
        if points[i - 1]["m"] - points[i]["m"] > 1_000.0:
            sep_index = i
            break

    # --- Дуга после выведения ---------------------------------------------------------
    t_ascent = mission.timeline.phases[0]
    screen_ascent = t_ascent.t_end - t_ascent.t_start
    r_c = (R_EARTH + EXAG * asc.h_final) / 1e6
    rate = asc.t_final / (0.8 * max(screen_ascent, 1.0))
    coast_dphi = (asc.v_final / (R_EARTH + asc.h_final)) * (0.2 * screen_ascent) * rate
    n_coast = 40
    phi_end = phi
    coast = np.array([[r_c * math.cos(phi_end + coast_dphi * i / (n_coast - 1)),
                       r_c * math.sin(phi_end + coast_dphi * i / (n_coast - 1))]
                      for i in range(n_coast)])
    ascent = AscentTrack(points=points, path=ascent_path, coast=coast, sep_index=sep_index)

    # --- Перелёт ----------------------------------------------------------------------
    t_tr = np.linspace(0.0, tr.tof, n_transfer)
    r0, v0, _ = transfer_state(tr, 0.0)
    path_tr = np.array([kepler_ellipse_pos(r0, v0, t) for t in t_tr])

    # --- Пролёт: пассивная ветвь до перицентра, активная после -------------------------
    e_h = 1.0 + rp * tr.v_inf_j ** 2 / MU_JUPITER
    e_out = 1.0 + rp * mission.flyby.vinf_after_oberth ** 2 / MU_JUPITER
    rot_in = math.acos(-1.0 / e_h) - 0.5 * math.pi
    rot_out = math.acos(-1.0 / e_out) - 0.5 * math.pi
    d_rot = rot_in - rot_out
    c_rot, s_rot = math.cos(d_rot), math.sin(d_rot)
    t_half = mission.timeline.flyby_window_s
    dt_fly = np.linspace(-t_half, t_half, n_flyby)
    loc_list = []
    for dt in dt_fly:
        if dt < 0.0:
            loc_list.append(hyperbola_local(rp, e_h, dt))
        else:
            loc = hyperbola_local(rp, e_out, dt)
            loc_list.append(np.array([c_rot * loc[0] - s_rot * loc[1],
                                      s_rot * loc[0] + c_rot * loc[1]]))
    local_fly = np.array(loc_list)
    path_fly = []
    for dt, loc in zip(dt_fly, local_fly):
        _, jpos, ang_j = _planet_positions_static(tr.tof + dt, tr.tof)
        d_ang = ang_j - math.pi
        c, s = math.cos(d_ang), math.sin(d_ang)
        path_fly.append(jpos + np.array([c * loc[0] - s * loc[1], s * loc[0] + c * loc[1]]))
    path_fly = np.array(path_fly)

    # --- Уход из системы: непрерывно от конца пролёта ---------------------------------
    d_boosted = delta_hyp(rp, mission.flyby.vinf_after_oberth)
    vinf_out_std = turn_vinf(np.array([0.0, -mission.flyby.vinf_after_oberth]), d_boosted, +1)
    v_out_meet = -(np.array([0.0, tr.v_jup]) + vinf_out_std)
    r_start = path_fly[-1].copy()
    _, _, ang_end = _planet_positions_static(tr.tof + t_half, tr.tof)
    d_ang_end = ang_end - math.pi
    c_end, s_end = math.cos(d_ang_end), math.sin(d_ang_end)
    v_start = np.array([c_end * v_out_meet[0] - s_end * v_out_meet[1],
                        s_end * v_out_meet[0] + c_end * v_out_meet[1]])
    eps_sun = 0.5 * float(v_start @ v_start) - MU_SUN / float(np.linalg.norm(r_start))

    dt_post = np.linspace(0.0, 1_500.0 * DAY, n_post)
    t_post = tr.tof + t_half + dt_post
    path_post = np.array([kepler_hyperbola_pos(r_start, v_start, dt) for dt in dt_post])

    return Scene(
        mission=mission, timeline=mission.timeline, ascent=ascent,
        t_transfer=t_tr, path_transfer=path_tr,
        t_flyby=tr.tof + dt_fly, local_flyby=local_fly, path_flyby=path_fly,
        t_post=t_post, path_post=path_post, flyby_half_window=t_half,
        v_out_norm=float(np.linalg.norm(v_start)), eps_sun=eps_sun,
    )


def _planet_positions_static(t_mission: float, tr_tof: float):
    """Положения планет для построения сцены (без обращения к миссии)."""
    ang_e = OMEGA_EARTH * t_mission
    ang_j = math.pi + OMEGA_JUPITER * (t_mission - tr_tof)
    pos_e = np.array([A_EARTH * math.cos(ang_e), A_EARTH * math.sin(ang_e)])
    pos_j = np.array([A_JUPITER * math.cos(ang_j), A_JUPITER * math.sin(ang_j)])
    return pos_e, pos_j, ang_j
