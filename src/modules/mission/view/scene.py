"""Сцена полёта: геометрия кадра во времени, без рисования.

Сцена переводит модельное время в положение аппарата и планет. Все движения
(восхождение, перелёт, пролёт, уход) берутся из расчётов миссии: сцена ничего
не достраивает от себя, а только раскладывает результаты физики по кадрам.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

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
#: Камера основного плана: общий вид и наезд на Юпитер
FULL_CX, FULL_CY, FULL_HW = 0.0, -280.0, 2350.0
ZOOM_HW = 220.0


def lerp(a: float, b: float, p: float) -> float:
    """Линейная интерполяция между a и b."""
    return a + (b - a) * p


def sstep(x: float) -> float:
    """Гладкий шаг 0..1 (3x² − 2x³)."""
    x = min(1.0, max(0.0, x))
    return x * x * (3.0 - 2.0 * x)


def planet_positions(t_mission: float, tr_tof: float):
    """Положения Земли и Юпитера и долгота Юпитера в момент t миссии."""
    ang_e = OMEGA_EARTH * t_mission
    ang_j = math.pi + OMEGA_JUPITER * (t_mission - tr_tof)
    pos_e = np.array([A_EARTH * math.cos(ang_e), A_EARTH * math.sin(ang_e)])
    pos_j = np.array([A_JUPITER * math.cos(ang_j), A_JUPITER * math.sin(ang_j)])
    return pos_e, pos_j, ang_j


@dataclass
class AscentTrack:
    """Путь ракеты в кадре врезки «Система Земли» (из трека выведения)."""

    points: list[dict]
    path: np.ndarray
    coast: np.ndarray
    sep_index: int

    @property
    def full_path(self) -> np.ndarray:
        """Трек выведения вместе с дугой после отделения ступени."""
        return np.vstack([self.path, self.coast])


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
    eps_sun: float

    def planets(self, t_mission: float):
        """Положения Земли и Юпитера в момент t миссии."""
        return planet_positions(t_mission, self.mission.transfer.tof)

    def camera(self, t_screen: float, frame_times: dict) -> tuple[float, float, float, float, float]:
        """Окно основного плана: общий вид и наезд на Юпитер во время пролёта.

        Возвращает x0, x1, y0, y1 и коэффициент наезда 0..1.
        """
        cam_on0 = frame_times["T0"] + 0.75 * frame_times["T1"]
        cam_on1 = frame_times["T0"] + frame_times["T1"] + 0.15 * frame_times["T2"]
        cam_off0 = frame_times["T0"] + frame_times["T1"] + 0.85 * frame_times["T2"]
        cam_off1 = (frame_times["T0"] + frame_times["T1"] + frame_times["T2"]
                    + 0.25 * frame_times["T3"])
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


def _ascent_track(mission) -> AscentTrack:
    """Перевести трек выведения в координаты врезки «Система Земли».

    Угол поворота вокруг Земли набирается как интеграл v·cos γ / r по треку,
    высота рисуется с преувеличением EXAG, чтобы орбита 100 км была видна.
    """
    asc = mission.ascent
    phi = math.pi / 2.0
    points: list[dict] = []
    first = asc.track[0]

    def point(row: dict) -> dict:
        r_draw = (R_EARTH + EXAG * row["h"]) / 1e6
        return dict(x=r_draw * math.cos(phi), y=r_draw * math.sin(phi), **row)

    points.append(point(first))
    prev = first
    for row in asc.track[1:]:
        ddt = row["t"] - prev["t"]
        v_bar = 0.5 * (row["v"] + prev["v"])
        g_bar = math.radians(0.5 * (row["gamma_deg"] + prev["gamma_deg"]))
        r_bar = 0.5 * (2.0 * R_EARTH + row["h"] + prev["h"])
        if r_bar > 0.0 and ddt > 0.0:
            phi += v_bar * math.cos(g_bar) * ddt / r_bar
        points.append(point(row))
        prev = row

    path = np.array([[p["x"], p["y"]] for p in points])
    sep_index = 0
    for i in range(1, len(points)):
        if points[i - 1]["m"] - points[i]["m"] > 1_000.0:   # сброс сухой массы ступени
            sep_index = i
            break

    # Дуга после выведения: движение по круговой орбите с той же скоростью отсчёта
    ascent_phase = mission.timeline.phases[0]
    screen_ascent = ascent_phase.t_end - ascent_phase.t_start
    r_c = (R_EARTH + EXAG * asc.h_final) / 1e6
    rate = asc.t_final / (0.8 * max(screen_ascent, 1.0))
    coast_dphi = (asc.v_final / (R_EARTH + asc.h_final)) * (0.2 * screen_ascent) * rate
    n_coast = 40
    coast = np.array([[r_c * math.cos(phi + coast_dphi * i / (n_coast - 1)),
                       r_c * math.sin(phi + coast_dphi * i / (n_coast - 1))]
                      for i in range(n_coast)])
    return AscentTrack(points=points, path=path, coast=coast, sep_index=sep_index)


def _transfer_track(mission, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Полуэллипс перелёта Земля → Юпитер по времени от старта с орбиты."""
    tr = mission.transfer
    t = np.linspace(0.0, tr.tof, n)
    r0, v0, _ = transfer_state(tr, 0.0)
    return t, np.array([kepler_ellipse_pos(r0, v0, dt) for dt in t])


def _flyby_track(mission, n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Пролёт в системе Юпитера: пассивная ветвь, затем ветвь с импульсом Оберта.

    Перицентр общий для обеих ветвей: после импульса входящая и исходящая
    ветви стыкуются в одной точке, направление импульса — вдоль скорости.
    """
    tr = mission.transfer
    rp = R_JUPITER + ATM_JUPITER
    e_in = 1.0 + rp * tr.v_inf_j ** 2 / MU_JUPITER
    e_out = 1.0 + rp * mission.flyby.vinf_after_oberth ** 2 / MU_JUPITER
    d_rot = (math.acos(-1.0 / e_in) - 0.5 * math.pi) - (math.acos(-1.0 / e_out) - 0.5 * math.pi)
    c_rot, s_rot = math.cos(d_rot), math.sin(d_rot)

    half = mission.timeline.flyby_window_s
    dt = np.linspace(-half, half, n)
    local = []
    for offset in dt:
        if offset < 0.0:
            local.append(hyperbola_local(rp, e_in, offset))
        else:
            loc = hyperbola_local(rp, e_out, offset)
            local.append(np.array([c_rot * loc[0] - s_rot * loc[1],
                                   s_rot * loc[0] + c_rot * loc[1]]))
    local = np.array(local)

    # Перенос локальной ветви в гелиоцентрическую систему: Юпитер движется по орбите
    world = []
    for offset, loc in zip(dt, local):
        _, jpos, ang_j = planet_positions(tr.tof + offset, tr.tof)
        d_ang = ang_j - math.pi
        c, s = math.cos(d_ang), math.sin(d_ang)
        world.append(jpos + np.array([c * loc[0] - s * loc[1], s * loc[0] + c * loc[1]]))
    return tr.tof + dt, local, np.array(world)


def _escape_track(mission, path_flyby: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray, float]:
    """Уход из системы, непрерывно от конца пролёта: гипербола в поле Солнца.

    Начальное состояние — фактическое положение КА в конце пролёта и скорость
    Юпитера с повёрнутой на δ' избыточной скоростью после импульса Оберта.
    """
    tr = mission.transfer
    v_inf = mission.flyby.vinf_after_oberth
    vinf_out = turn_vinf(np.array([0.0, -v_inf]), delta_hyp(R_JUPITER + ATM_JUPITER, v_inf), +1)
    v_out_meet = -(np.array([0.0, tr.v_jup]) + vinf_out)
    r_start = path_flyby[-1].copy()
    _, _, ang_end = planet_positions(tr.tof + mission.timeline.flyby_window_s, tr.tof)
    d_ang = ang_end - math.pi
    c, s = math.cos(d_ang), math.sin(d_ang)
    v_start = np.array([c * v_out_meet[0] - s * v_out_meet[1],
                        s * v_out_meet[0] + c * v_out_meet[1]])
    eps_sun = 0.5 * float(v_start @ v_start) - MU_SUN / float(np.linalg.norm(r_start))

    dt = np.linspace(0.0, 1_500.0 * DAY, n)
    path = np.array([kepler_hyperbola_pos(r_start, v_start, d) for d in dt])
    return tr.tof + mission.timeline.flyby_window_s + dt, path, eps_sun


def build_scene(mission, n_transfer: int = 900, n_flyby: int = 1200,
                n_post: int = 1200) -> Scene:
    """Рассчитать геометрию всех участков: восхождение, перелёт, пролёт, уход."""
    t_transfer, path_transfer = _transfer_track(mission, n_transfer)
    t_flyby, local_flyby, path_flyby = _flyby_track(mission, n_flyby)
    t_post, path_post, eps_sun = _escape_track(mission, path_flyby, n_post)
    return Scene(
        mission=mission, timeline=mission.timeline, ascent=_ascent_track(mission),
        t_transfer=t_transfer, path_transfer=path_transfer,
        t_flyby=t_flyby, local_flyby=local_flyby, path_flyby=path_flyby,
        t_post=t_post, path_post=path_post,
        flyby_half_window=mission.timeline.flyby_window_s, eps_sun=eps_sun,
    )


__all__ = ["AscentTrack", "Scene", "build_scene", "lerp", "planet_positions", "sstep"]
