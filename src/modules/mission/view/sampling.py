"""Состояние кадра: что происходит в каждый момент показа.

Перевод «секунда на экране → состояние полёта» собран в одном месте. Кадр
видео целиком определяется этим состоянием, поэтому рисование не считает
длительности фаз и не дублирует физику.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from mission.config import A_JUPITER, DAY, MU_SUN, R_JUPITER
from mission.flight.events import EventKind
from mission.flight.timeline import Phase
from mission.view.scene import Scene, sstep


@dataclass(frozen=True)
class Layout:
    """Разбиение экранного времени по фазам (с)."""

    ascent: float
    transfer: float
    flyby: float
    escape: float
    slowdown: float

    @property
    def total(self) -> float:
        return self.ascent + self.transfer + self.flyby + self.escape

    def frame_times(self) -> dict:
        return dict(T0=self.ascent, T1=self.transfer, T2=self.flyby, T3=self.escape)


def layout(mission) -> Layout:
    """Длительности фаз на экране — из расписания миссии."""
    phases = {p.key: p for p in mission.timeline.phases}
    return Layout(ascent=phases["ascent"].duration, transfer=phases["transfer"].duration,
                  flyby=phases["flyby"].duration, escape=phases["escape"].duration,
                  slowdown=phases["flyby"].slowdown)


@dataclass
class FrameState:
    """Что видно в кадре: фаза, координаты, врезки и значения для панели."""

    phase: Phase
    t_mission: float
    ship: np.ndarray
    earth: np.ndarray
    jupiter: np.ndarray
    camera: tuple[float, float, float]
    info: tuple[tuple[str, str], ...]
    alpha_earth: float = 0.0
    alpha_jupiter: float = 0.0
    trail: str = ""                 # какой след рисуется основным планом
    trail_index: int = 0            # докуда дорисован след
    inset: str = ""                 # какая врезка видна: earth | jupiter
    inset_index: int = 0
    inset_ship: tuple[float, float] = (0.0, 0.0)
    inset_hw: float = 700.0
    separation_shown: bool = False
    burn_flash: bool = False
    zoom: float = 0.0               # наезд камеры на Юпитер 0..1
    caption: str = ""               # текущее действие (журнал полёта)
    phase_caption: str = ""         # подпись фазы под кадром


def _phase(mission, key: str) -> Phase:
    return next(p for p in mission.timeline.phases if p.key == key)


def _ascent_caption(mission, t_now: float) -> str:
    """Текущее действие на участке выведения по журналу полёта."""
    caption = "взлёт"
    for ev in mission.log.events:
        if ev.phase != "выведение" or ev.t > t_now + 1e-9:
            continue
        if ev.kind is EventKind.IGNITION:
            caption = ev.code
        elif ev.kind is EventKind.CUTOFF:
            caption = ev.code.replace("cutoff", "сгорание")
        elif ev.kind is EventKind.SEPARATION:
            caption = ev.label
        elif ev.kind is EventKind.LIFTOFF:
            caption = "взлёт"
    return caption


def _ascent_frame(scene: Scene, mission, s: float, lay: Layout, camera,
                  zoom: float) -> FrameState:
    """Выведение: ракета идёт по треку из расчёта, врезка «Система Земли»."""
    u = s / lay.ascent
    track = scene.ascent
    n_asc, n_coast = len(track.points), len(track.coast)
    if u <= 0.8:
        k = min(int(round((u / 0.8) * (n_asc - 1))), n_asc - 1)
        cur = track.points[k]
        coast_index = None
    else:
        k = n_asc - 1
        coast_index = min(int(round(((u - 0.8) / 0.2) * (n_coast - 1))), n_coast - 1)
        p_c = track.coast[coast_index]
        asc = mission.ascent
        cur = dict(x=p_c[0], y=p_c[1], t=asc.t_final, h=asc.h_final, v=asc.v_final,
                   m=asc.m_final, gamma_deg=asc.gamma_final_deg)
    index = k if coast_index is None else len(track.path) + coast_index
    t_now = cur["t"]
    caption = (_ascent_caption(mission, t_now) if coast_index is None
               else "выведено: орбита 100 км")
    t_mis = -(mission.ascent.t_final + mission.controller.hold_s) + u * mission.ascent.t_final
    pos_e, pos_j, _ = scene.planets(t_mis)
    alpha_e = 1.0 if s <= lay.ascent - 0.4 else 1.0 - sstep((s - (lay.ascent - 0.4)) / 0.5)
    return FrameState(
        phase=_phase(mission, "ascent"), t_mission=t_mis, ship=pos_e, earth=pos_e,
        jupiter=pos_j, camera=camera, zoom=zoom, alpha_earth=alpha_e,
        trail="ascent", trail_index=index, inset="earth", inset_index=index,
        inset_ship=(cur["x"], cur["y"]),
        separation_shown=k >= track.sep_index, caption=caption,
        phase_caption="Фаза 0: старт с Земли → орбита 100 км\n"
                      "(выведение и отбрасывание ступеней)",
        info=(
            ("время старта", f"{t_now:6.1f} с"),
            ("высота", f"{cur['h'] / 1e3:6.1f} км"),
            ("скорость", f"{cur['v']:6.0f} м/с"),
            ("масса", f"{cur['m']:8.0f} кг"),
            ("программа γ", f"{cur['gamma_deg']:5.1f}°"),
            ("событие", caption),
        ),
    )


def _transfer_frame(scene: Scene, mission, s: float, lay: Layout, camera,
                    zoom: float) -> FrameState:
    """Перелёт: КА на полуэллипсе, Юпитер идёт по орбите к точке встречи."""
    u = (s - lay.ascent) / lay.transfer
    k = int(u * (len(scene.t_transfer) - 1))
    t_mis = float(scene.t_transfer[k])
    pos = scene.path_transfer[k]
    pos_e, pos_j, ang_j = scene.planets(t_mis)
    d_meet = float(np.linalg.norm(pos - np.array([-A_JUPITER, 0.0]))) / 1e9
    return FrameState(
        phase=_phase(mission, "transfer"), t_mission=t_mis, ship=pos, earth=pos_e,
        jupiter=pos_j, camera=camera, zoom=zoom,
        alpha_earth=max(0.0, 1.0 - sstep((s - (lay.ascent - 0.4)) / 0.5)),
        alpha_jupiter=sstep((s - lay.ascent) / 0.6),
        trail="transfer", trail_index=k,
        phase_caption="Фаза 1: перелёт Земля → Юпитер\n(аппарат летит к точке встречи)",
        info=(
            ("время миссии", f"{t_mis / DAY:7.1f} сут"),
            ("долгота Юпитера", f"{math.degrees(ang_j) % 360:7.1f}°"),
            ("до точки встречи", f"{d_meet:7.2f} млн км"),
            ("Δv старта", f"{mission.transfer.dv_tmi:7.0f} м/с"),
            ("v прилёта", f"{mission.transfer.v_arr:7.0f} м/с"),
        ),
    )


def _flyby_frame(scene: Scene, mission, s: float, lay: Layout, camera,
                 zoom: float) -> FrameState:
    """Пролёт: время замедляется у перицентра, врезка «Система Юпитера»."""
    u = (s - lay.ascent - lay.transfer) / lay.flyby
    w = 2.0 * u - 1.0
    t_off = scene.flyby_half_window * math.copysign(abs(w) ** lay.slowdown, w)
    k = int(np.searchsorted(scene.t_flyby - mission.transfer.tof, t_off))
    k = min(max(k, 0), len(scene.t_flyby) - 1)
    t_mis = float(scene.t_flyby[k])
    local = scene.local_flyby[k]
    pos_e, pos_j, _ = scene.planets(t_mis)
    r_local = float(np.linalg.norm(local))
    return FrameState(
        phase=_phase(mission, "flyby"), t_mission=t_mis, ship=scene.path_flyby[k],
        earth=pos_e, jupiter=pos_j, camera=camera, zoom=zoom, alpha_jupiter=1.0,
        trail="flyby", trail_index=k, inset="jupiter", inset_index=k,
        inset_ship=(float(local[0]), float(local[1])),
        inset_hw=float(np.clip(1.45 * r_local / 1e6, 280.0, 700.0)),
        burn_flash=abs(t_off) < 0.14 * DAY,
        phase_caption=("Фаза 2: пролёт Юпитера — крупный план\n"
                       f"(замедление, Оберт {mission.dv_oberth:.1f} м/с)"),
        info=(
            ("время миссии", f"{t_mis / DAY:7.1f} сут"),
            ("высота над Юпитером", f"{(r_local - R_JUPITER) / 1e3:7.0f} км"),
            ("перицентр h_p", f"{mission.flyby.h_p_low_km:7.0f} км"),
            ("поворот δ", f"{mission.flyby.delta_low_deg:7.2f}°"),
            ("импульс Оберта", f"{mission.dv_oberth:7.1f} м/с"),
        ),
    )


def _escape_frame(scene: Scene, mission, s: float, lay: Layout, camera,
                  zoom: float) -> FrameState:
    """Уход: гипербола в поле Солнца, скорость выше второй космической."""
    u = (s - lay.ascent - lay.transfer - lay.flyby) / max(lay.escape, 1e-9)
    k = int(min(max(u, 0.0), 1.0) * (len(scene.t_post) - 1))
    t_mis = float(scene.t_post[k])
    pos = scene.path_post[k]
    pos_e, pos_j, _ = scene.planets(t_mis)
    r_now = float(np.linalg.norm(pos))
    v_esc_loc = math.sqrt(2.0 * MU_SUN / r_now)
    v_now = math.sqrt(2.0 * (scene.eps_sun + MU_SUN / r_now))
    return FrameState(
        phase=_phase(mission, "escape"), t_mission=t_mis, ship=pos, earth=pos_e,
        jupiter=pos_j, camera=camera, zoom=zoom, alpha_jupiter=1.0,
        trail="escape", trail_index=k, inset="jupiter", inset_index=len(scene.local_flyby) - 1,
        phase_caption="Фаза 3: уход из Солнечной системы\n(v > v_esc)",
        inset_ship=(float(scene.local_flyby[-1][0]), float(scene.local_flyby[-1][1])),
        inset_hw=700.0,
        info=(
            ("время миссии", f"{t_mis / DAY:7.1f} сут"),
            ("расстояние от звезды", f"{r_now / 1e9:7.1f} млн км"),
            ("скорость КА", f"{v_now:7.0f} м/с"),
            ("2-я космическая звезды", f"{v_esc_loc:7.0f} м/с"),
            ("статус", "уход из системы (v > v_esc)"),
        ),
    )


def sample_frame(scene: Scene, mission, s: float) -> FrameState:
    """Состояние кадра для момента s на экране (с)."""
    lay = layout(mission)
    x0, x1, y0, y1, zoom = scene.camera(s, lay.frame_times())
    camera = (0.5 * (x0 + x1), 0.5 * (y0 + y1), 0.5 * (x1 - x0))
    makers = (
        (lay.ascent, _ascent_frame),
        (lay.ascent + lay.transfer, _transfer_frame),
        (lay.ascent + lay.transfer + lay.flyby, _flyby_frame),
    )
    for edge, maker in makers:
        if s < edge:
            return maker(scene, mission, s, lay, camera, zoom)
    return _escape_frame(scene, mission, s, lay, camera, zoom)


__all__ = ["FrameState", "Layout", "layout", "sample_frame"]
