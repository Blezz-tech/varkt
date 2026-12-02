"""Межпланетный перелёт Земля → Юпитер по полуэллипсу (гомановская схема)."""

from __future__ import annotations

import math
from dataclasses import dataclass

from mission.config import (
    A_EARTH, A_JUPITER, MU_EARTH, MU_SUN, R_EARTH,
)
from mission.physics.orbital import period, v_circ


@dataclass
class Transfer:
    """Параметры переходной орбиты и условия входа в сферу действия Юпитера."""

    r1: float
    a_t: float
    tof: float
    dv_tmi: float
    v_inf_k: float
    v_arr: float
    v_jup: float
    v_inf_j: float
    phase_deg: float
    e: float = 0.0              # эксцентриситет переходной орбиты (если рассчитан)


def launch_window(r1: float = R_EARTH + 100_000.0) -> Transfer:
    """Расчёт трансферной орбиты (полуэллипса от орбиты Земли до орбиты Юпитера)."""
    a_t = 0.5 * (A_EARTH + A_JUPITER)
    tof = math.pi * math.sqrt(a_t ** 3 / MU_SUN)
    v_c1 = v_circ(A_EARTH, MU_SUN)
    v_inf_k = math.sqrt(MU_SUN * (2.0 / A_EARTH - 1.0 / a_t)) - v_c1
    v_arr = math.sqrt(MU_SUN * (2.0 / A_JUPITER - 1.0 / a_t))
    v_j = v_circ(A_JUPITER, MU_SUN)
    v_inf_j = abs(v_j - v_arr)
    v_per = math.sqrt(v_inf_k ** 2 + 2.0 * MU_EARTH / r1)
    dv = v_per - v_circ(r1, MU_EARTH)
    n_j = 2.0 * math.pi / period(A_JUPITER, MU_SUN)
    phase = (math.pi - n_j * tof + math.pi) % (2.0 * math.pi) - math.pi
    e_arc = (A_JUPITER - A_EARTH) / (A_JUPITER + A_EARTH)
    return Transfer(r1, a_t, tof, dv, v_inf_k, v_arr, v_j, v_inf_j, math.degrees(phase), e_arc)


def transfer_state(tr: Transfer, t: float):
    """Начальное состояние на орбите Земли и положение КА в момент t перелёта."""
    import numpy as np

    from mission.config import A_EARTH as _A
    from mission.physics.orbital import kepler_ellipse_pos

    r0 = np.array([_A, 0.0])
    v0 = np.array([0.0, math.sqrt(MU_SUN * (2.0 / _A - 1.0 / tr.a_t))])
    return r0, v0, kepler_ellipse_pos(r0, v0, t)


def transfer_with_arrival(r1: float | None, v_arr: float) -> Transfer:
    """Перелёт, приходящий к орбите Юпитера с заданной гелиоцентрической скоростью.

    Обратная задача к :func:`launch_window`: отлёт с орбиты Земли по касательной
    (перигелий на радиусе Земли), а приход к орбите Юпитера — с полной скоростью
    ``v_arr``; из-за большей энергии приход уже не в афелий, поэтому скорость
    раскладывается на трансверсальную и радиальную части. Так восстанавливаются
    большая полуось, эксцентриситет, время полёта и импульс отлёта для дуги
    той же энергии, что у реального пуска.
    """
    r1 = float(R_EARTH + 100_000.0 if r1 is None else r1)   # радиус отлёта у Земли
    inv_a = 2.0 / A_JUPITER - v_arr ** 2 / MU_SUN
    a_t = 1.0 / inv_a
    v_dep = math.sqrt(MU_SUN * (2.0 / A_EARTH - inv_a))     # скорость в перигелии
    h = A_EARTH * v_dep
    p = h * h / MU_SUN
    e = p / A_EARTH - 1.0
    nu_arr = math.acos(max(-1.0, min(1.0, (p / A_JUPITER - 1.0) / max(e, 1e-12))))
    E_arr = 2.0 * math.atan2(math.sqrt(1.0 - e) * math.sin(nu_arr / 2.0),
                             math.sqrt(1.0 + e) * math.cos(nu_arr / 2.0))
    M_arr = E_arr - e * math.sin(E_arr)
    tof = M_arr / math.sqrt(MU_SUN / a_t ** 3)
    v_inf_k = v_dep - v_circ(A_EARTH, MU_SUN)
    dv = math.sqrt(v_inf_k ** 2 + 2.0 * MU_EARTH / r1) - v_circ(r1, MU_EARTH)
    v_j = v_circ(A_JUPITER, MU_SUN)
    # Скорость входа раскладывается на трансверсальную (вдоль движения Юпитера)
    # и радиальную части, поэтому избыточная скорость — не разность |v_Ю − v_вх|.
    v_t = h / A_JUPITER
    v_r = math.sqrt(max(v_arr ** 2 - v_t ** 2, 0.0))
    v_inf_j = math.hypot(v_t - v_j, v_r)
    n_j = 2.0 * math.pi / period(A_JUPITER, MU_SUN)
    phase = (math.pi - n_j * tof + math.pi) % (2.0 * math.pi) - math.pi
    return Transfer(r1, a_t, tof, dv, v_inf_k, v_arr, v_j, v_inf_j,
                    math.degrees(phase), e)


def tof_for_arrival_speed(v_arr: float) -> float:
    """Время полёта (с) по касательной дуге, приходящей на орбиту Юпитера со скоростью v_arr."""
    return transfer_with_arrival(None, v_arr).tof


def dv_for_arrival_speed(v_arr: float, r1: float | None = None) -> float:
    """Импульс отлёта с низкой орбиты Земли для дуги с заданной скоростью входа."""
    return transfer_with_arrival(r1, v_arr).dv_tmi
