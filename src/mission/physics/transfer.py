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
    return Transfer(r1, a_t, tof, dv, v_inf_k, v_arr, v_j, v_inf_j, math.degrees(phase))


def transfer_state(tr: Transfer, t: float):
    """Начальное состояние на орбите Земли и положение КА в момент t перелёта."""
    import numpy as np

    from mission.config import A_EARTH as _A
    from mission.physics.orbital import kepler_ellipse_pos

    r0 = np.array([_A, 0.0])
    v0 = np.array([0.0, math.sqrt(MU_SUN * (2.0 / _A - 1.0 / tr.a_t))])
    return r0, v0, kepler_ellipse_pos(r0, v0, t)
