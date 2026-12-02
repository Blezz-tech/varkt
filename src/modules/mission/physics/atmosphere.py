"""Атмосфера и поле тяжести Земли для участка выведения."""

from __future__ import annotations

import math

from mission.config import G0, H_SCALE, MU_EARTH, R_EARTH, RHO0


def rho(h: float) -> float:
    """Экспоненциальная модель плотности воздуха."""
    return RHO0 * math.exp(-max(h, 0.0) / H_SCALE)


def grav(h: float) -> float:
    """Ускорение свободного падения на высоте h."""
    return G0 * (R_EARTH / (R_EARTH + max(h, 0.0))) ** 2


def v_orbit_circular(h: float) -> float:
    """Круговая орбитальная скорость на высоте h над Землёй."""
    return math.sqrt(MU_EARTH / (R_EARTH + h))
