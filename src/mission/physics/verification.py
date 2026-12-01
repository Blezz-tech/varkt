"""Сверка аналитических формул с численным интегрированием (RK4)."""

from __future__ import annotations

import math

import numpy as np

from mission.config import MU_JUPITER
from mission.physics.flyby import delta_hyp, e_hyp, propagate_rk4_from_pericenter


def analytic_hyperbola(rp: float, vinf: float, r_limit: float,
                      mu: float = MU_JUPITER, n: int = 1000):
    """Кривая гиперболы r(ν) = p / (1 + e·cos ν) в пределах радиуса r_limit."""
    e = e_hyp(rp, vinf, mu)
    p = rp * (1.0 + e)
    nu_max = math.acos((p / r_limit - 1.0) / e)
    nu = np.linspace(-nu_max, nu_max, n)
    rr = p / (1.0 + e * np.cos(nu))
    return nu, rr


def rk4_profile(tr, rp: float, dt: float = 20.0, r_limit_factor: float = 0.95) -> dict:
    """Траектория RK4 от перицентра и углы поворота: численный и аналитический."""
    from mission.config import SOI_JUPITER
    r_lim = r_limit_factor * SOI_JUPITER
    traj, d_rk4 = propagate_rk4_from_pericenter(rp, tr.v_inf_j, dt=dt, r_limit=r_lim)
    return dict(traj=traj, delta_rk4_deg=d_rk4,
                delta_formula_deg=math.degrees(delta_hyp(rp, tr.v_inf_j)),
                r_limit=r_lim)


def delta_control_points(tr, heights_m: tuple[float, ...], dt: float = 60.0) -> list[tuple[float, float]]:
    """Контрольные точки δ(h_p) по численному расчёту для набора высот перицентра."""
    from mission.config import R_JUPITER, SOI_JUPITER
    out = []
    for h in heights_m:
        _, d_num = propagate_rk4_from_pericenter(
            R_JUPITER + h, tr.v_inf_j, dt=dt, r_limit=0.95 * SOI_JUPITER)
        out.append((h / 1000.0, d_num))
    return out
