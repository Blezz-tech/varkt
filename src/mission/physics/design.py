"""Данные параметрического исследования пролёта: афелий, поворот, импульс Оберта."""

from __future__ import annotations

import math

import numpy as np

from mission.config import A_JUPITER, MU_SUN, R_JUPITER
from mission.physics.flyby import delta_hyp, oberth_dv, post_flyby
from mission.physics.orbital import conic_branch, helio_elements


def apo_vs_pericenter(tr, heights_km: np.ndarray) -> np.ndarray:
    """Афелий послепролётной орбиты (м) для набора высот перицентра (км)."""
    return np.array([
        helio_elements(np.array([A_JUPITER, 0.0]),
                       post_flyby(R_JUPITER + h * 1000, tr.v_inf_j, +1, tr.v_jup)[1])["r_apo"]
        for h in heights_km
    ])


def oberth_vs_pericenter(tr, heights_km: np.ndarray) -> np.ndarray:
    """Импульс Оберта (м/с) для набора высот перицентра (км)."""
    return np.array([
        oberth_dv(R_JUPITER + h * 1000, tr.v_inf_j, tr.v_jup)[1]
        for h in heights_km
    ])


def post_flyby_branch(tr, rp: float) -> dict:
    """Послепролётная гелиоцентрическая ветвь: скорость и координаты для рисунка."""
    _, v_out = post_flyby(rp, tr.v_inf_j, +1, tr.v_jup)
    el = helio_elements(np.array([A_JUPITER, 0.0]), v_out)
    r_meet = np.array([-A_JUPITER, 0.0])
    x, y = conic_branch(r_meet, -v_out, mu=MU_SUN)
    return dict(v_out=v_out, speed=float(np.linalg.norm(v_out)), r_apo=el["r_apo"],
                x=x, y=y)


def delta_vs_rp(tr, radii_in_jupiter: np.ndarray) -> np.ndarray:
    """Угол поворота δ (град) в зависимости от r_p / R_Юпитера."""
    return np.array([math.degrees(delta_hyp(r * R_JUPITER, tr.v_inf_j))
                     for r in radii_in_jupiter])
