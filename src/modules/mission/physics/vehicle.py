"""Динамика ракеты-носителя и массовый баланс аппарата.

Восхождение моделируется по шагам: тяга ступени, поле тяжести Земли и
сопротивление воздуха. Программа крена задаётся извне (полётный слой), сам
расчёт от неё не зависит.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable

from mission.config import (
    ASC_DT, CDA, DV_RESERVE, G0, ISP_KICK, ISP_MAN, M_DRY, MS_KICK,
    MU_EARTH, R_EARTH, STAGE1, STAGE2, T_KICK, T_PROBE,
)
from mission.physics.atmosphere import grav, rho, v_orbit_circular


@dataclass
class StagePhase:
    """Участок работы одной ступени: от зажигания до полного выгорания топлива."""

    name: str
    t_ign: float
    t_cutoff: float
    m_ign: float
    m_cutoff: float
    h: float
    v: float
    gamma_deg: float
    dv: float


@dataclass
class AscentResult:
    """Результат интегрирования восхождения двухступенчатой ракеты."""

    m0: float
    track: list[dict] = field(default_factory=list)
    stages: list[StagePhase] = field(default_factory=list)
    dv_grav: float = 0.0
    dv_drag: float = 0.0
    t_final: float = 0.0
    h_final: float = 0.0
    v_final: float = 0.0
    gamma_final_deg: float = 0.0
    x_final: float = 0.0
    m_final: float = 0.0
    v_circ_final: float = 0.0

    @property
    def stage_dv(self) -> list[float]:
        return [s.dv for s in self.stages]

    @property
    def dv_sum(self) -> float:
        return sum(s.dv for s in self.stages)


def mass_flow(stage: dict) -> float:
    """Секундный расход топлива ступени, кг/с."""
    return stage["T"] / (stage["isp"] * G0)


def ascend(payload: float, gamma_cmd: Callable[[float], float],
           dt: float = ASC_DT) -> AscentResult:
    """Интегрирование ступенчатого восхождения с отбрасыванием ступеней.

    gamma_cmd(h) — угол тангажа (рад) как функция высоты; его задаёт полётный
    слой. Возвращает трек, параметры участков ступеней и бюджет Delta_v.
    """
    h = v = x = t = 0.0
    dv_grav = dv_drag = 0.0
    m = (STAGE1["m_prop"] + STAGE1["m_struct"] + STAGE2["m_prop"]
         + STAGE2["m_struct"] + payload)
    m0 = m
    track = [dict(t=0.0, h=0.0, v=0.0, gamma_deg=90.0, m=m)]
    stages: list[StagePhase] = []
    for st in (STAGE1, STAGE2):
        mp_left = st["m_prop"]
        mdot = mass_flow(st)
        t_ign, m_ign = t, m
        while mp_left > 1e-6:
            gma = gamma_cmd(h)
            d = 0.5 * rho(h) * CDA * v * v
            v += (st["T"] / m - d / m - grav(h) * math.sin(gma)) * dt
            h += v * math.sin(gma) * dt
            x += v * math.cos(gma) * dt
            dv_grav += grav(h) * math.sin(gma) * dt
            dv_drag += (d / m) * dt
            dm = min(mdot * dt, mp_left)
            mp_left -= dm
            m -= dm
            t += dt
            if int(t / dt) % 25 == 0:
                track.append(dict(t=t, h=h, v=v, gamma_deg=math.degrees(gamma_cmd(h)), m=m))
        dv_stage = st["isp"] * G0 * math.log(m_ign / m)
        stages.append(StagePhase(st["name"], t_ign, t, m_ign, m, h, v,
                                 math.degrees(gamma_cmd(h)), dv_stage))
        track.append(dict(t=t, h=h, v=v, gamma_deg=math.degrees(gamma_cmd(h)), m=m))
        if st is STAGE1:
            m -= STAGE1["m_struct"]
            track.append(dict(t=t, h=h, v=v, gamma_deg=math.degrees(gamma_cmd(h)), m=m))
    return AscentResult(
        m0=m0, track=track, stages=stages, dv_grav=dv_grav, dv_drag=dv_drag,
        t_final=t, h_final=h, v_final=v,
        gamma_final_deg=math.degrees(gamma_cmd(h)), x_final=x, m_final=m,
        v_circ_final=v_orbit_circular(h),
    )


def spacecraft_stack(dv_tmi: float, dv_oberth: float) -> dict:
    """Топливный баланс аппарата: манёвровое топливо + блок выведения (БУП)."""
    ve_man = ISP_MAN * G0
    ve_kick = ISP_KICK * G0
    dv_man_total = dv_oberth + DV_RESERVE
    m_fuel_man = M_DRY * (math.exp(dv_man_total / ve_man) - 1.0)   # бак: сухой + манёвр
    m_probe_wet = M_DRY + m_fuel_man
    m_fuel_kick = (m_probe_wet + MS_KICK) * (math.exp(dv_tmi / ve_kick) - 1.0)
    m_stack = m_probe_wet + MS_KICK + m_fuel_kick
    burn_obert = m_probe_wet * (1.0 - math.exp(-dv_oberth / ve_man))
    return dict(
        m_dry=M_DRY, dv_man_total=dv_man_total, m_fuel_man=m_fuel_man,
        m_probe_wet=m_probe_wet, m_fuel_kick=m_fuel_kick, m_stack=m_stack,
        m_after_tmi=m_probe_wet + MS_KICK, m_after_sep=m_probe_wet,
        m_burn_obert=burn_obert, m_after_obert=m_probe_wet - burn_obert,
        t_tmi=m_fuel_kick * ve_kick / T_KICK,     # длительность импульса ТМI, с
        t_obert=m_probe_wet * dv_oberth / T_PROBE,  # длительность импульса Оберта, с
    )


__all__ = ["AscentResult", "StagePhase", "ascend", "mass_flow", "spacecraft_stack",
           "MU_EARTH", "R_EARTH"]
