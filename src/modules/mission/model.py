"""Сборка миссии: физика, полётный план и сводки в одном объекте.

`Mission` — точка, из которой берут данные все потребители: отчёты, рисунки,
видео и живое окно. Сценарий полёта задаёт `FlightController`, расчёты
выполняет слой `mission.physics`, отображение о них ничего не знает.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from mission.config import (
    A_JUPITER, A_SATURN, ATM_JUPITER, DAY, E_SATURN, MU_SUN, R_JUPITER,
)
from mission.flight.controller import FlightController
from mission.flight.events import FlightLog
from mission.flight.timeline import MassTimeline, MissionTimeline, build_timeline, mass_timeline
from mission.physics.coplanarity import coplanarity
from mission.physics.design import post_flyby_branch
from mission.physics.flyby import (
    b_hyp, delta_hyp, e_hyp, oberth_dv, post_flyby, rp_for_apo,
)
from mission.physics.orbital import v_esc
from mission.physics.reference import check_voyager2
from mission.physics.transfer import Transfer, launch_window
from mission.physics.vehicle import AscentResult


@dataclass
class FlybySummary:
    """Сводка по пролёту на границе атмосферы и по забросу к Сатурну."""

    rp_low: float
    rp_saturn: float
    h_p_low_km: float
    h_p_saturn_km: float
    delta_low_deg: float
    delta_saturn_deg: float
    delta_max_deg: float
    need_delta_deg: float
    v_escape: float
    v_out_low: float
    oberth_dv: float
    vinf_after_oberth: float
    e_low: float
    b_low: float
    apo_saturn_km: float


@dataclass
class Mission:
    """Готовая модель миссии: условия перелёта, пролёт, выведение и журнал."""

    transfer: Transfer
    controller: FlightController
    stack: dict
    ascent: AscentResult
    log: FlightLog
    timeline: MissionTimeline
    mass: MassTimeline
    flyby: FlybySummary
    summary: dict
    voyager2: dict = field(default_factory=dict)
    coplanarity: dict = field(default_factory=dict)

    # --- Свойства для потребителей --------------------------------------------------
    @property
    def h_p_low(self) -> float:
        """Высота перицентра у границы атмосферы Юпитера, м."""
        return ATM_JUPITER

    @property
    def t_flyby(self) -> float:
        return self.transfer.tof

    @property
    def dv_oberth(self) -> float:
        return self.flyby.oberth_dv

    def mass_at(self, t: float) -> float:
        """Масса аппарата в момент t модельного времени (ступенчатая шкала)."""
        pts = self.mass.points
        m = pts[0]["m"]
        for p in pts:
            if p["t"] <= t:
                m = p["m"]
            else:
                break
        return m

    def summary_json(self) -> dict:
        return self.summary


def build_mission(with_ascent: bool = True) -> Mission:
    """Полный расчёт миссии: перелёт, пролёт, топливо, выведение, журнал событий."""
    tr = launch_window()
    controller = FlightController(transfer=tr)
    plan = controller.mission_plan()
    stack = plan["stack"]

    rp_saturn = rp_for_apo(A_SATURN * (1.0 + E_SATURN), tr.v_inf_j, +1, tr.v_jup)
    rp_low = controller.flyby_radius()

    v_esc_helio = v_esc(A_JUPITER, MU_SUN)
    need_delta = _delta_for_speed(tr.v_jup, tr.v_inf_j, v_esc_helio)
    vinf2, dv_ob = oberth_dv(rp_low, tr.v_inf_j, tr.v_jup)
    _, v_out_low_vec = post_flyby(rp_low, tr.v_inf_j, +1, tr.v_jup)
    branch_low = post_flyby_branch(tr, rp_low)

    flyby = FlybySummary(
        rp_low=rp_low, rp_saturn=rp_saturn,
        h_p_low_km=(rp_low - R_JUPITER) / 1e3,
        h_p_saturn_km=(rp_saturn - R_JUPITER) / 1e3,
        delta_low_deg=_deg(delta_hyp(rp_low, tr.v_inf_j)),
        delta_saturn_deg=_deg(delta_hyp(rp_saturn, tr.v_inf_j)),
        delta_max_deg=_deg(delta_hyp(rp_low, tr.v_inf_j)),
        need_delta_deg=need_delta,
        v_escape=v_esc_helio,
        v_out_low=float((v_out_low_vec[0] ** 2 + v_out_low_vec[1] ** 2) ** 0.5),
        oberth_dv=dv_ob, vinf_after_oberth=vinf2,
        e_low=e_hyp(rp_low, tr.v_inf_j), b_low=b_hyp(rp_low, tr.v_inf_j),
        apo_saturn_km=branch_low["r_apo"] / 1e3,
    )

    asc = controller.ascent(stack["m_stack"]) if with_ascent else None
    ascent_s = asc.t_final if asc is not None else 400.0
    log = controller.log(asc, plan) if asc is not None else FlightLog()
    timeline = build_timeline(ascent_s, tr.tof, hold_s=controller.hold_s)
    mass = mass_timeline(stack, dv_ob, tr.tof / DAY, controller.hold_s,
                         controller.sep_delay_s)

    voy = check_voyager2()
    cop = coplanarity(rp_low, tr.v_inf_j, tr.v_jup, tr.v_arr)
    _, v_out_passive = post_flyby(rp_low, tr.v_inf_j, +1, tr.v_jup)

    summary = dict(
        transfer=_transfer_dict(tr),
        flyby=dict(
            h_p_saturn_km=(rp_saturn - R_JUPITER) / 1e3,
            delta_saturn_deg=_deg(delta_hyp(rp_saturn, tr.v_inf_j)),
            delta_max_deg=flyby.delta_max_deg,
            need_delta_escape_deg=need_delta,
            v_escape_m_s=v_esc_helio,
            oberth_dv_m_s=dv_ob,
        ),
        comparison=dict(
            fact_launch="1977-08-20", fact_jupiter="1979-07-09",
            fact_tof_days=689, model_tof_days=tr.tof / DAY,
            fact_v_inf_km_s=7.60, model_v_inf_km_s=tr.v_inf_j / 1e3,
            fact_v_in_helio_km_s=9.86, model_v_in_helio_km_s=tr.v_arr / 1e3,
            fact_v_out_km_s=20.03,
            model_v_out_passive_km_s=float(np.linalg.norm(v_out_passive)) / 1e3,
            fact_delta_deg=voy["delta_deg"],
            model_delta_max_deg=flyby.delta_max_deg,
            model_oberth_dv_m_s=dv_ob,
        ),
        rk4_check=dict(delta_rk4_soi_deg=None, delta_formula_deg=None),
        voyager2_check=voy,
        coplanarity=cop,
    )

    return Mission(
        transfer=tr, controller=controller, stack=stack,
        ascent=asc if asc is not None else AscentResult(m0=stack["m_stack"]),
        log=log, timeline=timeline, mass=mass, flyby=flyby,
        summary=summary, voyager2=voy, coplanarity=cop,
    )


def _deg(rad: float) -> float:
    import math
    return math.degrees(rad)


def _delta_for_speed(v_j: float, v_inf: float, v_target: float) -> float:
    """Угол поворота, потребный для выхода на заданную гелиоцентрическую скорость."""
    import math
    cos_d = (v_j ** 2 + v_inf ** 2 - v_target ** 2) / (2.0 * v_j * v_inf)
    return math.degrees(math.acos(max(-1.0, min(1.0, cos_d))))


def _transfer_dict(tr: Transfer) -> dict:
    from dataclasses import asdict
    return asdict(tr)


__all__ = ["FlybySummary", "Mission", "build_mission"]
