"""Полётный контроллер: последовательность действий аппарата по фазам миссии.

Контроллер ничего не рисует и не пишет файлов. Он задаёт программу выведения,
запускает расчёт физики и собирает журнал событий: зажигания, выгорания
ступеней, отстыковку ступени и блока выведения, импульсы ТМI и Оберта, пролёт
Юпитера, выход на скорость ухода.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from mission.config import (
    ATM_JUPITER, DAY, MS_KICK, R_JUPITER, STAGE1, STAGE2,
)
from mission.flight.events import EventKind, FlightEvent, FlightLog
from mission.flight.program import PitchProgram, default_pitch_program
from mission.physics.flyby import oberth_dv
from mission.physics.transfer import Transfer
from mission.physics.vehicle import AscentResult, ascend, spacecraft_stack

#: Пауза на орбите ожидания перед импульсом ТМI, с
HOLD_S = 1_800.0
#: Задержка сброса блока выведения после окончания импульса ТМI, с
SEP_DELAY_S = 30.0


@dataclass
class FlightController:
    """Действия аппарата: программа выведения и порядок включений."""

    transfer: Transfer
    pitch: PitchProgram = field(default_factory=default_pitch_program)
    hold_s: float = HOLD_S
    sep_delay_s: float = SEP_DELAY_S

    # --- Выведение ------------------------------------------------------------------
    def ascent(self, stack_mass: float) -> AscentResult:
        """Запуск выведения с заданной стартовой массой."""
        return ascend(stack_mass, self.pitch.angle)

    def ascent_events(self, asc: AscentResult) -> list[FlightEvent]:
        """Журнал участка выведения: зажигания, выгорания, отстыковка ступени."""
        events = [FlightEvent(EventKind.LIFTOFF, 0.0, "взлёт", "выведение",
                              code="liftoff", m=asc.m0, gamma_deg=90.0)]
        for i, st in enumerate(asc.stages):
            struct = (STAGE1, STAGE2)[i]["m_struct"]
            events.append(FlightEvent(EventKind.IGNITION, st.t_ign, f"зажигание {st.name}",
                                      "выведение", code=f"зажигание {st.name}",
                                      h=st.h, v=st.v, m=st.m_ign, gamma_deg=st.gamma_deg))
            events.append(FlightEvent(EventKind.CUTOFF, st.t_cutoff, f"сгорание {st.name}",
                                      "выведение", code=f"cutoff {st.name}", h=st.h,
                                      v=st.v, m=st.m_cutoff, gamma_deg=st.gamma_deg))
            if i == 0:
                events.append(FlightEvent(EventKind.SEPARATION, st.t_cutoff, "отрыв ступени 1",
                                          "выведение", code="отрыв ступени 1", h=st.h,
                                          v=st.v, m=st.m_cutoff - struct,
                                          gamma_deg=st.gamma_deg))
        return events

    # --- Полёт аппарата -------------------------------------------------------------
    def flyby_radius(self) -> float:
        """Радиус перицентра пролёта: граница атмосферы Юпитера."""
        return R_JUPITER + ATM_JUPITER

    def mission_plan(self) -> dict:
        """Импульсы и отстыковки после выведения: ТМI, сброс БУП, Оберт."""
        tr = self.transfer
        vinf2, dv_oberth = oberth_dv(self.flyby_radius(), tr.v_inf_j, tr.v_jup)
        stack = spacecraft_stack(tr.dv_tmi, dv_oberth)
        t_tmi_start = self.hold_s
        t_tmi_end = t_tmi_start + stack["t_tmi"]
        return dict(stack=stack, dv_oberth=dv_oberth, vinf_after=vinf2,
                    t_tmi_start=t_tmi_start, t_tmi_end=t_tmi_end,
                    t_sep=t_tmi_end + self.sep_delay_s)

    def mission_events(self, plan: dict) -> list[FlightEvent]:
        """Журнал импульсов и отстыковок аппарата."""
        tr, stack = self.transfer, plan["stack"]
        return [
            FlightEvent(EventKind.BURN_START, plan["t_tmi_start"], "импульс ТМI", "перелёт",
                        m=stack["m_stack"], note=f"Δv {tr.dv_tmi:.0f} м/с"),
            FlightEvent(EventKind.BURN_END, plan["t_tmi_end"], "ТМI окончен", "перелёт",
                        m=stack["m_after_tmi"]),
            FlightEvent(EventKind.SEPARATION, plan["t_sep"], "сброс БУП", "перелёт",
                        m=stack["m_after_sep"], note=f"−{MS_KICK:.0f} кг"),
        ]

    def flyby_events(self, plan: dict) -> list[FlightEvent]:
        """Журнал пролёта: встреча с Юпитером, импульс Оберта, выход на скорость ухода."""
        tr, stack = self.transfer, plan["stack"]
        h_p = self.flyby_radius() - R_JUPITER
        return [
            FlightEvent(EventKind.ARRIVAL, tr.tof, "пролёт Юпитера", "пролёт",
                        note=f"h_p = {h_p / 1e3:.0f} км"),
            FlightEvent(EventKind.BURN_START, tr.tof, "импульс Оберта", "пролёт",
                        note=f"Δv {plan['dv_oberth']:.1f} м/с"),
            FlightEvent(EventKind.BURN_END, tr.tof + stack["t_obert"],
                        "выход на скорость ухода", "уход",
                        m=stack["m_after_obert"]),
        ]

    # --- Сборка журнала -------------------------------------------------------------
    def log(self, asc: AscentResult, plan: dict) -> FlightLog:
        """Полный журнал полёта: выведение, импульсы, пролёт, уход."""
        log = FlightLog()
        for event in (self.ascent_events(asc) + self.mission_events(plan)
                      + self.flyby_events(plan)):
            log.add(event)
        log.events.sort(key=lambda e: e.t)
        return log


__all__ = ["DAY", "FlightController", "HOLD_S", "SEP_DELAY_S"]
