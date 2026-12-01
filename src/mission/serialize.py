"""Сохранение и загрузка рассчитанной миссии в JSON.

Живое окно и браузерный плеер берут готовый расчёт из файла, чтобы стартовать
без повторного интегрирования. Формат — обычный JSON, пригодный для чтения.
"""

from __future__ import annotations

import json
import math

import numpy as np

from mission.flight.controller import FlightController
from mission.flight.events import EventKind, FlightEvent, FlightLog
from mission.flight.program import PitchProgram
from mission.flight.timeline import MassTimeline, MissionTimeline, Phase
from mission.model import FlybySummary, Mission
from mission.physics.transfer import Transfer
from mission.physics.vehicle import AscentResult, StagePhase

VERSION = 1


def _jsonable(value):
    """Привести значение к виду, который понимает json.dump."""
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, float) and (math.isinf(value) or math.isnan(value)):
        return None
    if isinstance(value, dict):
        return {k: _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    return value


def save_mission(mission: Mission, path: str) -> None:
    """Записать миссию в JSON."""
    data = dict(
        version=VERSION,
        transfer=mission.transfer.__dict__,
        stack=mission.stack,
        ascent=dict(
            m0=mission.ascent.m0, track=mission.ascent.track,
            stages=[s.__dict__ for s in mission.ascent.stages],
            dv_grav=mission.ascent.dv_grav, dv_drag=mission.ascent.dv_drag,
            t_final=mission.ascent.t_final, h_final=mission.ascent.h_final,
            v_final=mission.ascent.v_final,
            gamma_final_deg=mission.ascent.gamma_final_deg,
            x_final=mission.ascent.x_final, m_final=mission.ascent.m_final,
            v_circ_final=mission.ascent.v_circ_final,
        ),
        events=[dict(kind=e.kind.value, t=e.t, label=e.label, phase=e.phase, code=e.code,
                     h=e.h, v=e.v, m=e.m, gamma_deg=e.gamma_deg, note=e.note)
                for e in mission.log.events],
        phases=[dict(index=p.index, key=p.key, title=p.title, t_start=p.t_start,
                     t_end=p.t_end, note=p.note, duration=p.duration,
                     slowdown=p.slowdown) for p in mission.timeline.phases],
        mass=dict(points=mission.mass.points, t_tmi_start=mission.mass.t_tmi_start,
                  t_tmi_end=mission.mass.t_tmi_end, t_sep=mission.mass.t_sep,
                  t_flyby=mission.mass.t_flyby, t_obert_end=mission.mass.t_obert_end,
                  t_end=mission.mass.t_end),
        flyby=mission.flyby.__dict__,
        summary=mission.summary,
        voyager2=mission.voyager2,
        coplanarity=mission.coplanarity,
        controller=dict(hold_s=mission.controller.hold_s, sep_delay_s=mission.controller.sep_delay_s,
                        h_tip=mission.controller.pitch.h_tip,
                        h_pitch=mission.controller.pitch.h_pitch),
    )
    with open(path, "w", encoding="utf-8") as f:
        json.dump(_jsonable(data), f, ensure_ascii=False)


def load_mission(path: str) -> Mission:
    """Прочитать миссию из JSON."""
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if data.get("version") != VERSION:
        raise ValueError("кэш другой версии")
    tr = Transfer(**{k: float(v) for k, v in data["transfer"].items()})
    asc_d = data["ascent"]
    asc = AscentResult(
        m0=asc_d["m0"], track=asc_d["track"],
        stages=[StagePhase(**s) for s in asc_d["stages"]],
        dv_grav=asc_d["dv_grav"], dv_drag=asc_d["dv_drag"],
        t_final=asc_d["t_final"], h_final=asc_d["h_final"], v_final=asc_d["v_final"],
        gamma_final_deg=asc_d["gamma_final_deg"], x_final=asc_d["x_final"],
        m_final=asc_d["m_final"], v_circ_final=asc_d["v_circ_final"],
    )
    log = FlightLog(events=[FlightEvent(kind=EventKind(e["kind"]), t=e["t"], label=e["label"],
                                        phase=e["phase"], code=e["code"], h=e["h"], v=e["v"],
                                        m=e["m"], gamma_deg=e["gamma_deg"], note=e["note"])
                            for e in data["events"]])
    ctrl_d = data["controller"]
    controller = FlightController(
        transfer=tr, pitch=PitchProgram(h_tip=ctrl_d["h_tip"], h_pitch=ctrl_d["h_pitch"]),
        hold_s=ctrl_d["hold_s"], sep_delay_s=ctrl_d["sep_delay_s"])
    timeline = MissionTimeline(phases=[Phase(**p) for p in data["phases"]],
                               ascent_s=asc.t_final, hold_s=controller.hold_s,
                               flyby_window_s=abs(data["phases"][3]["t_end"]
                                                  - data["phases"][3]["t_start"]) / 2.0)
    mass = MassTimeline(**data["mass"])
    flyby = FlybySummary(**data["flyby"])
    return Mission(transfer=tr, controller=controller, stack=data["stack"], ascent=asc,
                   log=log, timeline=timeline, mass=mass, flyby=flyby,
                   summary=data["summary"], voyager2=data["voyager2"],
                   coplanarity=data["coplanarity"])


__all__ = ["VERSION", "load_mission", "save_mission"]
