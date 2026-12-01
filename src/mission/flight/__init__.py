"""Полётный контроль: что аппарат делает, когда и в каком порядке.

Слой не считает физику сам, а задаёт входные условия для неё: программу
тангажа, моменты включения и выключения двигателей, отстыковки и переходы
между фазами миссии. Результат — журнал событий и расписание фаз, которые
используют и отображение, и текстовые отчёты.
"""

from mission.flight.controller import FlightController
from mission.flight.events import EventKind, FlightEvent, FlightLog
from mission.flight.program import PitchProgram, default_pitch_program
from mission.flight.timeline import Phase, MissionTimeline, build_timeline

__all__ = [
    "EventKind", "FlightController", "FlightEvent", "FlightLog",
    "MissionTimeline", "Phase", "PitchProgram",
    "build_timeline", "default_pitch_program",
]
