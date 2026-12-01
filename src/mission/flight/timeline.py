"""Расписание миссии: фазы полёта во времени и баланс массы аппарата."""

from __future__ import annotations

from dataclasses import dataclass, field

from mission.config import DAY


@dataclass(frozen=True)
class Phase:
    """Фаза полёта: окно модельного времени и назначение участка."""

    index: int
    key: str
    title: str
    t_start: float            # с, модельное время (0 — отлёт с орбиты Земли)
    t_end: float
    note: str = ""
    duration: float = 0.0     # длительность фазы в ролике, с экрана
    slowdown: float = 1.0     # показатель замедления времени у перицентра

    def contains(self, t: float) -> bool:
        return self.t_start <= t <= self.t_end


@dataclass
class MassTimeline:
    """Кусочно-линейная шкала массы аппарата по фазам (с и кг)."""

    points: list[dict] = field(default_factory=list)
    t_tmi_start: float = 0.0
    t_tmi_end: float = 0.0
    t_sep: float = 0.0
    t_flyby: float = 0.0
    t_obert_end: float = 0.0
    t_end: float = 0.0


def mass_timeline(stack: dict, dv_oberth: float, tof_days: float,
                  hold_s: float = 1_800.0, sep_delay_s: float = 30.0) -> MassTimeline:
    """Масса аппарата по фазам: выведение, ТМI, сброс БУП, перелёт, Оберт, уход."""
    t_orbit = 400.0                      # выход на орбиту (окончание 2-й ступени)
    t_hold = hold_s                      # блокировка на орбите до окна выхода
    t_tmi_end = t_hold + stack["t_tmi"]
    t_sep = t_tmi_end + sep_delay_s      # сброс БУП после импульса ТМI
    t_flyby = tof_days * DAY
    t_obert_end = t_flyby + stack["t_obert"]
    t_end = t_flyby + 1_500.0 * DAY
    m0, m1 = stack["m_stack"], stack["m_after_tmi"]
    m2, m3 = stack["m_after_sep"], stack["m_probe_wet"]
    m4, m5 = stack["m_probe_wet"], stack["m_after_obert"]
    return MassTimeline(
        points=[
            dict(t=t_orbit, m=m0, label="выход на орбиту"),
            dict(t=t_hold, m=m0, label="блокировка"),
            dict(t=t_hold, m=m1, label=None),          # начало ТМI
            dict(t=t_tmi_end, m=m1, label=None),       # конец ТМI
            dict(t=t_sep, m=m2, label="сброс БУП"),
            dict(t=t_sep, m=m3, label=None),
            dict(t=t_flyby, m=m3, label="Юпитер"),
            dict(t=t_flyby, m=m4, label=None),         # начало Оберта
            dict(t=t_obert_end, m=m4, label=None),     # конец Оберта
            dict(t=t_obert_end, m=m5, label=None),
            dict(t=t_end, m=m5, label=None),
        ],
        t_tmi_start=t_hold, t_tmi_end=t_tmi_end, t_sep=t_sep,
        t_flyby=t_flyby, t_obert_end=t_obert_end, t_end=t_end,
    )


@dataclass
class MissionTimeline:
    """Фазы миссии в модельном времени и привязка к ним событий."""

    phases: list[Phase]
    ascent_s: float = 0.0
    hold_s: float = 1_800.0
    flyby_window_s: float = 1.8 * DAY

    def phase_at(self, t: float) -> Phase:
        for p in self.phases:
            if p.contains(t):
                return p
        return self.phases[-1] if t > self.phases[-1].t_end else self.phases[0]

    def ascent_start(self) -> float:
        """Модельный момент старта ракеты (отрицательное время до отлёта)."""
        return -(self.ascent_s + self.hold_s)


def build_timeline(ascent_s: float, tof_s: float, post_s: float = 1_500.0 * DAY,
                   hold_s: float = 1_800.0,
                   flyby_window_s: float = 1.8 * DAY) -> MissionTimeline:
    """Собрать расписание по длительности выведения, перелёта и участка ухода."""
    t_ascent = -(ascent_s + hold_s)
    phases = [
        Phase(0, "ascent", "Выведение на орбиту 100 км", t_ascent, -hold_s,
              "вертикальный участок, крен, отстыковка ступени", 4.0),
        Phase(0, "coast", "Орбита ожидания", -hold_s, 0.0,
              "пассивный полёт до окна отлёта", 0.0),
        Phase(1, "transfer", "Перелёт Земля → Юпитер", 0.0, tof_s,
              "полуэллипс в поле Солнца", 6.0),
        Phase(2, "flyby", "Пролёт Юпитера", tof_s - flyby_window_s,
              tof_s + flyby_window_s, "гипербола в сфере действия, импульс Оберта",
              7.0, slowdown=1.75),
        Phase(3, "escape", "Уход из Солнечной системы", tof_s + flyby_window_s,
              tof_s + flyby_window_s + post_s, "разомкнутая гелиоцентрическая орбита", 5.0),
    ]
    return MissionTimeline(phases=phases, ascent_s=ascent_s, hold_s=hold_s,
                           flyby_window_s=flyby_window_s)


__all__ = ["MassTimeline", "MissionTimeline", "Phase", "build_timeline", "mass_timeline"]
