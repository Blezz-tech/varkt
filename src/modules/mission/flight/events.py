"""События полёта: включения двигателей, отстыковки, импульсы, переходы фаз."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class EventKind(str, Enum):
    """Тип события в журнале полёта."""

    LIFTOFF = "liftoff"
    IGNITION = "ignition"
    CUTOFF = "cutoff"
    SEPARATION = "separation"
    BURN_START = "burn_start"
    BURN_END = "burn_end"
    ARRIVAL = "arrival"


@dataclass
class FlightEvent:
    """Запись журнала: момент (с от старта), тип, подпись и состояние аппарата.

    `code` — короткое служебное имя события (используется в таблицах и сводках),
    `label` — подпись для кадра и журнала.
    """

    kind: EventKind
    t: float
    label: str
    phase: str = ""
    code: str = ""
    h: float = 0.0
    v: float = 0.0
    m: float = 0.0
    gamma_deg: float = 0.0
    note: str = ""

    def as_row(self, with_kind: bool = True) -> dict:
        """Строка для таблиц и JSON; `with_kind=False` — прежний состав сводок."""
        row = dict(event=self.code or self.label, t=self.t, h=self.h, v=self.v,
                   m=self.m, gamma_deg=self.gamma_deg)
        if with_kind:
            row["kind"] = self.kind.value
        return row


@dataclass
class FlightLog:
    """Журнал полёта в хронологическом порядке."""

    events: list[FlightEvent] = field(default_factory=list)

    def add(self, event: FlightEvent) -> None:
        self.events.append(event)

    def of_kind(self, *kinds: EventKind) -> list[FlightEvent]:
        return [e for e in self.events if e.kind in kinds]

    def first(self, kind: EventKind) -> FlightEvent | None:
        for e in self.events:
            if e.kind is kind:
                return e
        return None

    def rows(self) -> list[dict]:
        return [e.as_row() for e in self.events]
