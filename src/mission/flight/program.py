"""Программа тангажа (крена) ракеты-носителя на участке выведения."""

from __future__ import annotations

import math
from dataclasses import dataclass

from mission.config import H_PITCH, H_TIP


@dataclass(frozen=True)
class PitchProgram:
    """Угол тангажа как функция высоты: вертикальный участок и экспоненциальный крен."""

    h_tip: float = H_TIP
    h_pitch: float = H_PITCH
    theta0_deg: float = 90.0

    def angle(self, h: float) -> float:
        """Угол тангажа к местному горизонту, рад."""
        if h < self.h_tip:
            return math.radians(self.theta0_deg)
        return max(0.0, math.radians(self.theta0_deg) * math.exp(-(h - self.h_tip) / self.h_pitch))

    def describe(self) -> str:
        return "90°·exp(−(h−h_tip)/H_PITCH)"


def default_pitch_program() -> PitchProgram:
    """Штатная программа выведения на орбиту 100 км."""
    return PitchProgram()
