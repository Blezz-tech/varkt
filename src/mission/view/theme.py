"""Оформление графиков: единые цвета, шрифты и стиль осей.

Текст подписей намеренно нейтральный и повторяет формулировки отчёта.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

#: Цвета линий и заливок
C_BLUE = "#1a73e8"
C_RED = "#ea4335"
C_GREEN = "#34a853"
C_ORANGE = "#e37400"
C_PURPLE = "#9334e6"
C_GRAY = "#9aa0a6"
C_YELLOW = "#fbbc04"
C_LIGHT_BLUE = "#8ab4f8"
C_SOFT_BG = "#f1f3f4"
C_SOFT_EDGE = "#dadce0"


def apply_style() -> None:
    """Базовый стиль рисунков отчёта."""
    plt.rcParams.update({
        "figure.dpi": 150, "font.size": 10, "axes.grid": True, "grid.alpha": 0.3,
        "axes.axisbelow": True, "savefig.bbox": "tight",
    })


def apply_animation_style() -> None:
    """Стиль кадров видео: чуть плотнее сетка, крупнее подписи."""
    plt.rcParams.update({
        "font.size": 10, "axes.grid": True, "grid.alpha": 0.25,
        "axes.axisbelow": True,
    })


def thousands(value: float, digits: int = 0) -> str:
    """Число с пробелами между разрядами (как в отчёте)."""
    return f"{value:,.{digits}f}".replace(",", " ")
