"""Круговые и конические орбиты: скорости, период, элементы, положения по времени."""

from __future__ import annotations

import math

import numpy as np

from mission.config import MU_SUN


def period(a: float, mu: float) -> float:
    """Период обращения по орбите с большой полуосью a."""
    return 2.0 * math.pi * math.sqrt(a ** 3 / mu)


def v_circ(r: float, mu: float) -> float:
    """Круговая скорость на радиусе r."""
    return math.sqrt(mu / r)


def v_esc(r: float, mu: float) -> float:
    """Вторая космическая (параболическая) скорость на радиусе r."""
    return math.sqrt(2.0 * mu / r)


def helio_elements(r_vec: np.ndarray, v_vec: np.ndarray, mu: float = MU_SUN) -> dict:
    """Большая полуось, эксцентриситет и афелий гелиоцентрической орбиты по r и v."""
    r, v = float(np.linalg.norm(r_vec)), float(np.linalg.norm(v_vec))
    eps = 0.5 * v * v - mu / r
    h = float(r_vec[0] * v_vec[1] - r_vec[1] * v_vec[0])
    a = -mu / (2.0 * eps) if eps < 0 else math.inf
    e_vec = ((v * v - mu / r) * r_vec - float(np.dot(r_vec, v_vec)) * v_vec) / mu
    e = float(np.linalg.norm(e_vec))
    r_per = h * h / mu / (1.0 + e)
    return dict(eps=eps, a=a, e=e, r_per=r_per,
                r_apo=a * (1.0 + e) if math.isfinite(a) else math.inf)


def kepler_ellipse_pos(r0: np.ndarray, v0: np.ndarray, dt: float, mu: float = MU_SUN) -> np.ndarray:
    """Точное аналитическое положение на эллипсе по времени от начального состояния."""
    r_norm = float(np.linalg.norm(r0))
    v_norm = float(np.linalg.norm(v0))
    eps = 0.5 * v_norm ** 2 - mu / r_norm
    a = -mu / (2.0 * eps)
    e_vec = ((v_norm ** 2 - mu / r_norm) * r0 - float(np.dot(r0, v0)) * v0) / mu
    e = float(np.linalg.norm(e_vec))
    omega = math.atan2(float(e_vec[1]), float(e_vec[0]))
    theta0 = math.atan2(float(r0[1]), float(r0[0])) - omega
    E0 = 2.0 * math.atan2(math.sqrt(1.0 - e) * math.sin(0.5 * theta0),
                          math.sqrt(1.0 + e) * math.cos(0.5 * theta0))
    M0 = E0 - e * math.sin(E0)
    M = (M0 + math.sqrt(mu / a ** 3) * dt) % (2.0 * math.pi)
    E = M if e < 0.8 else math.pi
    for _ in range(45):
        E -= (E - e * math.sin(E) - M) / (1.0 - e * math.cos(E))
    x_orb = a * (math.cos(E) - e)
    y_orb = a * math.sqrt(1.0 - e ** 2) * math.sin(E)
    c, s = math.cos(omega), math.sin(omega)
    return np.array([c * x_orb - s * y_orb, s * x_orb + c * y_orb])


def kepler_hyperbola_pos(r0: np.ndarray, v0: np.ndarray, dt: float, mu: float = MU_SUN) -> np.ndarray:
    """Точное аналитическое положение на гелиоцентрической гиперболе ухода из системы (e > 1)."""
    r_norm = float(np.linalg.norm(r0))
    v_norm = float(np.linalg.norm(v0))
    eps = 0.5 * v_norm ** 2 - mu / r_norm
    a_abs = mu / (2.0 * eps)
    e_vec = ((v_norm ** 2 - mu / r_norm) * r0 - float(np.dot(r0, v0)) * v0) / mu
    e = float(np.linalg.norm(e_vec))
    h_z = float(r0[0] * v0[1] - r0[1] * v0[0])
    sign_h = 1.0 if h_z >= 0 else -1.0
    omega = math.atan2(float(e_vec[1]), float(e_vec[0]))

    # Проекции r0 в орбитальной системе (ось +x вдоль вектора эксцентриситета к перицентру)
    c, s = math.cos(omega), math.sin(omega)
    y0_orb = (-s * float(r0[0]) + c * float(r0[1])) * sign_h
    sinh_H0 = y0_orb / (a_abs * math.sqrt(e ** 2 - 1.0))
    H0 = math.asinh(sinh_H0)
    M0 = e * math.sinh(H0) - H0

    M = M0 + math.sqrt(mu / a_abs ** 3) * dt
    H = math.asinh(M / e)
    for _ in range(55):
        H -= (e * math.sinh(H) - H - M) / (e * math.cosh(H) - 1.0)
    x_orb = a_abs * (e - math.cosh(H))
    y_orb = sign_h * a_abs * math.sqrt(e ** 2 - 1.0) * math.sinh(H)
    return np.array([c * x_orb - s * y_orb, s * x_orb + c * y_orb])


def conic_branch(r0: np.ndarray, v0: np.ndarray, mu: float = MU_SUN, n: int = 2500):
    """Ветвь коники r(ν) = p / (1 + e·cos ν) для построения траектории на рисунке."""
    rn = float(np.linalg.norm(r0))
    h = float(r0[0] * v0[1] - r0[1] * v0[0])
    e_vec = ((float(v0 @ v0) - mu / rn) * r0 - float(r0 @ v0) * v0) / mu
    e = float(np.linalg.norm(e_vec))
    p = h * h / mu
    phi_e = math.atan2(float(e_vec[1]), float(e_vec[0]))
    nu = np.linspace(0, 2 * math.pi, n)
    r = p / (1.0 + e * np.cos(nu))
    return r * np.cos(phi_e + nu), r * np.sin(phi_e + nu)
