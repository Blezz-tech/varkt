"""Гиперболический пролёт в сфере действия Юпитера и эффект Оберта."""

from __future__ import annotations

import math

import numpy as np

from mission.config import A_JUPITER, ATM_JUPITER, MU_JUPITER, MU_SUN, R_JUPITER
from mission.physics.orbital import helio_elements, v_esc


def e_hyp(rp: float, vinf: float, mu: float = MU_JUPITER) -> float:
    """Эксцентриситет пролётной гиперболы: e = 1 + r_p * v_inf^2 / mu."""
    return 1.0 + rp * vinf ** 2 / mu


def delta_hyp(rp: float, vinf: float, mu: float = MU_JUPITER) -> float:
    """Угол поворота вектора скорости: delta = 2 * arcsin(1/e)."""
    return 2.0 * math.asin(1.0 / e_hyp(rp, vinf, mu))


def vp_hyp(rp: float, vinf: float, mu: float = MU_JUPITER) -> float:
    """Скорость в перицентре гиперболы, м/с."""
    return math.sqrt(vinf ** 2 + 2.0 * mu / rp)


def b_hyp(rp: float, vinf: float, mu: float = MU_JUPITER) -> float:
    """Прицельный параметр: b = r_p * sqrt((e + 1) / (e - 1)).

    При vinf -> 0 гипербола вырождается в параболу (e -> 1) и b -> inf.
    """
    if vinf <= 0.0:
        return math.inf
    e = e_hyp(rp, vinf, mu)
    return rp * math.sqrt((e + 1.0) / (e - 1.0))


def rk4_step(r: np.ndarray, v: np.ndarray, dt: float, mu: float = MU_JUPITER):
    """Один классический шаг метода Рунге—Кутты 4-го порядка для r'' = -mu * r / |r|^3."""
    def acc(pos):
        return -mu * pos / (np.linalg.norm(pos) ** 3)

    k1_r, k1_v = v, acc(r)
    k2_r, k2_v = v + 0.5 * dt * k1_v, acc(r + 0.5 * dt * k1_r)
    k3_r, k3_v = v + 0.5 * dt * k2_v, acc(r + 0.5 * dt * k2_r)
    k4_r, k4_v = v + dt * k3_v, acc(r + dt * k3_r)
    r_next = r + (dt / 6.0) * (k1_r + 2.0 * k2_r + 2.0 * k3_r + k4_r)
    v_next = v + (dt / 6.0) * (k1_v + 2.0 * k2_v + 2.0 * k3_v + k4_v)
    return r_next, v_next


def propagate_rk4_from_pericenter(rp: float, vinf: float, dt: float = 20.0,
                                  r_limit: float = 4.5e8, mu: float = MU_JUPITER):
    """Численная проверка гиперболы с постоянным шагом dt от перицентра вперёд и назад."""
    vp = vp_hyp(rp, vinf, mu)
    r0, v0 = np.array([rp, 0.0]), np.array([0.0, vp])

    fwd, r, v = [r0], r0.copy(), v0.copy()
    while np.linalg.norm(r) < r_limit:
        r, v = rk4_step(r, v, +dt, mu)
        fwd.append(r)
    v_out = v

    bwd, r, v = [], r0.copy(), v0.copy()
    while np.linalg.norm(r) < r_limit:
        r, v = rk4_step(r, v, -dt, mu)
        bwd.append(r)
    v_in = v

    traj = np.array(bwd[::-1] + fwd)
    cos_d = np.clip(np.dot(v_in, v_out) / (np.linalg.norm(v_in) * np.linalg.norm(v_out)), -1.0, 1.0)
    return traj, math.degrees(math.acos(float(cos_d)))


def turn_vinf(vinf_in: np.ndarray, delta: float, side: int) -> np.ndarray:
    """Поворот вектора v_inf на угол delta (side = +1 позади планеты — разгон)."""
    c, s = math.cos(side * delta), math.sin(side * delta)
    return np.array([[c, -s], [s, c]]) @ vinf_in


def post_flyby(rp: float, vinf: float, side: int, v_j: float):
    """Треугольник скоростей: v_out = v_J + v_inf_out."""
    vinf_in = np.array([0.0, -vinf])
    vinf_out = turn_vinf(vinf_in, delta_hyp(rp, vinf), side)
    return vinf_out, np.array([0.0, v_j]) + vinf_out


def hyperbola_local(rp: float, e: float, t: float, mu: float = MU_JUPITER) -> np.ndarray:
    """Положение КА относительно Юпитера (2D) в момент времени t от перицентра.

    В точке встречи (-A_JUPITER, 0) Юпитер летит вниз (v_J = (0, -v_j)), а КА входит снизу
    вдоль +y, огибает Юпитер позади по орбите на высоте r_p - R_Ю и разворачивается на δ.
    """
    a_abs = rp / (e - 1.0)
    n = math.sqrt(mu / a_abs ** 3)
    M = n * t
    H = math.asinh(M / max(e, 1.0001))
    for _ in range(50):
        H -= (e * math.sinh(H) - H - M) / (e * math.cosh(H) - 1.0)
    psi_asym = math.acos(-1.0 / e)
    rot_ang = 0.5 * math.pi - (math.pi - psi_asym)
    x0 = a_abs * (e - math.cosh(H))
    y0 = a_abs * math.sqrt(e ** 2 - 1.0) * math.sinh(H)
    c, s = math.cos(rot_ang), math.sin(rot_ang)
    return np.array([c * x0 - s * y0, s * x0 + c * y0])


def rp_for_apo(apo_target: float, vinf: float, side: int, v_j: float,
               r_helio: float = A_JUPITER) -> float | None:
    """Подбор радиуса перицентра пролёта под заданный афелий делением отрезка пополам."""
    def f(rp):
        _, v_out = post_flyby(rp, vinf, side, v_j)
        return helio_elements(np.array([r_helio, 0.0]), v_out)["r_apo"] - apo_target

    lo, hi = R_JUPITER + ATM_JUPITER + 10_000, 200 * R_JUPITER
    if f(lo) * f(hi) > 0:
        return None
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if f(lo) * f(mid) <= 0:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


def oberth_dv(rp: float, vinf: float, v_j: float,
              mu: float = MU_JUPITER) -> tuple[float, float]:
    """Импульс Delta_v в перицентре гиперболы для достижения второй космической скорости.

    Самосогласованный расчёт: импульс увеличивает v_inf до v_inf', что меняет
    эксцентриситет e' = 1 + r_p * v_inf'^2 / mu и угол поворота delta' = 2 * arcsin(1 / e').
    Требуемая v_inf' — наименьший корень уравнения |v_вых(v_inf', delta')| = v_esc
    (треугольник скоростей с обновлённым delta'). Корень ищется сканированием
    (первое пересечение) с последующим делением отрезка пополам, так как
    |v_вых(v_inf')| немонотонен.
    """
    v_esc_helio = v_esc(A_JUPITER, MU_SUN)

    def v_out_of(vinf2: float) -> float:
        d = delta_hyp(rp, vinf2, mu)
        return math.sqrt(v_j ** 2 + vinf2 ** 2 - 2.0 * v_j * vinf2 * math.cos(d))

    def gap(vinf2: float) -> float:
        return v_out_of(vinf2) - v_esc_helio

    if gap(vinf) >= 0.0:
        return vinf, 0.0
    # Верхняя граница с gap > 0 (при v_inf' -> inf выходная скорость -> inf).
    hi = max(2.0 * vinf, vinf + 1000.0)
    while gap(hi) <= 0.0 and hi < 1e7:
        hi = vinf + 2.0 * (hi - vinf)
    # Первое пересечение нуля (минимальный v_inf' => минимальный Delta_v).
    n_scan = 500
    prev = vinf
    bracket = None
    for i in range(1, n_scan + 1):
        cur = vinf + (hi - vinf) * i / n_scan
        if gap(cur) >= 0.0:
            bracket = (prev, cur)
            break
        prev = cur
    if bracket is None:  # pragma: no cover — недостижимо при hi с gap > 0
        bracket = (vinf, hi)
    lo, hi_b = bracket
    for _ in range(80):
        mid = 0.5 * (lo + hi_b)
        if gap(mid) >= 0.0:
            hi_b = mid
        else:
            lo = mid
    vinf2 = 0.5 * (lo + hi_b)
    dv = vp_hyp(rp, vinf2, mu) - vp_hyp(rp, vinf, mu)
    return vinf2, dv
