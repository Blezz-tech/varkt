"""Поправки за некомпланарность орбит Земли и Юпитера (i = 1.303°)."""

from __future__ import annotations

import math

import numpy as np

from mission.config import A_JUPITER, I_JUPITER_ECL, MU_JUPITER, SOI_JUPITER
from mission.physics.flyby import delta_hyp, oberth_dv, post_flyby


def coplanarity(rp: float, vinf: float, v_j: float, v_arr: float,
                mu: float = MU_JUPITER) -> dict:
    """Поправки за наклонение орбиты Юпитера к плоскости перелёта.

    Плоскость перелёта = эклиптика (орбита Земли, i = 0). Орбита Юпитера
    наклонена к эклиптике на i_J = 1.303° (NASA). Разбираются два граничных
    случая, покрывающие любую фазу встречи:

    1) Встреча в узле: положение Юпитера на эклиптике, но вектор его скорости
       наклонён к плоскости перелёта на epsilon = i_J. Тогда:
       - |v∞| в системе Юпитера растёт (векторная разность v_прил - v_J3);
       - плоскость пролёта (содержит v∞ и радиус перицентра, лежащий
         в эклиптике — прицеливание сохраняется в проекции на эклиптику)
         наклонена к орбитальной плоскости Юпитера на азимутальный угол beta;
       - гелиоцентрическая скорость после пролёта и наклонение выходящей
         асимптоты считаются векторно (поворот Родригеса в плоскости пролёта).
    2) Встреча в максимальной широте: Юпитер отклонён от эклиптики не более
       чем на a_J * sin(i_J) — это отклонение целиком поглощается сферой
       действия (r_SOI); v_J лежит в эклиптике и поправок к |v∞|,
       e, delta нет вовсе.

    Поправки малы (сотые-десятые процентов), но допущение компланарности
    снято: его влияние ограничено и вычислено. Импульс Оберта зависит только
    от |v∞| и r_p в системе планеты, поэтому меняется лишь на величину
    поправки к |v∞|.
    """
    eps = I_JUPITER_ECL
    # --- Случай 1: встреча в узле, v_J наклонена на epsilon -----------------
    v_j3 = np.array([0.0, v_j * math.cos(eps), v_j * math.sin(eps)])
    v_in3 = np.array([0.0, v_arr, 0.0]) - v_j3           # v∞, система Юпитера
    vinf3 = float(np.linalg.norm(v_in3))
    d3 = delta_hyp(rp, vinf3, mu)  # уже в радианах
    # Направление радиуса перицентра — в эклиптике, перпендикулярно проекции v∞.
    r_hat = np.cross(np.array([0.0, 0.0, 1.0]), v_in3)
    r_hat /= np.linalg.norm(r_hat)
    # Нормаль плоскости пролёта: m = v∞ × r_p (в плоском пределе — +z).
    m = np.cross(v_in3, r_hat)
    m /= np.linalg.norm(m)
    # Поворот v∞ на delta3 вокруг m (формула Родригеса).
    c, s = math.cos(d3), math.sin(d3)
    v_out3 = (v_in3 * c + np.cross(m, v_in3) * s
              + m * float(np.dot(m, v_in3)) * (1.0 - c))
    v_helio3 = v_j3 + v_out3
    # Плоский эталон (та же геометрия при epsilon = 0).
    _, v_helio2 = post_flyby(rp, vinf, +1, v_j)
    v2 = float(np.linalg.norm(v_helio2))
    v3 = float(np.linalg.norm(v_helio3))
    # Азимутальный угол beta: между v∞ и орбитальной плоскостью Юпитера.
    # В узле радиус-вектор Юпитера лежит в эклиптике (в кадре post_flyby — вдоль +x).
    n_j = np.cross(np.array([1.0, 0.0, 0.0]), v_j3 / v_j)
    beta = math.degrees(math.asin(abs(float(np.dot(v_in3, n_j))) / vinf3))
    # Наклонение выходящей асимптоты к эклиптике.
    gamma = math.degrees(math.asin(abs(float(v_helio3[2])) / v3))
    # Импульс Оберта с поправленным |v∞| (величина в системе планеты).
    _, dv_ob3 = oberth_dv(rp, vinf3, v_j, mu)
    _, dv_ob2 = oberth_dv(rp, vinf, v_j, mu)
    # Граничный случай 2: отклонение положения Юпитера от эклиптики в узле-вне.
    miss_max = A_JUPITER * math.sin(eps)
    return dict(
        incl_ecl_deg=math.degrees(eps),
        v_inf_planar_m_s=vinf, v_inf_3d_m_s=vinf3, d_v_inf_m_s=vinf3 - vinf,
        delta_planar_deg=math.degrees(delta_hyp(rp, vinf, mu)),
        delta_3d_deg=math.degrees(d3),
        v_out_planar_m_s=v2, v_out_3d_m_s=v3, d_v_out_m_s=v3 - v2,
        outplane_v_out_m_s=float(abs(v_helio3[2])),
        gamma_out_deg=gamma, beta_max_deg=beta,
        oberth_dv_planar_m_s=dv_ob2, oberth_dv_3d_m_s=dv_ob3,
        node_miss_max_m=miss_max, soi_m=SOI_JUPITER,
        soi_covers_miss=bool(miss_max < SOI_JUPITER),
    )
