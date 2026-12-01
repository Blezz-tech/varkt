"""Подстановка справочных данных пролёта «Вояджера-2» у Юпитера в формулы модели."""

from __future__ import annotations

import math

from mission.config import VOYAGER2
from mission.physics.flyby import delta_hyp, e_hyp


def check_voyager2() -> dict:
    """Табличные числа NASA (09.07.1979) в выведенных формулах гиперболы и треугольника скоростей."""
    mu, rp, vinf = VOYAGER2["mu_jup"], VOYAGER2["r_p"], VOYAGER2["v_inf"]
    vj, vin = VOYAGER2["v_jup"], VOYAGER2["v_in_helio"]

    e = e_hyp(rp, vinf, mu)
    delta = delta_hyp(rp, vinf, mu)
    # Угол входа между векторами v_Юпитера и v_inf до пролёта по теореме косинусов:
    cos_phi_in = (vin ** 2 - vj ** 2 - vinf ** 2) / (2.0 * vj * vinf)
    phi_in = math.acos(cos_phi_in)
    # После поворота вектора v_inf к направлению движения Юпитера на угол delta:
    phi_out = phi_in - delta
    v_out_model = math.sqrt(vj ** 2 + vinf ** 2 + 2.0 * vj * vinf * math.cos(phi_out))

    return dict(
        r_p_km=rp,
        rp_over_R=rp / VOYAGER2["R_jup"],
        v_inf_km_s=vinf,
        e=e,
        delta_deg=math.degrees(delta),
        v_in_km_s=vin,
        v_out_model_km_s=v_out_model,
        v_out_nasa_km_s=VOYAGER2["v_out_nasa"],
        dv_nasa_km_s=VOYAGER2["v_out_nasa"] - vin,
        rel_err_percent=abs(v_out_model - VOYAGER2["v_out_nasa"]) / VOYAGER2["v_out_nasa"] * 100.0,
    )
