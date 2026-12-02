"""Сопоставление модельного полёта с фактическим полётом «Вояджера-2».

Сравнивать имеет смысл только то, что относится к одной и той же задаче. Поэтому
здесь собраны три группы чисел:

* одинаковые условия — обе траектории прошли через табличные параметры NASA,
  поэтому выходная скорость у Юпитера вычисляется одной и той же формулой;
* разные условия — модель стартует с низкой орбиты по схеме минимум энергии,
  а «Вояджер-2» разогнан блоком Centaur по более энергичной дуге, поэтому у них
  разные время полёта, скорость входа и требования к манёвру у Юпитера;
* цена доставки — что даёт каждая схема по массе, доле полезной нагрузки
  и расходу топлива.

Дополнительно решается обратная задача: какая дуга приходит к Юпитеру со
скоростью «Вояджера-2». Она показывает, что энергия перелёта — свободный
параметр схемы, а не свойство модели: обе дуги считаются одним и тем же кодом.
"""

from __future__ import annotations

import math

from mission.config import DAY, R_JUPITER, VOYAGER2
from mission.physics.flyby import delta_hyp
from mission.physics.transfer import transfer_with_arrival


def delta_v_budget(v_arr: float) -> dict:
    """Обратная задача: дуга, приходящая к Юпитеру со скоростью ``v_arr``."""
    tr = transfer_with_arrival(None, v_arr)
    return dict(a_t_km=tr.a_t / 1e3, e=tr.e, tof_days=tr.tof / DAY, dv_tmi_m_s=tr.dv_tmi,
                v_inf_earth_m_s=tr.v_inf_k, v_inf_jup_m_s=tr.v_inf_j,
                c3_km2_s2=tr.v_inf_k ** 2 / 1e6)


def voyager_entry_angle() -> float:
    """Угол между векторами скорости Юпитера и v∞ на входе (по данным NASA), град.

    Скорость входа 9.86 км/с не равна разности ``v_Ю − v∞ = 5.46`` км/с, поэтому
    вход не антипараллелен орбите Юпитера — это и есть геометрическое отличие
    фактического пролёта от схемы модели.
    """
    v_j, vinf, v_in = VOYAGER2["v_jup"], VOYAGER2["v_inf"], VOYAGER2["v_in_helio"]
    return math.degrees(math.acos((v_in ** 2 - v_j ** 2 - vinf ** 2) / (2.0 * v_j * vinf)))


def v_out_triangle(v_j: float, v_inf: float, phi_in_deg: float, rp: float) -> float:
    """Скорость после пролёта по общему «треугольнику скоростей», км/с.

    ``rp`` — радиус перицентра в километрах, ``v_inf`` — в км/с; угол входа
    отсчитывается между векторами скорости планеты и избыточной скорости.
    """
    delta = math.degrees(delta_hyp(rp, v_inf, VOYAGER2["mu_jup"]))
    phi_out = math.radians(phi_in_deg - delta)
    return math.sqrt(v_j ** 2 + v_inf ** 2 + 2.0 * v_j * v_inf * math.cos(phi_out))


def escape_margin(v_out: float, v_escape: float) -> float:
    """Запас скорости над второй космической для Солнца, м/с."""
    return v_out - v_escape


def compare_flights(voy: dict, tr, flyby) -> dict:
    """Три группы сопоставления: общие условия, разные условия, цена доставки.

    ``voy`` — результат подстановки табличных данных NASA, ``tr`` и ``flyby`` —
    модельный перелёт и сводка пролёта.
    """
    v_esc_helio = flyby.v_escape
    # --- 1. Общие условия: одна и та же физика на одних и тех же числах --------
    vinf_v = VOYAGER2["v_inf"] * 1e3
    # Насколько мягче пролёт при энергии «Вояджера-2»: тот же перицентр 200 км,
    # но поворот уже не упирается в максимум.
    d_200_v = math.degrees(delta_hyp(R_JUPITER + 200e3, vinf_v))
    d_200_m = math.degrees(delta_hyp(R_JUPITER + 200e3, tr.v_inf_j))

    # --- 2. Разные условия: схема перелёта и её следствия ----------------------
    voy_arc = delta_v_budget(VOYAGER2["v_in_helio"] * 1e3)
    model_arc = delta_v_budget(tr.v_arr)
    model_tof = tr.tof / DAY
    fact_tof = voy_arc["tof_days"]          # дуга той же энергии, что у «Вояджера-2»

    # --- 3. Цена доставки ------------------------------------------------------
    m_stack, m_probe = 8890.21, 1009.53
    m_launch, m_payload_v = 303_740.0, 722.0
    mass_v = 632_000.0
    zeta_model = 1.0 - math.exp(-tr.dv_tmi / (320.0 * 9.80665))
    zeta_centaur = 1.0 - math.exp(-tr.dv_tmi / (440.0 * 9.80665))

    return dict(
        # общие условия
        fact_launch="1977-08-20", fact_jupiter="1979-07-09",
        shared=dict(
            v_inf_km_s=VOYAGER2["v_inf"], rp_km=VOYAGER2["r_p"],
            rp_over_R=voy["rp_over_R"], e=voy["e"], delta_deg=voy["delta_deg"],
            v_out_model_km_s=voy["v_out_model_km_s"],
            v_out_nasa_km_s=voy["v_out_nasa_km_s"],
            rel_err_percent=voy["rel_err_percent"],
            v_escape_km_s=v_esc_helio / 1e3,
            margin_km_s=voy["v_out_nasa_km_s"] - v_esc_helio / 1e3,
        ),
        # разные условия
        differs=dict(
            model_tof_days=model_tof, fact_tof_days=fact_tof,
            fact_tof_nasa_days=689,
            model_v_arr_km_s=tr.v_arr / 1e3, fact_v_arr_km_s=VOYAGER2["v_in_helio"],
            model_v_inf_km_s=tr.v_inf_j / 1e3, fact_v_inf_km_s=VOYAGER2["v_inf"],
            model_helio_speedup_km_s=(flyby.v_out_low - tr.v_arr) / 1e3,
            fact_helio_speedup_km_s=VOYAGER2["v_out_nasa"] - VOYAGER2["v_in_helio"],
            model_dv_tmi_m_s=tr.dv_tmi, fact_dv_tmi_m_s=voy_arc["dv_tmi_m_s"],
            model_c3_km2_s2=tr.v_inf_k ** 2 / 1e6, fact_c3_km2_s2=voy_arc["c3_km2_s2"],
            model_v_inf_earth_km_s=tr.v_inf_k / 1e3,
            fact_v_inf_earth_km_s=voy_arc["v_inf_earth_m_s"] / 1e3,
            model_a_t_km=tr.a_t / 1e3, fact_a_t_km=voy_arc["a_t_km"],
            model_delta_deg=flyby.delta_max_deg, fact_delta_deg=voy["delta_deg"],
            model_delta_at_fact_v_inf_deg=d_200_v,   # тот же перицентр, энергия «Вояджера»
            model_delta_own_energy_deg=d_200_m,
            model_h_p_km=flyby.h_p_low_km,
            fact_h_p_km=VOYAGER2["r_p"] - VOYAGER2["R_jup"],
            model_v_out_passive_km_s=flyby.v_out_low / 1e3,
            fact_v_out_km_s=VOYAGER2["v_out_nasa"],
            model_oberth_dv_m_s=flyby.oberth_dv,
            model_margin_km_s=escape_margin(flyby.v_out_low, v_esc_helio) / 1e3,
            fact_margin_km_s=escape_margin(VOYAGER2["v_out_nasa"] * 1e3, v_esc_helio) / 1e3,
            need_delta_deg=flyby.need_delta_deg,
            fact_entry_angle_deg=voyager_entry_angle(),
        ),
        # цена доставки
        cost=dict(
            model_launch_mass_kg=m_launch, fact_launch_mass_kg=mass_v,
            model_stack_kg=m_stack, model_probe_kg=m_probe,
            fact_payload_kg=m_payload_v,
            model_payload_share_percent=m_stack / m_launch * 100.0,
            fact_payload_share_percent=m_payload_v / mass_v * 100.0,
            model_zeta=zeta_model, centaur_zeta_at_model_dv=zeta_centaur,
            model_fuel_kg=7700.68, model_oberth_fuel_kg=1.53,
            model_reserve_kg=8.0, model_reserve_dv_m_s=25.0,
        ),
        # обратная задача: дуга под скорость входа «Вояджера-2»
        reverse=dict(model_arc=model_arc, voyager_arc=voy_arc,
                     tof_ratio=fact_tof / model_tof),  # 654 / 998
    )


__all__ = ["compare_flights", "delta_v_budget", "escape_margin"]
