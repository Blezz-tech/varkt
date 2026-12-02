"""Проверки физики и воспроизводимости расчёта.

Запуск:  python -m pytest tests -q        (или python tests/test_physics.py)

Смысл: числа, на которых держатся отчёт и презентация, должны проверяться
за секунду. Если правка в физике сдвинет хоть одно из них, тест упадёт
раньше, чем это попадёт в PDF.
"""

from __future__ import annotations

import math
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src", "modules"))

import pytest  # noqa: E402

from mission.config import (  # noqa: E402
    A_EARTH, A_JUPITER, MU_EARTH, MU_JUPITER, R_EARTH, R_JUPITER, VOYAGER2,
)
from mission.model import build_mission  # noqa: E402
from mission.physics.flyby import (  # noqa: E402
    b_hyp, delta_hyp, e_hyp, post_flyby, vp_hyp,
)
from mission.physics.orbital import v_circ, v_esc  # noqa: E402
from mission.physics.transfer import transfer_with_arrival  # noqa: E402


@pytest.fixture(scope="module")
def mission():
    """Модель миссии считается один раз на весь модуль."""
    return build_mission()


# --- формулы пролёта ---------------------------------------------------------------

def test_eccentricity_formula_matches_definition():
    """e = 1 + r_p v∞²/μ совпадает с расчётом через энергию и момент."""
    rp, vinf = R_JUPITER + 200e3, 5643.3
    e = e_hyp(rp, vinf)
    eps = vinf ** 2 / 2.0
    a = MU_JUPITER / (2.0 * eps)          # модуль большой полуоси гиперболы
    assert e == pytest.approx(1.0 + rp / a, rel=1e-12)


def test_turn_angle_tends_to_limits():
    """δ → 0 при быстром пролёте и δ → 180° при медленном вплотную."""
    fast = math.degrees(delta_hyp(R_JUPITER * 50, 30_000.0))
    slow = math.degrees(delta_hyp(R_JUPITER + 1.0, 1.0))
    assert fast < 10.0
    assert slow > 179.0


def test_impact_parameter_matches_momentum():
    """b = r_p√((e+1)/(e−1)) совпадает с b = r_p v_p / v∞."""
    rp, vinf = R_JUPITER + 200e3, 5643.3
    b_formula = b_hyp(rp, vinf)
    b_momentum = rp * vp_hyp(rp, vinf) / vinf
    assert b_formula == pytest.approx(b_momentum, rel=1e-9)


def test_speed_in_pericenter_exceeds_v_infinity():
    rp = R_JUPITER + 200e3
    assert vp_hyp(rp, 5643.3) > 5643.3


# --- треугольник скоростей и уход -------------------------------------------------

def test_v_out_grows_with_turn_angle():
    """Больше поворот — больше выходная скорость (при антипараллельном входе)."""
    speeds = [math.hypot(*post_flyby(R_JUPITER + h, 5643.3, +1, 13_056.7)[1])
              for h in (1_000_000e3, 200_000e3, 20_000e3, 200e3)]
    assert speeds == sorted(speeds), "с ростом высоты поворот меньше и скорость ниже"


def test_escape_threshold_is_solar_parabolic_speed():
    """Порог ухода на орбите Юпитера — вторая космическая Солнца."""
    assert v_esc(A_JUPITER, 1.32712440018e20) == pytest.approx(18_464.9, abs=1.0)


def test_circular_speed_relation():
    """v_круг = √(μ/r), v_ухода = √2 v_круг."""
    v = v_circ(R_EARTH + 100e3, MU_EARTH)
    assert v == pytest.approx(7848.4, abs=1.0)
    assert v_esc(R_EARTH + 100e3, MU_EARTH) == pytest.approx(math.sqrt(2) * v, rel=1e-12)


# --- сверка с «Вояджером-2» (табличные числа NASA) --------------------------------

def test_voyager2_hyperbola():
    """Подстановка параметров пролёта 09.07.1979 даёт e = 1.329 и δ = 97.59°."""
    v = VOYAGER2
    rp, vinf, mu = v["r_p"] * 1e3, v["v_inf"] * 1e3, v["mu_jup"] * 1e9
    assert e_hyp(rp, vinf, mu) == pytest.approx(1.3291, abs=1e-3)
    assert math.degrees(delta_hyp(rp, vinf, mu)) == pytest.approx(97.59, abs=0.01)


def test_voyager2_entry_angle_and_output_speed(mission):
    """Угол входа 131.33°, а треугольник скоростей даёт 19.83 против 20.03 км/с."""
    cmp = mission.summary["comparison"]
    assert cmp["differs"]["fact_entry_angle_deg"] == pytest.approx(131.33, abs=0.01)
    assert cmp["shared"]["v_out_model_km_s"] == pytest.approx(19.83, abs=0.01)
    err = abs(cmp["shared"]["v_out_model_km_s"] - V_OUT_NASA) / V_OUT_NASA
    assert err < 0.011, "погрешность модели по выходной скорости хуже 1.1 %"


V_OUT_NASA = 20.03


# --- обратная задача ---------------------------------------------------------------

def test_reverse_problem_is_consistent():
    """Дуга с энергией «Вояджера-2» приходит на орбиту Юпитера с заданной скоростью."""
    v_arr = 9860.0
    tr = transfer_with_arrival(None, v_arr)
    assert tr.a_t > 0.5 * (A_EARTH + A_JUPITER), "дуга энергичнее гомановской"
    # скорость в точке встречи воспроизводится из элементов орбиты
    v_here = math.sqrt(2 * 1.32712440018e20 * (1.0 / A_JUPITER - 0.5 / tr.a_t))
    assert v_here == pytest.approx(v_arr, rel=1e-9)
    assert tr.tof < 997.7 * 86_400, "более энергичная дуга приходит быстрее"


def test_reverse_problem_costs_more_at_launch(mission):
    """За скорость в пути платят на старте: 6656 против 6312 м/с."""
    cmp = mission.summary["comparison"]["reverse"]
    assert cmp["voyager_arc"]["dv_tmi_m_s"] > cmp["model_arc"]["dv_tmi_m_s"]
    assert cmp["voyager_arc"]["dv_tmi_m_s"] == pytest.approx(6656.0, abs=1.0)


# --- эффект Оберта и массы ---------------------------------------------------------

def test_oberth_impulse_closes_escape_gap(mission):
    """Импульс 4.77 м/с даёт ровно тот прирост v∞, которого не хватало."""
    flyby = mission.flyby
    assert flyby.oberth_dv == pytest.approx(4.771, abs=0.01)
    assert flyby.v_escape - flyby.v_out_low == pytest.approx(43.6, abs=0.5), \
        "без импульса до порога ухода не хватает ~44 м/с"
    # Результат импульса берём из модели: она учитывает, что импульс меняет и δ.
    # Прямой пересчёт через формулу δ(v∞') даёт точное равенство порогу, потому
    # что сам v∞' найден как корень уравнения v_вых(v∞') = v_esc.
    assert flyby.vinf_after_oberth > mission.transfer.v_inf_j
    _, v_out = post_flyby(R_JUPITER + 200e3, flyby.vinf_after_oberth, +1,
                          mission.transfer.v_jup)
    assert math.hypot(*v_out) >= flyby.v_escape - 1e-6, "после импульса порог ухода достигнут"


def test_fuel_budget_closes(mission):
    """Масса по маршруту: старт стека → ТМI → сброс БУП → импульс Оберта."""
    stack = mission.stack
    assert stack["m_stack"] == pytest.approx(8890.2, abs=1.0)
    assert stack["m_probe_wet"] == pytest.approx(1009.5, abs=1.0)
    assert stack["m_fuel_kick"] + stack["m_probe_wet"] + 180.0 == pytest.approx(
        stack["m_stack"], abs=1.0)
    assert mission.ascent.m0 == pytest.approx(303_740, abs=5)


def test_ascent_budget_balances(mission):
    """Сумма по Циолковскому = скорость вывода + потери."""
    a = mission.ascent
    assert a.dv_sum - a.dv_grav - a.dv_drag == pytest.approx(a.v_final, abs=2.0)


# --- воспроизводимость -------------------------------------------------------------

def test_mission_is_deterministic():
    """Два независимых расчёта дают одинаковые ключевые числа."""
    first, second = build_mission(), build_mission()
    assert first.transfer.tof == second.transfer.tof
    assert first.flyby.oberth_dv == second.flyby.oberth_dv
    assert first.stack["m_stack"] == second.stack["m_stack"]


def test_report_numbers_match_files(mission):
    """Числа в summary.json совпадают с расчётом (ловим рассинхронизацию)."""
    import json

    path = os.path.join(ROOT, "out", "summary.json")
    if not os.path.exists(path):
        pytest.skip("out/summary.json ещё не собран: запустите python src/main.py report")
    with open(path, encoding="utf-8") as f:
        saved = json.load(f)
    assert saved["transfer"]["tof"] == pytest.approx(mission.transfer.tof, rel=1e-9)
    # JSON округляет числа до 0.1 кг при записи, поэтому сверяем с точностью 0.1 кг.
    assert saved["comparison"]["cost"]["model_launch_mass_kg"] == pytest.approx(
        mission.ascent.m0, abs=0.11)


if __name__ == "__main__":
    raise SystemExit(pytest.main([os.path.abspath(__file__), "-q"]))
