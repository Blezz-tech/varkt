"""Протокол расчёта: текстовые сводки и JSON-файлы для отчёта.

Здесь собрано всё, что печатается в консоль по команде `report`, и то, что
читают отчёт и презентация. Числа берутся из модели миссии, поэтому сводки
не расходятся с рисунками и роликом.
"""

from __future__ import annotations

import json
import os

from mission.config import DAY, G0, OUT, R_JUPITER, STAGE1, STAGE2
from mission.model import Mission
from mission.physics.design import post_flyby_branch
from mission.physics.flyby import b_hyp, delta_hyp, e_hyp


def _rule(title: str) -> None:
    print("=" * 78)
    print(title)
    print("=" * 78)


def print_transfer(m: Mission) -> None:
    """Раздел 1: расчёт гомановского перелёта."""
    tr = m.transfer
    _rule("1. ГОМАНОВСКИЙ ПЕРЕЛЁТ ЗЕМЛЯ → ЮПИТЕР")
    print(f"  большая полуось a_t        : {tr.a_t/1e9:8.2f} млн км")
    print(f"  время перелёта             : {tr.tof/DAY:8.1f} сут ({tr.tof/DAY/365.25:.2f} г)")
    print(f"  Δv старта с орбиты 100 км  : {tr.dv_tmi:8.1f} м/с")
    print(f"  орбитальная скорость Юпитера: {tr.v_jup:8.1f} м/с")
    print(f"  гелиоцентр. скорость входа : {tr.v_arr:8.1f} м/с")
    print(f"  избыточная скорость v∞     : {tr.v_inf_j:8.1f} м/с")
    print(f"  угол опережения Юпитера     : {tr.phase_deg:8.2f}°")
    print()


def print_flyby(m: Mission) -> None:
    """Раздел 2: пролёт Юпитера, таблица перицентров, Оберт и некомпланарность."""
    tr, fb = m.transfer, m.flyby
    _rule("2. ГРАВИТАЦИОННЫЙ МАНЁВР У ЮПИТЕРА")
    print(f"  {'h_p, км':>9} {'e':>8} {'δ, °':>8} {'b, км':>11} "
          f"{'v_вых, м/с':>11} {'афелий, млн км':>15}")
    for h in (200, 1_000, 5_000, 20_000, 100_000, 500_000, round(fb.h_p_saturn_km)):
        rp = R_JUPITER + h * 1e3
        branch = post_flyby_branch(tr, rp)
        print(f"  {h:9d} {e_hyp(rp, tr.v_inf_j):8.4f} "
              f"{delta_hyp(rp, tr.v_inf_j) * 180 / 3.141592653589793:8.2f} "
              f"{b_hyp(rp, tr.v_inf_j)/1e3:11.0f} {branch['speed']:11.1f} "
              f"{branch['r_apo']/1e9:15.2f}")
    print(f"\n  Условие ухода из Солнечной системы (v_esc = {fb.v_escape:.1f} м/с):")
    print(f"    нужен поворот δ ≥ {fb.need_delta_deg:.2f}°, "
          f"максимум у границы атмосферы δ_max = {fb.delta_max_deg:.2f}°")
    print(f"    эффект Оберта при h_p = 200 км: импульс Δv = {fb.oberth_dv:.1f} м/с "
          f"(v∞: {tr.v_inf_j:.0f} → {fb.vinf_after_oberth:.0f} м/с)")

    cop = m.coplanarity
    print(f"\n  Некомпланарность орбит (i Юпитера = {cop['incl_ecl_deg']:.3f}° к эклиптике):")
    print(f"    встреча в узле:  v∞ {cop['v_inf_planar_m_s']:.1f} → {cop['v_inf_3d_m_s']:.1f} м/с "
          f"(Δ = {cop['d_v_inf_m_s']:+.1f}),  δ_max {cop['delta_planar_deg']:.2f} → "
          f"{cop['delta_3d_deg']:.2f}°")
    print(f"    v_вых {cop['v_out_planar_m_s']:.1f} → {cop['v_out_3d_m_s']:.1f} м/с "
          f"(Δ = {cop['d_v_out_m_s']:+.1f}),  наклонение выходящей асимптоты "
          f"{cop['gamma_out_deg']:.2f}°")
    print(f"    азимутальный угол β ≤ {cop['beta_max_deg']:.2f}°,  Δv Оберта "
          f"{cop['oberth_dv_planar_m_s']:.2f} → {cop['oberth_dv_3d_m_s']:.2f} м/с")
    print(f"    отклонение Юпитера от эклиптики ≤ {cop['node_miss_max_m'] / 1e9:.1f} млн км "
          f"при r_SOI = {cop['soi_m'] / 1e9:.1f} млн км: "
          f"{'поглощается СОИ' if cop['soi_covers_miss'] else 'ВНЕ СОИ!'}")
    print()


def print_verification(m: Mission, rk4: dict) -> None:
    """Раздел 3: проверка модели численным интегрированием и данными «Вояджера-2»."""
    voy = m.voyager2
    _rule("3. ПРОВЕРКА МОДЕЛИ (RK4 + ТАБЛИЧНЫЕ ДАННЫЕ «ВОЯДЖЕРА-2»)")
    print("  Численный расчёт RK4 (шаг 20 с, h_p = 20 000 км):")
    print(f"    δ (RK4 в пределах СОИ) = {rk4['delta_rk4_soi_deg']:.2f}°,  "
          f"δ (формула 2·arcsin(1/e)) = {rk4['delta_formula_deg']:.2f}°")
    print("  Подстановка табличных параметров «Вояджера-2» у Юпитера (NASA, 09.07.1979):")
    print(f"    r_p = {voy['r_p_km']:.0f} км ({voy['rp_over_R']:.2f} R_Ю),  "
          f"v∞ = {voy['v_inf_km_s']:.2f} км/с")
    print(f"    e = {voy['e']:.4f},  расчётный угол поворота δ = {voy['delta_deg']:.2f}°")
    print(f"    выходная гелиоцентрическая скорость: модель {voy['v_out_model_km_s']:.2f} км/с "
          f"vs факт NASA {voy['v_out_nasa_km_s']:.2f} км/с "
          f"(погрешность 2D-модели {voy['rel_err_percent']:.1f} %)")


def print_comparison(m: Mission) -> None:
    """Раздел 3.1: сопоставление с «Вояджером-2» по трём группам условий."""
    cmp = m.summary["comparison"]
    shared, dif, cost, rev = cmp["shared"], cmp["differs"], cmp["cost"], cmp["reverse"]
    _rule("3.1 СОПОСТАВЛЕНИЕ С «ВОЯДЖЕРОМ-2»: ЧТО СОПОСТАВИМО")
    print("  одинаковые условия (те же числа NASA в тех же формулах):")
    print(f"    пролёт: r_p = {shared['rp_km']:.0f} км ({shared['rp_over_R']:.2f} R_Ю), "
          f"v∞ = {shared['v_inf_km_s']:.2f} км/с")
    print(f"    e = {shared['e']:.3f}, δ = {shared['delta_deg']:.2f}°, "
          f"v_вых = {shared['v_out_model_km_s']:.2f} против "
          f"{shared['v_out_nasa_km_s']:.2f} км/с (погрешность {shared['rel_err_percent']:.1f} %)")
    print("  разные условия (схема перелёта):")
    print(f"    время: {dif['model_tof_days']:.1f} против {dif['fact_tof_nasa_days']} сут "
          f"(модель дольше на {100.0 * (1.0 - dif['fact_tof_nasa_days'] / dif['model_tof_days']):.1f} %)")
    print(f"    вход: {dif['model_v_arr_km_s']:.2f} против {dif['fact_v_arr_km_s']:.2f} км/с, "
          f"v∞ {dif['model_v_inf_km_s']:.2f} против {dif['fact_v_inf_km_s']:.2f} км/с")
    print(f"    угол входа φ: 180.0° (антипараллельно) против {dif['fact_entry_angle_deg']:.1f}°")
    print(f"    после пролёта: {dif['model_v_out_passive_km_s']:.2f} против "
          f"{dif['fact_v_out_km_s']:.2f} км/с при пороге ухода {shared['v_escape_km_s']:.2f} км/с")
    print(f"    запас над порогом: {dif['model_margin_km_s']:+.2f} км/с (нужен импульс "
          f"Оберта {dif['model_oberth_dv_m_s']:.2f} м/с) против {dif['fact_margin_km_s']:+.2f} км/с "
          f"(импульс не нужен)")
    print(f"  обратная задача (дуга с той же скоростью входа): "
          f"Δv {rev['model_arc']['dv_tmi_m_s']:.0f} -> {rev['voyager_arc']['dv_tmi_m_s']:.0f} м/с, "
          f"C3 {rev['model_arc']['c3_km2_s2']:.0f} -> {rev['voyager_arc']['c3_km2_s2']:.0f} км²/с², "
          f"время {rev['model_arc']['tof_days']:.0f} -> {rev['voyager_arc']['tof_days']:.0f} сут")
    print("  преимущества и цена схем:")
    print(f"    наша: стартовая масса {cost['model_launch_mass_kg']:.0f} кг, доля нагрузки "
          f"{cost['model_payload_share_percent']:.2f} %, но перелёт дольше и нужен импульс у Юпитера")
    print(f"    «Вояджер-2»: масса {cost['fact_launch_mass_kg']:.0f} кг, доля нагрузки "
          f"{cost['fact_payload_share_percent']:.2f} %, зато перелёт быстрее и уход без топлива")


def print_launch(m: Mission) -> None:
    """Раздел 4: выведение, ступени и бюджет Δv."""
    asc, stack = m.ascent, m.stack
    _rule("4. ВЗЛЁТ РАКЕТЫ И ОТБРАСЫВАНИЕ СТУПЕНЕЙ")
    print(f"  стек аппарата (полезная нагрузка): {stack['m_stack']:.1f} кг")
    print(f"    сухой аппарат {stack['m_dry']:.0f} + манёвровое топливо {stack['m_fuel_man']:.1f} "
          f"+ БУП 180 + топливо БУП {stack['m_fuel_kick']:.1f}")
    print(f"  ракета: С1 (тяга {STAGE1['T']/1e6:.0f} МН, Isp {STAGE1['isp']:.0f} с, "
          f"топливо {STAGE1['m_prop']:,.0f} кг) + С2 (тяга {STAGE2['T']/1e6:.1f} МН, "
          f"Isp {STAGE2['isp']:.0f} с, топливо {STAGE2['m_prop']:,.0f} кг)")
    print(f"  стартовая масса: {asc.m0:,.0f} кг, тяга/вес = "
          f"{STAGE1['T'] / (asc.m0 * G0):.2f}")
    for ev in m.log.events:
        if ev.phase != "выведение" or ev.kind.value in ("liftoff", "ignition"):
            continue
        print(f"    {ev.code:<22} t = {ev.t:6.1f} с, h = {ev.h/1e3:6.1f} км, "
              f"v = {ev.v:6.0f} м/с, γ = {ev.gamma_deg:5.1f}°, m = {ev.m:8,.0f} кг")
    print(f"  выход на орбиту: h = {asc.h_final/1e3:.1f} км, v = {asc.v_final:.0f} м/с "
          f"(круговая {asc.v_circ_final:.0f} м/с, Δ = {asc.v_final - asc.v_circ_final:+.1f}), "
          f"γ = {asc.gamma_final_deg:.1f}°")
    print(f"  бюджет Δv: С1 {asc.stage_dv[0]:.0f} + С2 {asc.stage_dv[1]:.0f} "
          f"= {asc.dv_sum:.0f} м/с")
    print(f"    = v_итог {asc.v_final:.0f} + потери на гравитацию {asc.dv_grav:.0f} "
          f"+ потери на сопротивление {asc.dv_drag:.0f} "
          f"(замыкание {asc.v_final + asc.dv_grav + asc.dv_drag - asc.dv_sum:+.1f} м/с)")


def print_balance(m: Mission) -> None:
    """Раздел 5: расход топлива по этапам полёта."""
    stack, tr = m.stack, m.transfer
    _rule("5. ТОПЛИВНЫЙ БАЛАНС АППАРАТА ПО МЕРЕ ПОЛЁТА")
    print(f"  орбита ожидания:      {stack['m_stack']:.1f} кг (сухой + манёвр + БУП)")
    print(f"  импульс ТМI (Δv {tr.dv_tmi:.1f} м/с, {stack['t_tmi']:.0f} с): "
          f"−{stack['m_fuel_kick']:.1f} кг топлива БУП → {stack['m_after_tmi']:.1f} кг")
    print(f"  сброс БУП:            −180 кг → {stack['m_probe_wet']:.1f} кг")
    print(f"  планирование {tr.tof/DAY:.1f} сут: масса постоянна "
          f"(в связном полёте топливо не расходуется)")
    print(f"  Оберт у Юпитера (Δv {m.flyby.oberth_dv:.2f} м/с): "
          f"−{stack['m_burn_obert']:.2f} кг манёврового топлива → {stack['m_after_obert']:.2f} кг")
    print(f"  резерв на коррекции: {stack['m_fuel_man'] - stack['m_burn_obert']:.2f} кг "
          f"(Δv до 25 м/с)")
    print()
    print()


def print_log(m: Mission) -> None:
    """Раздел 6: журнал полёта от контроллера."""
    _rule("6. ЖУРНАЛ ПОЛЁТА (ПОЛЁТНЫЙ КОНТРОЛЛЕР)")
    for ev in m.log.events:
        print(f"  t = {ev.t:12.1f} с ({ev.t / DAY:8.3f} сут)  {ev.phase:<9} {ev.label}"
              + (f" — {ev.note}" if ev.note else ""))


def _ascent_rows(log) -> list[dict]:
    """События выведения в прежнем составе сводки: взлёт, сгорания, отрыв ступени."""
    return [ev.as_row(with_kind=False) for ev in log.events
            if ev.phase == "выведение"
            and ev.kind.value in ("liftoff", "cutoff", "separation")]


def _write_json(name: str, data: dict, out: str = OUT) -> str:
    path = os.path.join(out, name)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    return path


def dump_summary(m: Mission, rk4: dict, out: str = OUT) -> str:
    """Сводка перелёта и пролёта вместе с проверкой RK4: summary.json."""
    summary = dict(m.summary)
    summary["rk4_check"] = rk4
    return _write_json("summary.json", summary, out)


def dump_launch(m: Mission, out: str = OUT) -> str:
    """Сводка по выведению и массам: launch.json."""
    asc = m.ascent
    launch = dict(
        rocket=dict(stage1=STAGE1, stage2=STAGE2, h_tip=m.controller.pitch.h_tip,
                    h_pitch=m.controller.pitch.h_pitch, cd_a=0.8,
                    gamma_program=m.controller.pitch.describe()),
        ascent=dict(
            m0=asc.m0, events=_ascent_rows(m.log),
            stage_dv=asc.stage_dv, dv_grav=asc.dv_grav,
            dv_drag=asc.dv_drag, dv_sum=asc.dv_sum, t_final=asc.t_final,
            h_final=asc.h_final, v_final=asc.v_final,
            gamma_final_deg=asc.gamma_final_deg, x_final=asc.x_final,
            m_final=asc.m_final, v_circ_final=asc.v_circ_final,
        ),
        spacecraft=m.stack,
        flight_log=[e.as_row() for e in m.log.events],
        mission=dict(
            tmi_dv_m_s=m.transfer.dv_tmi, oberth_dv_m_s=m.flyby.oberth_dv,
            tof_days=m.transfer.tof / DAY,
            timeline=dict(
                points=m.mass.points, t_tmi_start=m.mass.t_tmi_start,
                t_tmi_end=m.mass.t_tmi_end, t_sep=m.mass.t_sep,
                t_flyby=m.mass.t_flyby, t_obert_end=m.mass.t_obert_end,
                t_end=m.mass.t_end,
            ),
        ),
    )
    return _write_json("launch.json", launch, out)


def write_checks(mission: Mission, rk4: dict, out: str = OUT) -> str:
    """Сводка проверок по формулам: RK4, «Вояджер-2», некомпланарность, фазы."""
    data = dict(rk4=rk4, voyager2=mission.voyager2, coplanarity=mission.coplanarity,
                flight_log=[e.as_row() for e in mission.log.events],
                phases=[dict(key=p.key, title=p.title, t_start=p.t_start, t_end=p.t_end)
                        for p in mission.timeline.phases])
    return _write_json("checks.json", data, out)


def build_report(m: Mission) -> dict:
    """Собрать рисунки, напечатать сводки и сохранить JSON. Возвращает проверку RK4."""
    from mission.view.figures import build_all_figures

    rk4 = build_all_figures(m)
    print_transfer(m)
    print_flyby(m)
    print_verification(m, rk4)
    print_comparison(m)
    print_launch(m)
    print_balance(m)
    print_log(m)
    dump_summary(m, rk4)
    dump_launch(m)
    write_checks(m, rk4)
    print(f"\nРезультаты и рисунки сохранены в: {OUT}")
    return rk4


__all__ = ["build_report", "dump_launch", "dump_summary", "write_checks"]
