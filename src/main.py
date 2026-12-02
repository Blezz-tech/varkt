"""Единая программа расчёта и показа миссии «Земля — Юпитер».

Подкоманды:
  report   — рисунки 1–7, summary.json, launch.json и текстовые сводки;
  video    — ролик полёта out/mission.mp4;
  live     — окно полёта в реальном времени (matplotlib или браузер);
  all      — всё сразу (поведение по умолчанию).

Модули расчёта и отображения лежат в `src/modules/` (пакет `mission`).
Запуск:  python3 src/main.py [report|video|live|all] [опции]
"""

from __future__ import annotations

import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "modules"))

from mission.config import DAY, G0, OUT, R_JUPITER, STAGE1, STAGE2  # noqa: E402
from mission.model import Mission, build_mission  # noqa: E402


def _rule(title: str) -> None:
    print("=" * 78)
    print(title)
    print("=" * 78)


def print_transfer(m: Mission) -> None:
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
    tr, fb = m.transfer, m.flyby
    _rule("2. ГРАВИТАЦИОННЫЙ МАНЁВР У ЮПИТЕРА")
    print(f"  {'h_p, км':>9} {'e':>8} {'δ, °':>8} {'b, км':>11} {'v_вых, м/с':>11} {'афелий, млн км':>15}")
    from mission.physics.design import post_flyby_branch
    for h in (200, 1_000, 5_000, 20_000, 100_000, 500_000, round(fb.h_p_saturn_km)):
        from mission.physics.flyby import b_hyp, delta_hyp, e_hyp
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


def print_launch(m: Mission) -> None:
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
    _rule("6. ЖУРНАЛ ПОЛЁТА (ПОЛЁТНЫЙ КОНТРОЛЛЕР)")
    for ev in m.log.events:
        stamp = ev.t / DAY
        print(f"  t = {ev.t:12.1f} с ({stamp:8.3f} сут)  {ev.phase:<9} {ev.label}"
              + (f" — {ev.note}" if ev.note else ""))


def _ascent_rows(log) -> list[dict]:
    """События участка выведения в том же составе, что в прежних сводках:
    взлёт, сгорание ступени, отрыв ступени, сгорание второй ступени."""
    rows = []
    for ev in log.events:
        if ev.phase != "выведение":
            continue
        if ev.kind.value in ("liftoff", "cutoff") or ev.kind.value == "separation":
            rows.append(ev.as_row(with_kind=False))
    return rows


def dump_summary(m: Mission, rk4: dict) -> None:
    """Сводка расчёта перелёта и пролёта: summary.json."""
    summary = dict(m.summary)
    summary["rk4_check"] = rk4
    with open(os.path.join(OUT, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)


def dump_artifacts(m: Mission, rk4: dict) -> None:
    """Сводки summary.json и launch.json в том же составе, что читает отчёт."""
    dump_summary(m, rk4)
    dump_launch(m)


def dump_launch(m: Mission) -> None:
    """Сводка по выведению и массам: launch.json (без перезаписи summary.json)."""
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
    with open(os.path.join(OUT, "launch.json"), "w", encoding="utf-8") as f:
        json.dump(launch, f, ensure_ascii=False, indent=2)


def write_checks(mission: Mission, rk4: dict, out: str = OUT) -> str:
    """Отдельная сводка проверок по формулам: RK4 и подстановка «Вояджера-2»."""
    path = os.path.join(out, "checks.json")
    data = dict(rk4=rk4, voyager2=mission.voyager2, coplanarity=mission.coplanarity,
                flight_log=[e.as_row() for e in mission.log.events],
                phases=[dict(key=p.key, title=p.title, t_start=p.t_start, t_end=p.t_end)
                        for p in mission.timeline.phases])
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    return path


def cmd_report(m: Mission) -> None:
    """Рисунки, сводки и текстовый протокол расчёта."""
    from mission.view.figures import build_all_figures

    rk4 = build_all_figures(m)
    print_transfer(m)
    print_flyby(m)
    print_verification(m, rk4)
    print_launch(m)
    print_balance(m)
    print_log(m)
    dump_artifacts(m, rk4)
    write_checks(m, rk4)
    print(f"\nРезультаты и рисунки сохранены в: {OUT}")


def cmd_video(m: Mission, args) -> bool:
    """Собрать ролик; False, если в окружении нет кодировщика ffmpeg."""
    from mission.view.video import render_video

    try:
        render_video(m, args.out, fps=args.fps, seconds=args.seconds)
    except RuntimeError as e:
        print(f"Видео пропущено: {e}")
        return False
    return True


def cmd_live(m: Mission, args) -> None:
    if args.browser:
        from mission.view.live import serve
        serve(m, host=args.host, port=args.port)
    else:
        from mission.view.live import run_window
        run_window(m, speed=args.speed)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Миссия Земля — Юпитер: расчёт и показ полёта")
    ap.add_argument("command", nargs="?", default="all",
                    choices=["report", "video", "live", "all"],
                    help="что выполнить (по умолчанию all)")
    ap.add_argument("--out", default=os.path.join(OUT, "mission.mp4"),
                    help="путь к видео")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--seconds", type=int, default=22)
    ap.add_argument("--speed", type=float, default=1.0,
                    help="ускорение времени в живом окне (1 — модельное)")
    ap.add_argument("--browser", action="store_true",
                    help="живое окно в браузере вместо окна matplotlib")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--cache", default=os.path.join(OUT, "mission.json"),
                    help="файл с рассчитанной миссией для живого окна")
    return ap


def load_or_build(cache: str) -> Mission:
    """Миссия из кэша (если он свежий) или полный пересчёт."""
    from mission.serialize import load_mission, save_mission
    if os.path.exists(cache):
        try:
            return load_mission(cache)
        except Exception:  # noqa: BLE001 — повреждённый кэш просто пересчитываем
            pass
    mission = build_mission()
    try:
        save_mission(mission, cache)
    except Exception:  # noqa: BLE001 — кэш не обязателен для работы
        pass
    return mission


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "all":
        mission = build_mission()
        cmd_report(mission)
        got_video = cmd_video(mission, args)
        print(f"\nГотово: рисунки и сводки в {OUT}"
              + (f", видео {args.out}" if got_video else " (без видео)"))
        return 0
    if args.command == "video":
        return 0 if cmd_video(load_or_build(args.cache), args) else 1
    if args.command == "live":
        cmd_live(load_or_build(args.cache), args)
        return 0
    cmd_report(build_mission())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
