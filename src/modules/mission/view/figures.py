"""Рисунки отчёта: схема миссии, карта проектирования, верификация, Оберт, «Вояджер-2»."""

from __future__ import annotations

import math
import os

import numpy as np

from mission.config import (
    A_EARTH, A_JUPITER, A_SATURN, ATM_JUPITER, E_SATURN, MU_SUN,
    OUT, R_JUPITER, VOYAGER2,
)
from mission.physics.design import apo_vs_pericenter, delta_vs_rp, oberth_vs_pericenter, post_flyby_branch
from mission.physics.flyby import delta_hyp, oberth_dv, post_flyby
from mission.physics.orbital import v_esc
from mission.physics.verification import analytic_hyperbola, delta_control_points, rk4_profile
from mission.physics.compare import v_out_triangle
from mission.view import theme as th
from mission.view.theme import (
    C_BLUE, C_GRAY, C_GREEN, C_LIGHT_BLUE, C_ORANGE, C_PURPLE, C_RED, C_SOFT_BG,
    C_SOFT_EDGE, C_YELLOW,
)

import matplotlib.pyplot as plt


def _circle(r: float, n: int = 600):
    th_axis = np.linspace(0, 2 * np.pi, n)
    return r * np.cos(th_axis), r * np.sin(th_axis)


def _ellipse(a: float, e: float, omega: float = 0.0, n: int = 1200):
    th_axis = np.linspace(0, 2 * np.pi, n)
    b = a * math.sqrt(max(1.0 - e * e, 1e-12))
    x, y = a * np.cos(th_axis) - a * e, b * np.sin(th_axis)
    c, s = math.cos(omega), math.sin(omega)
    return c * x - s * y, s * x + c * y


def fig_trajectory(mission, path: str) -> None:
    """Рисунок 1: схема миссии в плоскости эклиптики."""
    tr = mission.transfer
    fig, ax = plt.subplots(figsize=(7.6, 7.2))
    ax.set_aspect("equal")
    for r, c, lab in ((A_EARTH, C_LIGHT_BLUE, "орбита Земли"),
                      (A_JUPITER, C_GREEN, "орбита Юпитера")):
        x, y = _circle(r)
        ax.plot(x / 1e9, y / 1e9, color=c, lw=1.2, label=lab)
    x, y = _ellipse(A_SATURN, E_SATURN, math.radians(260))
    ax.plot(x / 1e9, y / 1e9, color=C_GRAY, lw=1.1, ls="--", label="орбита Сатурна")

    th_axis = np.linspace(0, math.pi, 800)
    e_tr = (A_JUPITER - A_EARTH) / (A_JUPITER + A_EARTH)
    r_tr = tr.a_t * (1.0 - e_tr ** 2) / (1.0 + e_tr * np.cos(th_axis))
    ax.plot(r_tr * np.cos(th_axis) / 1e9, r_tr * np.sin(th_axis) / 1e9,
            color=C_RED, lw=2.3, label="межпланетный перелёт Земля → Юпитер")

    branch_low = post_flyby_branch(tr, mission.flyby.rp_low)
    branch_sat = post_flyby_branch(tr, mission.flyby.rp_saturn)
    for branch, color, lab in (
        (branch_low, C_ORANGE,
         f"после пролёта h_p = 200 км (афелий {th.thousands(branch_low['r_apo'] / 1e9)} млн км)"),
        (branch_sat, C_PURPLE,
         f"после пролёта h_p = {th.thousands(mission.flyby.h_p_saturn_km)} км (к афелию Сатурна)"),
    ):
        ax.plot(branch["x"] / 1e9, branch["y"] / 1e9, color=color, lw=1.9, label=lab)

    ax.plot(0, 0, "o", ms=14, color=C_YELLOW, label="Солнце")
    ax.plot(-A_JUPITER / 1e9, 0, "o", ms=9, color=C_GREEN, label="точка встречи с Юпитером")
    ax.plot(A_EARTH / 1e9, 0, "o", ms=7, color="#4285f4", label="старт с Земли")
    ax.set_xlim(-1620, 1720)
    ax.set_ylim(-1660, 1660)
    ax.set_xlabel("x, млн км")
    ax.set_ylabel("y, млн км")
    ax.set_title("Схема миссии (2D): перелёт Земля → Юпитер,\nгравитационный пролёт и послепролётные орбиты")
    ax.legend(loc="upper right", fontsize=7.6)
    fig.savefig(path)
    plt.close(fig)


def fig_design_map(mission, path: str, hs=np.linspace(200, 2e6, 900)) -> None:
    """Рисунок 2: афелий после пролёта и импульс Оберта в зависимости от h_p."""
    tr = mission.transfer
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.8))

    ax = axes[0]
    apo = apo_vs_pericenter(tr, hs)
    ax.plot(hs, apo / 1e9, color=C_BLUE, lw=2)
    ax.fill_between(hs, 0, apo / 1e9, color=C_BLUE, alpha=0.10)
    ax.axhline(A_SATURN / 1e9, color=C_PURPLE, ls="--", lw=1.5, label="большая полуось Сатурна")
    ax.axhline(A_SATURN * (1.0 + E_SATURN) / 1e9, color=C_GREEN, ls="--", lw=1.5,
               label=f"афелий Сатурна ({th.thousands(A_SATURN * (1.0 + E_SATURN) / 1e9)} млн км)")
    ax.set_yscale("log")
    ax.set_xscale("log")
    ax.set_xlim(150, 3e6)
    ax.set_xticks([200, 1000, 10_000, 100_000, 1_000_000])
    ax.set_xticklabels(["200", "1k", "10k", "100k", "1M"])
    ax.set_xlabel("высота перицентра пролёта h_p, км")
    ax.set_ylabel("афелий орбиты после пролёта, млн км")
    ax.set_title("Афелий после пролёта:\nзависимость от высоты перицентра")
    ax.legend(fontsize=8, loc="upper right")

    ax = axes[1]
    need_esc = oberth_vs_pericenter(tr, hs)
    ax.plot(hs, need_esc, color=C_ORANGE, lw=2)
    ax.fill_between(hs, 0, need_esc, color=C_ORANGE, alpha=0.12)
    ax.axvspan(0, ATM_JUPITER / 1000, color=C_YELLOW, alpha=0.35)
    ax.text(ATM_JUPITER / 1000 * 1.15, float(np.max(need_esc)) * 0.55,
            "атмосфера\nЮпитера", fontsize=8, color="#b06000")
    ax.set_xscale("log")
    ax.set_xlim(150, 3e6)
    ax.set_xticks([200, 1000, 10_000, 100_000, 1_000_000])
    ax.set_xticklabels(["200", "1k", "10k", "100k", "1M"])
    ax.set_xlabel("высота перицентра пролёта h_p, км")
    ax.set_ylabel("импульс Δv в перицентре для ухода из системы, м/с")
    ax.set_title("Импульс Оберта для ухода из системы:\nзависимость от высоты перицентра")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_verify(mission, path: str, h_p_km: float = 20_000.0) -> tuple[float, float]:
    """Рисунок 3: совпадение RK4 с формулой коники и контрольные точки δ(h_p)."""
    tr = mission.transfer
    rp = R_JUPITER + h_p_km * 1000.0
    profile = rk4_profile(tr, rp, dt=20.0)
    traj_rk4 = profile["traj"]
    nu, rr = analytic_hyperbola(rp, tr.v_inf_j, profile["r_limit"])

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
    ax = axes[0]
    ax.plot(traj_rk4[:, 0] / 1e3, traj_rk4[:, 1] / 1e3, lw=2.0, color=C_BLUE,
            label="численно (метод RK4, шаг 20 с)")
    ax.plot(rr * np.cos(nu) / 1e3, rr * np.sin(nu) / 1e3, "--", lw=1.4, color=C_RED,
            label="формула коники r(ν) = p / (1 + e cos ν)")
    ax.plot(0, 0, "o", ms=13, color=C_GREEN, label="Юпитер")
    ax.set_aspect("equal", adjustable="box")
    ax.ticklabel_format(style="sci", scilimits=(-3, 3), axis="both")
    ax.set_xlabel("x, км")
    ax.set_ylabel("y, км")
    ax.set_title("Гипербола пролёта Юпитера (h_p = 20 000 км):\n"
                 "совпадение численного расчёта RK4 и формулы коники")
    ax.legend(fontsize=8, loc="lower left")

    ax = axes[1]
    hs = np.linspace(ATM_JUPITER, 40 * R_JUPITER, 400)
    ax.plot(hs / 1000, [math.degrees(delta_hyp(R_JUPITER + h, tr.v_inf_j)) for h in hs],
            color=C_BLUE, lw=1.9, label="формула δ = 2·arcsin(1/e)")
    pts = delta_control_points(tr, (200e3, 5_000e3, 20_000e3, 100_000e3))
    for i, (h_km, d_num) in enumerate(pts):
        ax.plot(h_km, d_num, "o", color=C_RED, ms=7,
                label="точки численного расчёта RK4" if i == 0 else None)
    ax.set_xscale("log")
    ax.set_xlabel("высота перицентра h_p, км")
    ax.set_ylabel("угол поворота δ, °")
    ax.set_title("Угол поворота вектора скорости δ(h_p):\n"
                 "аналитическая кривая и контрольные точки RK4")
    ax.legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return profile["delta_rk4_deg"], profile["delta_formula_deg"]


def fig_oberth(mission, path: str) -> None:
    """Рисунок 4: треугольник скоростей и импульс Оберта в перицентре."""
    tr = mission.transfer
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))

    ax = axes[0]
    dlt = np.linspace(0, 180, 600)
    v_out = np.sqrt(tr.v_jup ** 2 + tr.v_inf_j ** 2
                    - 2.0 * tr.v_jup * tr.v_inf_j * np.cos(np.radians(dlt)))
    ax.plot(dlt, v_out, color=C_BLUE, lw=2, label="|v_вых| после пролёта")
    v_esc_h = v_esc(A_JUPITER, MU_SUN)
    ax.axhline(v_esc_h, color=C_PURPLE, ls="--", lw=1.6,
               label=f"вторая космическая Солнца ({v_esc_h:.0f} м/с)")
    ax.axhline(tr.v_jup, color=C_GRAY, ls=":", lw=1.2,
               label=f"скорость Юпитера ({tr.v_jup:.0f} м/с)")
    for h in (200, 5000, 50_000):
        d = math.degrees(delta_hyp(R_JUPITER + h * 1e3, tr.v_inf_j))
        vv = float(np.linalg.norm(post_flyby(R_JUPITER + h * 1e3, tr.v_inf_j, +1, tr.v_jup)[1]))
        ax.plot(d, vv, "o", ms=8, label=f"h_p = {th.thousands(h)} км")
    ax.set_xlabel("угол поворота δ, °")
    ax.set_ylabel("гелиоцентрическая скорость после пролёта, м/с")
    ax.set_title("«Треугольник скоростей» гравитационного манёвра:\n"
                 "модуль v∞ неизменен, поворачивается только вектор")
    ax.legend(fontsize=8, loc="lower right")

    ax = axes[1]
    hs2 = np.linspace(200, 40_000, 300)
    dvs = [oberth_dv(R_JUPITER + h * 1e3, tr.v_inf_j, tr.v_jup)[1] for h in hs2]
    ax.plot(hs2, dvs, color=C_BLUE, lw=2)
    ax.fill_between(hs2, dvs, color=C_BLUE, alpha=0.12)
    ax.axvline(ATM_JUPITER / 1000, color=C_YELLOW, lw=4, alpha=0.5)
    ax.text(ATM_JUPITER / 1000 * 1.3, float(np.max(dvs)) * 0.55,
            "граница атмосферы\n(200 км)", fontsize=8, color="#b06000")
    ax.set_xlabel("высота перицентра h_p, км")
    ax.set_ylabel("импульс Δv для ухода из системы, м/с")
    ax.set_title(f"Эффект Оберта: импульс в перицентре\n"
                 f"({dvs[0]:.1f} м/с при h_p = 200 км) для достижения скорости ухода")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_scaling(mission, path: str) -> None:
    """Рисунок 5: кривая δ и сопоставление с фактическим пролётом «Вояджера-2»."""
    tr, voy = mission.transfer, mission.voyager2
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.6))

    ax = axes[0]
    rr = np.linspace(1.05, 12, 500)
    ax.plot(rr, delta_vs_rp(tr, rr), lw=2, color=C_BLUE,
            label=f"межпланетный перелёт: Юпитер, v∞ = {tr.v_inf_j:.0f} м/с")
    ax.plot(rr, [math.degrees(delta_hyp(r * VOYAGER2["R_jup"], VOYAGER2["v_inf"],
                                        VOYAGER2["mu_jup"])) for r in rr],
            lw=2, color=C_RED,
            label=f"пролёт «Вояджера-2»: Юпитер, v∞ = {VOYAGER2['v_inf']:.2f} км/с")
    ax.plot(voy["rp_over_R"], voy["delta_deg"], "*", ms=15, color=C_RED,
            label=f"точка пролёта «Вояджера-2» (10.1 R_Ю, δ = {voy['delta_deg']:.1f}°)")
    ax.set_xlabel("безразмерный перицентр r_p / R_планеты")
    ax.set_ylabel("угол поворота δ, °")
    ax.set_ylim(60, 185)
    ax.set_title("Кривая δ = 2·arcsin(1/e):\nмодель и пролёт «Вояджера-2»")
    ax.legend(fontsize=8, loc="lower left")

    ax = axes[1]
    names = ["До пролёта\n(NASA)", "После пролёта\n(расчёт модели)", "После пролёта\n(факт NASA)"]
    vals = [voy["v_in_km_s"], voy["v_out_model_km_s"], voy["v_out_nasa_km_s"]]
    bars = ax.bar(names, vals, color=[C_LIGHT_BLUE, C_BLUE, C_GREEN], alpha=0.9, width=0.52)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.4, f"{v:.2f} км/с", ha="center", fontsize=9.5)
    ax.set_ylabel("гелиоцентрическая скорость, км/с")
    ax.set_ylim(0, 26)
    ax.set_title("Проверка по миссии «Вояджер-2» у Юпитера (09.07.1979):\n"
                 "выходная скорость по нашей 2D-модели и по факту NASA")
    ax.text(0.03, 0.94,
            f"Расчёт 2D-модели: {voy['v_out_model_km_s']:.2f} км/с\n"
            f"Факт NASA: {voy['v_out_nasa_km_s']:.2f} км/с (погрешность {voy['rel_err_percent']:.1f} %)",
            transform=ax.transAxes, va="top", fontsize=8.8,
            bbox=dict(boxstyle="round", fc=C_SOFT_BG, ec=C_SOFT_EDGE))
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_launch(mission, path: str) -> None:
    """Рисунок 6: профиль восхождения и масса/скорость с событиями отрыва."""
    asc = mission.ascent
    tr = np.array([[p["t"], p["h"] / 1e3, p["v"], p["m"]] for p in asc.track])
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.4))

    ax1.plot(tr[:, 1], tr[:, 2], color="tab:blue", lw=1.6, label="траектория")
    for ev in mission.log.events:
        if ev.kind.value == "liftoff":
            ax1.plot([ev.h / 1e3], [ev.v], "o", color="tab:green", ms=7, zorder=5)
        elif ev.code.startswith("cutoff"):
            ax1.plot([ev.h / 1e3], [ev.v], "s", color="tab:red", ms=7, zorder=5)
            # подпись выгорания сдвигаем влево, чтобы она не уходила за ось
            ax1.annotate(ev.code.replace("cutoff ", "сгорание "), (ev.h / 1e3, ev.v),
                         textcoords="offset points", xytext=(-10, -16), fontsize=9,
                         ha="right", va="top")
        elif "отрыв" in ev.code:
            ax1.plot([ev.h / 1e3], [ev.v], "^", color="tab:orange", ms=9, zorder=5)
            ax1.annotate("отрыв\nступени 1", (ev.h / 1e3, ev.v),
                         textcoords="offset points", xytext=(8, 6), fontsize=9)
    ax1.axhline(asc.v_circ_final, ls="--", c="gray", lw=1, label="скорость орбиты 100 км")
    ax1.set_xlabel("высота h, км")
    ax1.set_ylabel("скорость v, м/с")
    ax1.set_title("Профиль восхождения")
    ax1.legend(fontsize=9, loc="lower right")

    t = tr[:, 0]
    ax2.plot(t, tr[:, 3] / 1e3, color="tab:purple", lw=1.6, label="масса, т")
    ax2.set_xlabel("время t, с")
    ax2.set_ylabel("масса, т", color="tab:purple")
    ax2.tick_params(axis="y", labelcolor="tab:purple")
    ax2b = ax2.twinx()
    ax2b.plot(t, tr[:, 2], color="tab:blue", lw=1.2, alpha=0.75, label="скорость, м/с")
    ax2b.set_ylabel("скорость, м/с", color="tab:blue")
    ax2b.tick_params(axis="y", labelcolor="tab:blue")
    for ev in mission.log.events:
        if "отрыв" in ev.code:
            ax2.axvline(ev.t, ls=":", c="tab:orange", lw=1.2)
            ax2.annotate("отрыв ступени 1", (ev.t, ev.m / 1e3),
                         textcoords="offset points", xytext=(6, 14),
                         fontsize=9, color="tab:orange")
        if ev.code.startswith("cutoff"):
            ax2.axvline(ev.t, ls=":", c="tab:red", lw=1.0)
    ax2.set_title("Масса и скорость при взлёте")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_mass(mission, path: str) -> None:
    """Рисунок 7: топливный баланс аппарата по фазам полёта."""
    tl, stack = mission.mass, mission.stack
    tof_days = mission.transfer.tof / 86400.0
    pts = tl.points
    ts = [p["t"] for p in pts]
    ms = [p["m"] for p in pts]
    fig, ax = plt.subplots(figsize=(10, 4.6))
    ax.plot(ts, ms, drawstyle="steps-post", color="tab:blue", lw=1.8)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("время от выхода на орбиту, с (логарифмическая шкала)")
    ax.set_ylabel("масса аппарата, кг")
    ax.set_title("Топливный баланс аппарата по мере полёта")

    marks = [
        (tl.t_tmi_start, stack["m_stack"], "ТМI", (14, -6), "left"),
        (tl.t_sep, stack["m_probe_wet"], "сброс БУП", (14, 8), "left"),
        (tl.t_flyby, stack["m_probe_wet"], "Оберт", (-8, 16), "right"),
        (tl.t_end, stack["m_after_obert"], "уход", (-8, 16), "right"),
    ]
    for tt, mm, lab, off, ha in marks:
        ax.plot([tt], [mm], "o", color="tab:red", ms=6, zorder=5)
        ax.annotate(lab, (tt, mm), textcoords="offset points", xytext=off,
                    fontsize=9, ha=ha, color="tab:red")
    budget = (
        f"Фаза (масса аппарата):\n"
        f"орбита ожидания — {stack['m_stack']:.1f} кг\n"
        f"ТМI Δv {mission.transfer.dv_tmi:.0f} м/с ({stack['t_tmi']:.0f} с): −{stack['m_fuel_kick']:.1f} кг "
        f"топлива БУП → {stack['m_after_tmi']:.1f} кг\n"
        f"сброс БУП: −180 кг → {stack['m_probe_wet']:.1f} кг\n"
        f"планирование {tof_days:.1f} сут: масса постоянна (расхода нет)\n"
        f"Оберт Δv 4.8 м/с: −{stack['m_burn_obert']:.2f} кг → {stack['m_after_obert']:.2f} кг "
        f"(резерв {stack['m_fuel_man'] - stack['m_burn_obert']:.1f} кг)"
    )
    ax.text(0.34, 0.72, budget, transform=ax.transAxes, fontsize=9,
            va="top", ha="left",
            bbox=dict(boxstyle="round,pad=0.5", fc="lightyellow", ec="gray", alpha=0.95))
    ax.set_ylim(700.0, 13_000.0)
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def build_all_figures(mission, out_dir: str = OUT) -> dict:
    """Собрать рисунки 1–8 и вернуть численные результаты проверки RK4."""
    th.apply_style()
    os.makedirs(out_dir, exist_ok=True)
    fig_trajectory(mission, os.path.join(out_dir, "fig1_trajectory.png"))
    fig_design_map(mission, os.path.join(out_dir, "fig2_design_map.png"))
    d_rk4, d_formula = fig_verify(mission, os.path.join(out_dir, "fig3_verification.png"))
    fig_oberth(mission, os.path.join(out_dir, "fig4_oberth.png"))
    fig_scaling(mission, os.path.join(out_dir, "fig5_scaling.png"))
    fig_launch(mission, os.path.join(out_dir, "fig6_launch.png"))
    fig_mass(mission, os.path.join(out_dir, "fig7_mass.png"))
    fig_compare(mission, os.path.join(out_dir, "fig8_comparison.png"))
    return dict(delta_rk4_soi_deg=d_rk4, delta_formula_deg=d_formula)


def _arc_points(a_t: float, e: float, n: int = 600):
    """Точки дуги от перигелия Земли до афелия Юпитера (в метрах)."""
    th_axis = np.linspace(0, math.pi, n)
    p = a_t * (1.0 - e * e)
    r = p / (1.0 + e * np.cos(th_axis))
    return r * np.cos(th_axis), r * np.sin(th_axis)


def fig_compare(mission, path: str) -> None:
    """Рисунок 8: сопоставление модельного полёта с фактическим «Вояджером-2».

    Слева — две дуги перелёта: схема минимум энергии и дуга с энергией штатного
    пуска; обе считаются одним кодом. Справа — скорость после пролёта в
    зависимости от высоты перицентра для двух избыточных скоростей.
    """
    cmp = mission.summary["comparison"]
    dif, shared = cmp["differs"], cmp["shared"]
    model_arc, voy_arc = cmp["reverse"]["model_arc"], cmp["reverse"]["voyager_arc"]
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.9))

    ax = axes[0]
    for r, c, lab in ((A_EARTH, C_LIGHT_BLUE, "орбита Земли"),
                      (A_JUPITER, C_GREEN, "орбита Юпитера")):
        x, y = _circle(r)
        ax.plot(x / 1e9, y / 1e9, color=c, lw=1.1, label=lab)
    x, y = _arc_points(model_arc["a_t_km"] * 1e3, model_arc["e"])
    ax.plot(x / 1e9, y / 1e9, color=C_BLUE, lw=2.4,
            label=f"наша схема: минимум энергии, {model_arc['tof_days']:.0f} сут")
    x, y = _arc_points(voy_arc["a_t_km"] * 1e3, voy_arc["e"])
    ax.plot(x / 1e9, y / 1e9, color=C_RED, lw=2.4, ls="--",
            label=f"дуга с энергией «Вояджера-2»: {voy_arc['tof_days']:.0f} сут")
    ax.plot(A_EARTH / 1e9, 0, "o", ms=7, color=C_LIGHT_BLUE, mec="#202124")
    ax.plot(-A_JUPITER / 1e9, 0, "o", ms=9, color=C_GREEN, mec="#202124")
    ax.plot(-A_JUPITER / 1e9, 0, "X", ms=11, color=C_ORANGE, mec="#202124")
    ax.set_aspect("equal")
    ax.set_xlim(-900, 700)
    ax.set_ylim(-760, 760)
    ax.set_xlabel("x, млн км")
    ax.set_ylabel("y, млн км")
    ax.set_title("Перелёт Земля → Юпитер: две схемы одного расчёта\n"
                 f"Δv отлёта {model_arc['dv_tmi_m_s']:.0f} и {voy_arc['dv_tmi_m_s']:.0f} м/с, "
                 f"C₃ {model_arc['c3_km2_s2']:.0f} и {voy_arc['c3_km2_s2']:.0f} км²/с²",
                 fontsize=10)
    ax.legend(fontsize=8, loc="lower left")

    ax = axes[1]
    hs = np.linspace(200, 700_000, 400)
    v_esc_helio = shared["v_escape_km_s"]
    phi_in = dif["fact_entry_angle_deg"]
    vinf_model = mission.transfer.v_inf_j / 1e3
    v_j = mission.transfer.v_jup / 1e3
    # Один и тот же треугольник скоростей; у модели v∞ направлена против движения
    # Юпитера (180°), у «Вояджера-2» вход не антипараллелен — угол 131.3°.
    vout_model = [v_out_triangle(v_j, vinf_model, 180.0, R_JUPITER / 1e3 + h) for h in hs]
    vout_voy = [v_out_triangle(v_j, 7.60, phi_in, R_JUPITER / 1e3 + h) for h in hs]
    ax.plot(hs, vout_model, color=C_BLUE, lw=2.1,
            label=f"наша схема: v∞ = {vinf_model:.2f} км/с, вход антипараллелен")
    ax.plot(hs, vout_voy, color=C_RED, lw=2.1,
            label=f"«Вояджер-2»: v∞ = 7.60 км/с, вход под {phi_in:.0f}°")
    ax.axhline(v_esc_helio, color=C_PURPLE, ls="--", lw=1.6,
               label=f"уход из системы: {v_esc_helio:.2f} км/с")
    # Обе точки лежат на кривых: своя схема на высоте 200 км, «Вояджер-2» — на 650 403 км.
    ax.plot([dif["model_h_p_km"]], [dif["model_v_out_passive_km_s"]], "o", ms=8,
            color=C_BLUE, mec="#202124")
    ax.annotate("наша точка: 18.42 км/с\nнужен импульс Оберта 4.8 м/с",
                (dif["model_h_p_km"], dif["model_v_out_passive_km_s"]),
                textcoords="offset points", xytext=(16, 12), fontsize=8, color=C_BLUE)
    ax.plot([dif["fact_h_p_km"]], [shared["v_out_nasa_km_s"]], "*", ms=15, color=C_RED,
            mec="#202124")
    ax.annotate(f"факт NASA: 20.03 км/с\n(расчёт той же формулой {shared['v_out_model_km_s']:.2f})",
                (dif["fact_h_p_km"], shared["v_out_nasa_km_s"]),
                textcoords="offset points", xytext=(-150, -34), fontsize=8, color=C_RED)
    ax.axvspan(0, 200, color=C_YELLOW, alpha=0.3)
    ax.set_xscale("log")
    ax.set_xlim(150, 8e5)
    ax.set_xticks([200, 1000, 10_000, 100_000])
    ax.set_xticklabels(["200", "1k", "10k", "100k"])
    ax.set_ylim(15.5, 21.4)
    ax.set_xlabel("высота перицентра пролёта h_p, км")
    ax.set_ylabel("гелиоцентрическая скорость после пролёта, км/с")
    ax.set_title("Почему «Вояджеру» не нужен импульс:\n"
                 "v∞ = 7.60 км/с даёт уход на любой высоте", fontsize=10)
    ax.legend(fontsize=7.6, loc="lower left")

    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
