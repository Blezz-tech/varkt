"""Снять кадры ролика в PNG средствами визуализации (без ffmpeg).

Моменты берутся в долях длительности миссии, поэтому кадры совпадают
с теми, что видит зритель в out/mission.mp4 на той же секунде.
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src", "modules"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from mission.model import build_mission
from mission.view import theme as th
from mission.view.scene import build_scene
from mission.view.sampling import layout, sample_frame
from mission.view.scene import MAIN_ASPECT
from mission.view.video import _Stage, _draw_insets, _draw_trails, set_ax_alpha

CAPTIONS = ("frame_start", "frame_flyby", "frame_exit")


def main() -> int:
    m = build_mission()
    th.apply_animation_style()
    sc = build_scene(m)
    total = layout(m).total
    picks = [0.12, 0.75, 0.97]           # старт, пролёт крупным планом, уход
    fig = plt.figure(figsize=(12.8, 7.2))
    stage = _Stage(fig, sc)
    names = []
    for frac, name in zip(picks, CAPTIONS):
        st = sample_frame(sc, m, total * frac)
        cx, cy, hw = st.camera
        stage.ax.set_xlim(cx - hw, cx + hw)
        stage.ax.set_ylim(cy - hw / MAIN_ASPECT, cy + hw / MAIN_ASPECT)
        _draw_trails(stage, st)
        _draw_insets(stage, st)
        set_ax_alpha(stage.ax_e, stage.base_e, st.alpha_earth)
        set_ax_alpha(stage.ax_j, stage.base_j, st.alpha_jupiter)
        stage.jupiter_history.append(st.jupiter / 1e9)
        jh = np.array(stage.jupiter_history)
        stage.jupiter_trail.set_data(jh[:, 0], jh[:, 1])
        stage.earth_dot.set_data([st.earth[0] / 1e9], [st.earth[1] / 1e9])
        stage.jupiter_dot.set_data([st.jupiter[0] / 1e9], [st.jupiter[1] / 1e9])
        if st.zoom < 0.3:
            stage.ship.set_data([st.ship[0] / 1e9], [st.ship[1] / 1e9])
        else:
            stage.ship.set_data([], [])
        stage.prog.set_width(frac)
        stage.phase_txt.set_text(st.phase_caption)
        stage.info.set_text("\n".join(f"{k:<16}: {v}" for k, v in st.info))
        path = os.path.join(ROOT, "presentation", name + ".png")
        fig.savefig(path, dpi=100)
        names.append(path)
        print("сохранено:", path)
    plt.close(fig)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
