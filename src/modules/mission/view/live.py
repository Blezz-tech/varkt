"""Живое окно полёта: ускоренный показ миссии во времени.

Два режима:
  * окно matplotlib — обновляется в реальном времени, есть пауза и перемотка;
  * браузерный плеер — маленький HTTP-сервер отдаёт страницу, а расчёт кадра
    выполняет серверная часть через `mission.view.sampling`.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

from mission.config import A_EARTH, A_JUPITER, A_SATURN, E_SATURN, R_EARTH, R_JUPITER, V_ORBIT_TARGET
from mission.view import theme as th
from mission.view.scene import EXAG, Scene, build_scene
from mission.view.sampling import sample_frame, total_screen_time


# ----------------------------------------------------------------------------------
# Окно matplotlib
# ----------------------------------------------------------------------------------
def run_window(mission, speed: float = 1.0, scene: Scene | None = None) -> None:
    """Показать полёт в окне matplotlib с ускорением времени speed."""
    import matplotlib

    matplotlib.use("TkAgg" if os.environ.get("DISPLAY") else "Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation
    from matplotlib.patches import Circle

    th.apply_animation_style()
    sc = scene or build_scene(mission)
    total = total_screen_time(mission)

    fig = plt.figure(figsize=(12.8, 7.2))
    ax = fig.add_axes([0.055, 0.06, 0.60, 0.88])
    ax.set_aspect("equal")
    ax.set_xlabel("x, млн км")
    ax.set_ylabel("y, млн км")
    ax.set_title("Полёт Земля → Юпитер → уход из системы (ускоренный показ)")

    th_axis = np.linspace(0, 2 * np.pi, 600)
    ax.plot(A_EARTH * np.cos(th_axis) / 1e9, A_EARTH * np.sin(th_axis) / 1e9,
            color=th.C_LIGHT_BLUE, lw=1.0, label="орбита Земли")
    ax.plot(A_JUPITER * np.cos(th_axis) / 1e9, A_JUPITER * np.sin(th_axis) / 1e9,
            color=th.C_GREEN, lw=1.1, label="орбита Юпитера")
    b_ee = A_SATURN * math.sqrt(1.0 - E_SATURN ** 2)
    xe, ye = A_SATURN * np.cos(th_axis) - A_SATURN * E_SATURN, b_ee * np.sin(th_axis)
    om = math.radians(260)
    ax.plot((xe * math.cos(om) - ye * math.sin(om)) / 1e9,
            (xe * math.sin(om) + ye * math.cos(om)) / 1e9,
            color=th.C_GRAY, lw=1.0, ls="--", label="орбита Сатурна")
    ax.plot([0], [0], "o", ms=12, color=th.C_YELLOW, label="Солнце")

    earth_dot, = ax.plot([], [], "o", ms=6.5, color=th.C_BLUE, zorder=4, label="Земля")
    jupiter_dot, = ax.plot([], [], "o", ms=10.5, color=th.C_GREEN, zorder=5, label="Юпитер")
    ship, = ax.plot([], [], "o", ms=8.5, color="white", mec="#202124", mew=1.4, zorder=6, label="КА")
    line_t, = ax.plot([], [], color=th.C_RED, lw=1.7)
    line_p, = ax.plot([], [], color=th.C_ORANGE, lw=2.0)
    ax.legend(loc="upper right", fontsize=7.5)

    # Врезка «Система Юпитера» — крупный план пролёта
    inset = fig.add_axes([0.70, 0.56, 0.28, 0.36])
    inset.set_aspect("equal", adjustable="box")
    inset.set_xlim(-700, 700)
    inset.set_ylim(-700, 700)
    inset.grid(False)
    inset.set_title("Система Юпитера: пролёт у границы атмосферы", fontsize=9)
    inset.add_patch(Circle((0, 0), R_JUPITER / 1e6, color=th.C_GREEN, alpha=0.9, zorder=3))
    inset.plot(sc.local_flyby[:, 0] / 1e6, sc.local_flyby[:, 1] / 1e6,
               color=th.C_ORANGE, lw=1.0, alpha=0.3, ls="--", zorder=1)
    zline, = inset.plot([], [], color=th.C_ORANGE, lw=1.8, zorder=4)
    zship, = inset.plot([], [], "o", ms=8.0, color=th.C_RED, mec="white", mew=1.1, zorder=6)

    txt = fig.text(0.70, 0.50, "", va="top", fontsize=9.8, family="monospace")
    phase_txt = fig.text(0.70, 0.05, "", fontsize=9.8)
    info_alive = fig.text(0.70, 0.02, "", fontsize=8, color="#5f6368")

    state = {"playing": True}
    aspect = 4700.0 / 3400.0

    def frame(i: int):
        s = (time.time() - state.get("t0", time.time())) * speed
        if s >= total:
            s = total - 1e-6
        fs = sample_frame(sc, mission, s)
        cx, cy, hw = fs.camera
        ax.set_xlim(cx - hw, cx + hw)
        ax.set_ylim(cy - hw / aspect, cy + hw / aspect)

        earth_dot.set_data([fs.earth[0] / 1e9], [fs.earth[1] / 1e9])
        jupiter_dot.set_data([fs.jupiter[0] / 1e9], [fs.jupiter[1] / 1e9])
        if fs.phase == "ascent":
            ship.set_data([], [])
            line_t.set_data([], [])
            line_p.set_data([], [])
        elif fs.phase == "transfer":
            k = fs.transfer_index
            line_t.set_data(sc.path_transfer[:k + 1, 0] / 1e9, sc.path_transfer[:k + 1, 1] / 1e9)
            ship.set_data([fs.ship[0] / 1e9], [fs.ship[1] / 1e9])
            line_p.set_data([], [])
        elif fs.phase == "flyby":
            ship.set_data([], [])
            k = fs.flyby_index
            zline.set_data(sc.local_flyby[:k + 1, 0] / 1e6, sc.local_flyby[:k + 1, 1] / 1e6)
            zship.set_data([fs.flyby_local[0] / 1e6], [fs.flyby_local[1] / 1e6])
            inset.set_xlim(-fs.zoom_hw, fs.zoom_hw)
            inset.set_ylim(-fs.zoom_hw, fs.zoom_hw)
        else:
            k = fs.escape_index
            line_p.set_data(sc.path_post[:k + 1, 0] / 1e9, sc.path_post[:k + 1, 1] / 1e9)
            ship.set_data([fs.ship[0] / 1e9], [fs.ship[1] / 1e9])

        txt.set_text("\n".join(f"{k:<22}: {v}" for k, v in fs.info))
        phase_txt.set_text(f"{fs.phase_title}\n{s:5.1f} / {total:.0f} с экрана")
        info_alive.set_text(f"ускорение времени ×{speed:g} · Enter — пауза/пуск, ←/→ — перемотка")
        return []

    def on_key(event):
        if event.key == " ":
            state["playing"] = not state["playing"]
            anim.event_source.stop() if not state["playing"] else anim.event_source.start()
        elif event.key == "right":
            state["t0"] = time.time() - min(total, (time.time() - state["t0"]) * speed + 2.0) / speed
        elif event.key == "left":
            state["t0"] = time.time() - max(0.0, (time.time() - state["t0"]) * speed - 2.0) / speed
        elif event.key == "r":
            state["t0"] = time.time()

    state["t0"] = time.time()
    anim = FuncAnimation(fig, frame, interval=40, cache_frame_data=False)
    fig.canvas.mpl_connect("key_press_event", on_key)
    if matplotlib.get_backend().lower() == "agg":
        print("Окно недоступно (нет графической сессии). "
              "Показ в браузере: python3 src/main.py live --browser --port 8000")
        return
    plt.show()


# ----------------------------------------------------------------------------------
# Браузерный плеер
# ----------------------------------------------------------------------------------
PAGE = """<!doctype html>
<html lang="ru">
<meta charset="utf-8">
<title>Полёт Земля → Юпитер</title>
<style>
 body {{ margin: 0; background: #0f1115; color: #e8eaed; font: 14px/1.45 system-ui, sans-serif; }}
 header {{ padding: 14px 20px 6px; }}
 h1 {{ font-size: 17px; margin: 0 0 4px; font-weight: 600; }}
 .sub {{ color: #9aa0a6; font-size: 12px; }}
 main {{ display: flex; gap: 16px; padding: 10px 20px 20px; align-items: flex-start; flex-wrap: wrap; }}
 canvas {{ background: #12151b; border: 1px solid #232830; border-radius: 10px; }}
 aside {{ min-width: 270px; }}
 dl {{ margin: 0; display: grid; grid-template-columns: auto 1fr; gap: 4px 12px; font-variant-numeric: tabular-nums; }}
 dt {{ color: #9aa0a6; font-size: 12px; }}
 dd {{ margin: 0; text-align: right; }}
 .controls {{ display: flex; align-items: center; gap: 10px; padding: 8px 20px 0; }}
 button {{ background: #1f2836; color: #e8eaed; border: 1px solid #2e3a4d; border-radius: 8px;
          padding: 6px 12px; cursor: pointer; font: inherit; }}
 button:hover {{ background: #263244; }}
 input[type=range] {{ width: 420px; }}
 .phase {{ color: #8ab4f8; margin: 0 0 8px; font-size: 13px; }}
</style>
<header>
  <h1>Полёт Земля → Юпитер → уход из Солнечной системы</h1>
  <div class="sub">Расчёт миссии выполнен физическим модулем; кадр строит модуль отображения.
    Время ускорено: {total:.0f} с экрана на всю миссию.</div>
</header>
<div class="controls">
  <button id="play">Пауза</button>
  <input id="seek" type="range" min="0" max="{total:.3f}" step="0.05" value="0">
  <span id="clock">0.0 с</span>
</div>
<main>
  <div>
    <canvas id="main" width="760" height="550"></canvas>
    <canvas id="inset" width="300" height="300"></canvas>
  </div>
  <aside>
    <p class="phase" id="phase"></p>
    <dl id="info"></dl>
  </aside>
</main>
<script>
const TOTAL = {total};
const state = {{ s: 0, playing: true, last: performance.now(), frame: null }};
const main = document.getElementById('main'), ctx = main.getContext('2d');
const inset = document.getElementById('inset'), ictx = inset.getContext('2d');
const seek = document.getElementById('seek'), clock = document.getElementById('clock');
const phaseEl = document.getElementById('phase'), infoEl = document.getElementById('info');
const playBtn = document.getElementById('play');

const COL = {{ earth:'#8ab4f8', jupiter:'#34a853', saturn:'#9aa0a6', sun:'#fbbc04',
              ship:'#ffffff', transfer:'#ea4335', escape:'#e37400', jupBody:'#34a853' }};

function circle(g, cx, cy, r, color, lw, dash) {{
  g.save(); g.beginPath(); g.setLineDash(dash || []);
  g.strokeStyle = color; g.lineWidth = lw; g.arc(cx, cy, r, 0, Math.PI * 2); g.stroke(); g.restore();
}}

async function fetchFrame(s) {{
  const r = await fetch('/frame?s=' + s.toFixed(2));
  if (!r.ok) throw new Error('frame ' + r.status);
  return r.json();
}}

function project(f, x, y) {{
  const [cx, cy, hw] = f.camera;
  const aspect = main.height / main.width;
  const px = (x - cx) / (2 * hw) * main.width + main.width / 2;
  const py = main.height / 2 - (y - cy) / (2 * hw * aspect) * main.height;
  return [px, py];
}}

function draw(f) {{
  const [cx, cy, hw] = f.camera;
  const scale = main.width / (2 * hw);
  ctx.clearRect(0, 0, main.width, main.height);
  ctx.fillStyle = '#12151b'; ctx.fillRect(0, 0, main.width, main.height);
  for (const [r, col, dash] of [[f.orbits.earth, COL.earth, []],
                                [f.orbits.jupiter, COL.jupiter, []],
                                [f.orbits.saturn, COL.saturn, [4, 4]]]) {{
    const [x0, y0] = project(f, 0, 0);
    circle(ctx, x0, y0, r * scale, col, 1.2, dash);
  }}
  const [sx, sy] = project(f, 0, 0);
  ctx.fillStyle = COL.sun; ctx.beginPath(); ctx.arc(sx, sy, 7, 0, Math.PI * 2); ctx.fill();

  for (const trail of f.trails) {{
    ctx.beginPath();
    ctx.strokeStyle = trail.color; ctx.lineWidth = 1.8;
    trail.points.forEach((p, i) => {{
      const [x, y] = project(f, p[0], p[1]);
      i ? ctx.lineTo(x, y) : ctx.moveTo(x, y);
    }});
    ctx.stroke();
  }}
  for (const [pos, col, r] of [[f.earth, COL.earth, 4], [f.jupiter, COL.jupiter, 7]]) {{
    const [x, y] = project(f, pos[0], pos[1]);
    ctx.fillStyle = col; ctx.beginPath(); ctx.arc(x, y, r, 0, Math.PI * 2); ctx.fill();
  }}
  if (f.ship) {{
    const [x, y] = project(f, f.ship[0], f.ship[1]);
    ctx.fillStyle = COL.ship; ctx.strokeStyle = '#202124'; ctx.lineWidth = 1.3;
    ctx.beginPath(); ctx.arc(x, y, 5, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
  }}

  // Врезка «Система Земли» / «Система Юпитера»
  ictx.clearRect(0, 0, inset.width, inset.height);
  ictx.fillStyle = '#12151b'; ictx.fillRect(0, 0, inset.width, inset.height);
  if (f.phase === 'ascent') {{
    // Центр кадра — центр Земли, поэтому точка старта лежит на её поверхности
    const arc = inset.width / (2 * f.inset.hw);
    const gx = inset.width / 2 + f.inset.ground[0] * arc;
    const gy = inset.height / 2 - f.inset.ground[1] * arc;
    ictx.fillStyle = '#1a73e8'; ictx.beginPath();
    ictx.arc(gx, gy, f.inset.earthRadius * arc, 0, Math.PI * 2); ictx.fill();
    circle(ictx, gx, gy, f.inset.ringRadius * arc, '#5f6368', 1.2, [4, 4]);
    ictx.strokeStyle = '#e37400'; ictx.lineWidth = 2.4; ictx.beginPath();
    f.inset.trail.forEach((p, i) => {{
      const x = inset.width / 2 + p[0] * arc;
      const y = inset.height / 2 - p[1] * arc;
      i ? ictx.lineTo(x, y) : ictx.moveTo(x, y);
    }});
    ictx.stroke();
    const [shipX, shipY] = f.inset.ship;
    ictx.fillStyle = '#ea4335'; ictx.beginPath();
    ictx.arc(inset.width / 2 + shipX * arc, inset.height / 2 - shipY * arc, 4, 0, Math.PI * 2);
    ictx.fill();
  }} else if (f.phase !== 'transfer') {{
    const rj = f.inset.jupiterRadius / f.inset.hw * inset.width / 2;
    ictx.fillStyle = COL.jupiter; ictx.beginPath();
    ictx.arc(inset.width / 2, inset.height / 2, rj, 0, Math.PI * 2); ictx.fill();
    ictx.strokeStyle = '#e37400'; ictx.lineWidth = 1.8; ictx.beginPath();
    f.inset.trail.forEach((p, i) => {{
      const x = inset.width / 2 + p[0] / f.inset.hw * inset.width / 2;
      const y = inset.height / 2 - p[1] / f.inset.hw * inset.width / 2;
      i ? ictx.lineTo(x, y) : ictx.moveTo(x, y);
    }});
    ictx.stroke();
    const [shipX, shipY] = f.inset.ship;
    ictx.fillStyle = '#ea4335'; ictx.beginPath();
    ictx.arc(inset.width / 2 + shipX / f.inset.hw * inset.width / 2,
             inset.height / 2 - shipY / f.inset.hw * inset.width / 2, 4, 0, Math.PI * 2);
    ictx.fill();
  }}

  phaseEl.textContent = f.phase_title;
  infoEl.innerHTML = f.info.map(([k, v]) => `<dt>${{k}}</dt><dd>${{v}}</dd>`).join('');
}}

async function tick(now) {{
  if (state.playing) {{
    const dt = (now - state.last) / 1000;
    state.s = Math.min(TOTAL, state.s + dt);
    if (state.s >= TOTAL) {{ state.s = TOTAL; state.playing = false; playBtn.textContent = 'Пуск'; }}
  }}
  state.last = now;
  seek.value = state.s;
  clock.textContent = state.s.toFixed(1) + ' с';
  try {{
    const f = await fetchFrame(state.s);
    draw(f);
  }} catch (e) {{ }}
  requestAnimationFrame(tick);
}}

playBtn.onclick = () => {{
  state.playing = !state.playing;
  if (state.s >= TOTAL) state.s = 0;
  playBtn.textContent = state.playing ? 'Пауза' : 'Пуск';
}};
seek.oninput = () => {{ state.s = parseFloat(seek.value); }};
requestAnimationFrame(tick);
</script>
</html>
"""


def _frame_payload(scene: Scene, mission, s: float) -> dict:
    """Кадр для браузера: координаты в млн км, врезки и информационная панель."""
    fs = sample_frame(scene, mission, s)
    payload = dict(
        phase=fs.phase, phase_title=fs.phase_title, info=fs.info, caption=fs.caption,
        camera=list(fs.camera),
        earth=[fs.earth[0] / 1e9, fs.earth[1] / 1e9],
        jupiter=[fs.jupiter[0] / 1e9, fs.jupiter[1] / 1e9],
        ship=None,
        orbits=dict(earth=A_EARTH / 1e9, jupiter=A_JUPITER / 1e9, saturn=A_SATURN / 1e9),
        trails=[],
        inset=dict(hw=10.0, earthRadius=R_EARTH / 1e6, jupiterRadius=R_JUPITER / 1e6,
                   ringRadius=(R_EARTH + EXAG * V_ORBIT_TARGET) / 1e6,
                   ship=[0.0, 0.0], trail=[], ground=[0.0, 0.0]),
    )
    if fs.phase == "ascent":
        n = fs.ascent_index + 1
        trail = np.vstack([scene.ascent.path, scene.ascent.coast])[:n]
        payload["inset"]["ship"] = list(fs.ascent_ship)
        payload["inset"]["ground"] = list(scene.ascent.path[0])
        payload["inset"]["trail"] = [[float(x), float(y)] for x, y in trail[::3]]
        payload["inset"]["hw"] = 6.0
    elif fs.phase == "transfer":
        payload["ship"] = [fs.ship[0] / 1e9, fs.ship[1] / 1e9]
        k = fs.transfer_index
        step = max(1, (k + 1) // 400)
        payload["trails"] = [dict(color="#ea4335",
                                  points=[[float(x), float(y)] for x, y in
                                          (scene.path_transfer[:k + 1] / 1e9)[::step]])]
    elif fs.phase == "flyby":
        k = fs.flyby_index
        payload["inset"]["hw"] = fs.zoom_hw
        payload["inset"]["ship"] = [fs.flyby_local[0] / 1e6, fs.flyby_local[1] / 1e6]
        step = max(1, (k + 1) // 300)
        payload["inset"]["trail"] = [[float(x / 1e6), float(y / 1e6)] for x, y in
                                     scene.local_flyby[:k + 1][::step]]
        payload["trails"] = [dict(color="#ea4335",
                                  points=[[float(x), float(y)] for x, y in
                                          scene.path_transfer[::20] / 1e9])]
    else:
        payload["ship"] = [fs.ship[0] / 1e9, fs.ship[1] / 1e9]
        k = fs.escape_index
        step = max(1, (k + 1) // 400)
        payload["trails"] = [dict(color="#e37400",
                                  points=[[float(x), float(y)] for x, y in
                                          (scene.path_post[:k + 1] / 1e9)[::step]])]
    return payload


def make_handler(scene: Scene, mission, total: float):
    """HTTP-обработчик: страница плеера и расчёт кадра по параметру s."""

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *a):  # тише в консоли
            pass

        def _send(self, body: bytes, ctype: str) -> None:
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):  # noqa: N802 — имя требует http.server
            if self.path in ("/", "/index.html"):
                html = PAGE.format(total=total).encode("utf-8")
                self._send(html, "text/html; charset=utf-8")
                return
            if self.path.startswith("/frame"):
                from urllib.parse import parse_qs, urlparse
                q = parse_qs(urlparse(self.path).query)
                s = float(q.get("s", ["0"])[0])
                s = max(0.0, min(total, s))
                body = json.dumps(_frame_payload(scene, mission, s), ensure_ascii=False)
                self._send(body.encode("utf-8"), "application/json; charset=utf-8")
                return
            self.send_error(404)

    return Handler


def serve(mission, host: str = "0.0.0.0", port: int = 8000, scene: Scene | None = None) -> None:
    """Поднять браузерный плеер полёта."""
    sc = scene or build_scene(mission, n_transfer=500, n_flyby=700, n_post=600)
    total = total_screen_time(mission)
    httpd = ThreadingHTTPServer((host, port), make_handler(sc, mission, total))
    print(f"Плеер полёта: http://{host}:{port}/  (миссия на {total:.0f} с экрана)")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()


def main(argv: list[str] | None = None) -> int:
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    from mission.model import build_mission

    ap = argparse.ArgumentParser(description="Живое окно полёта")
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--browser", action="store_true")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args(argv)
    mission = build_mission()
    if args.browser:
        serve(mission, host=args.host, port=args.port)
    else:
        run_window(mission, speed=args.speed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
