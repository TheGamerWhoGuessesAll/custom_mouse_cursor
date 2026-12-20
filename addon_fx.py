"""Lightweight live motion & click behavioral FX for Cyber-Prism add-ons.

Runs identically on Windows GDI+ (`_GdiPlusAdapter` in `cursor_trail.pyw`) and
Pillow (`_PilAdapter` in `cursor_studio.pyw`), activating only while moving or clicking
so an idle desktop costs zero CPU.
"""

from __future__ import annotations

import math
import random

CHRONO_ANOMALIES = ("rewind", "overdrive", "dilate")
CHRONO_DURATIONS = {
    "rewind": 4.0,
    "overdrive": 4.0,
    "dilate": 4.0,
}


class ChronoweaveScheduler:
    """Fires 1 of 3 unpredictable time anomalies every 20-30s (strict cooldown between procs)."""

    def __init__(self, now: float | None = None):
        self.next_proc_at: float = 0.0
        self.bag: list[str] = []
        self.last_chosen: str = ""
        self.active_mode: str = "normal"
        self.active_start: float = 0.0
        self.active_until: float = 0.0
        if now is not None:
            self.reset(now)

    def _draw_next_anomaly(self) -> str:
        if not self.bag:
            self.bag = list(CHRONO_ANOMALIES)
            random.shuffle(self.bag)
            if self.bag and self.bag[-1] == self.last_chosen and len(self.bag) > 1:
                self.bag[0], self.bag[-1] = self.bag[-1], self.bag[0]
        choice = self.bag.pop()
        self.last_chosen = choice
        return choice

    def reset(self, now: float):
        self.active_mode = "normal"
        self.active_start = 0.0
        self.active_until = 0.0
        self.bag = []
        self.last_chosen = ""
        self.next_proc_at = now + random.uniform(20.0, 30.0)

    def update(self, now: float) -> tuple[str, bool, float]:
        """Advance scheduler -> returns (mode, changed_this_tick, progress_0_to_1)."""
        if self.next_proc_at <= 0.0 and self.active_mode == "normal":
            self.reset(now)

        if self.active_mode != "normal":
            if now >= self.active_until:
                self.active_mode = "normal"
                # Full 20-30s calm window AFTER previous anomaly finishes!
                self.next_proc_at = now + random.uniform(20.0, 30.0)
                return "normal", True, 0.0
            dur = max(0.1, self.active_until - self.active_start)
            return self.active_mode, False, min(1.0, max(0.0, (now - self.active_start) / dur))

        if now >= self.next_proc_at:
            chosen = self._draw_next_anomaly()
            dur = CHRONO_DURATIONS[chosen]
            self.active_mode = chosen
            self.active_start = now
            self.active_until = now + dur
            return chosen, True, 0.0

        return "normal", False, 0.0


def _hash_f(idx: int, seed: float = 0.0) -> float:
    x = math.sin(idx * 127.1 + seed * 311.7) * 43758.5453123
    return x - math.floor(x)


def _mix(c1: tuple[int, int, int], c2: tuple[int, int, int], t: float) -> tuple[int, int, int]:
    u = max(0.0, min(1.0, t))
    return (
        int(c1[0] * (1.0 - u) + c2[0] * u),
        int(c1[1] * (1.0 - u) + c2[1] * u),
        int(c1[2] * (1.0 - u) + c2[2] * u),
    )


def _ink_line(adapter, x0: float, y0: float, x1: float, y1: float, rgb: tuple[int, int, int], a: int, width: float = 1.5):
    if a < 6:
        return
    adapter.line(x0, y0, x1, y1, 6, 10, 20, min(255, int(a * 0.82)), width + 1.8)
    adapter.line(x0, y0, x1, y1, rgb[0], rgb[1], rgb[2], a, width)


def _ink_circle(adapter, cx: float, cy: float, rad: float, rgb: tuple[int, int, int], a: int, width: float = 1.5):
    if a < 6 or rad <= 0.4:
        return
    adapter.circle(cx, cy, rad, 6, 10, 20, int(a * 0.52), fill=False, width=width + 1.5)
    adapter.circle(cx, cy, rad, rgb[0], rgb[1], rgb[2], a, fill=False, width=width)


def _draw_poly_ring(adapter, pts: list[tuple[float, float]], rgb: tuple[int, int, int], a: int, width: float = 1.5):
    n = len(pts)
    for i in range(n):
        _ink_line(adapter, pts[i][0], pts[i][1], pts[(i + 1) % n][0], pts[(i + 1) % n][1], rgb, a, width)


def draw_addon_behavior_fx(
    adapter,
    pts: list,
    ripples: list,
    ox: float,
    oy: float,
    now: float,
    addon_id: str,
    primary_rgb: tuple[int, int, int],
    secondary_rgb: tuple[int, int, int],
    core_rgb: tuple[int, int, int],
    opacity: float = 0.90,
    chrono_mode: str = "normal",
    chrono_progress: float = 0.0,
    cursor_pos: tuple[float, float] | None = None,
    chrono_history: list | None = None,
    ripple_dur: float = 0.32,
    ripple_size: float = 28.0,
) -> None:
    """Render reactive desktop motion/click/anomaly behaviors tailored per add-on."""
    if not addon_id or addon_id == "none":
        return

    gold = (255, 212, 72)
    dilate_rgb = (115, 200, 255)
    ice = _mix(core_rgb, (140, 225, 255), 0.55)
    ember = _mix(primary_rgb, (255, 130, 35), 0.55)

    # 0. Active Chronoweave anomaly overlay — restrained, crystal-clear behavioral cues (zero strobe noise!)
    if addon_id == "chrono_pendulum" and chrono_mode != "normal" and cursor_pos is not None:
        cx_w, cy_w = cursor_pos[0] - ox, cursor_pos[1] - oy
        env = math.sin(math.pi * max(0.0, min(1.0, chrono_progress)))
        if chrono_mode == "rewind":
            # Calm glowing golden bead tracing BACKWARDS along your recent cursor history!
            a_r = int(205 * opacity * max(0.30, env))
            hist = chrono_history if (chrono_history and len(chrono_history) >= 2) else pts
            if len(hist) >= 2:
                n_h = len(hist)
                f_idx = (1.0 - chrono_progress) * (n_h - 1)
                i0 = max(0, min(n_h - 2, int(f_idx)))
                frac = f_idx - i0
                gx = (hist[i0][0] * (1.0 - frac) + hist[i0 + 1][0] * frac) - ox
                gy = (hist[i0][1] * (1.0 - frac) + hist[i0 + 1][1] * frac) - oy
                adapter.circle(gx, gy, 5.0, gold[0], gold[1], gold[2], a_r, fill=False, width=1.6)
                adapter.circle(gx, gy, 2.2, core_rgb[0], core_rgb[1], core_rgb[2], a_r, fill=True)
        elif chrono_mode == "overdrive":
            # Smooth fast-orbiting golden pulse beads (clean fast-forward tempo cue!)
            a_o = int(205 * opacity * max(0.30, env))
            for k in range(2):
                ang = now * 14.0 + k * math.pi
                sx = cx_w + math.cos(ang) * 18.0
                sy = cy_w + math.sin(ang) * 18.0
                tx = cx_w + math.cos(ang - 0.35) * 18.0
                ty = cy_w + math.sin(ang - 0.35) * 18.0
                adapter.line(tx, ty, sx, sy, gold[0], gold[1], gold[2], a_o, width=1.8)
                adapter.circle(sx, sy, 2.2, core_rgb[0], core_rgb[1], core_rgb[2], a_o, fill=True)
        elif chrono_mode == "dilate":
            # Single calm slow-breathing frosted cyan ring around cursor
            a_d = int(170 * opacity * max(0.30, env))
            rad = 22.0 + 4.0 * math.sin(math.pi * chrono_progress)
            adapter.circle(cx_w, cy_w, rad, dilate_rgb[0], dilate_rgb[1], dilate_rgb[2], a_d, fill=False, width=1.6)

    # 1. Motion-driven behaviors (when >=2 recent pointer points exist)
    n_pts = len(pts)
    if n_pts >= 2:
        hx, hy, ht = pts[-1][0] - ox, pts[-1][1] - oy, pts[-1][2]
        px, py, pt = pts[-2][0] - ox, pts[-2][1] - oy, pts[-2][2]
        dt = max(1e-3, ht - pt)
        vx, vy = (hx - px) / dt, (hy - py) / dt
        speed = math.hypot(vx, vy)
        head_fresh = max(0.0, min(1.0, 1.0 - (now - ht) * 3.5))

        if addon_id == "chrono_pendulum":
            # Keep baseline motion minimal (clean tick ticks), reserving dramatic FX strictly for each anomaly!
            if chrono_mode == "normal":
                for idx in range(max(0, n_pts - 6), n_pts, 2):
                    tx, ty, tt = pts[idx][0] - ox, pts[idx][1] - oy, pts[idx][2]
                    a = int(145 * opacity * max(0.0, 1.0 - (now - tt) * 3.2))
                    if a >= 8:
                        adapter.line(tx - 3.0, ty - 3.0, tx + 3.0, ty + 3.0, secondary_rgb[0], secondary_rgb[1], secondary_rgb[2], a, width=1.3)

        elif addon_id == "lightning_tesla":
            # High-voltage branching static arcs snapping along & off moving trail segments!
            step_t = int(now * 24.0)
            for idx in range(max(1, n_pts - 6), n_pts):
                ax, ay = pts[idx - 1][0] - ox, pts[idx - 1][1] - oy
                bx, by = pts[idx][0] - ox, pts[idx][1] - oy
                dx, dy = bx - ax, by - ay
                seg_l = math.hypot(dx, dy)
                if seg_l < 2.0:
                    continue
                nx, ny = -dy / seg_l, dx / seg_l
                jitter = (_hash_f(idx + step_t, 1.3) - 0.5) * min(26.0, 10.0 + seg_l * 0.45)
                mx, my = 0.5 * (ax + bx) + nx * jitter, 0.5 * (ay + by) + ny * jitter
                fade = (idx / n_pts) * head_fresh
                a_out = int(190 * opacity * fade)
                a_core = int(235 * opacity * fade)
                adapter.line(ax, ay, mx, my, primary_rgb[0], primary_rgb[1], primary_rgb[2], a_out, width=2.2)
                adapter.line(mx, my, bx, by, primary_rgb[0], primary_rgb[1], primary_rgb[2], a_out, width=2.2)
                adapter.line(ax, ay, mx, my, core_rgb[0], core_rgb[1], core_rgb[2], a_core, width=1.0)
                adapter.line(mx, my, bx, by, core_rgb[0], core_rgb[1], core_rgb[2], a_core, width=1.0)

        elif addon_id == "frost_crystal":
            # Sharp 6-point ice crystal glints frozen along recent trail points
            for idx in range(0, n_pts, 2):
                fx, fy, ft = pts[idx][0] - ox, pts[idx][1] - oy, pts[idx][2]
                age = now - ft
                a = int(165 * opacity * max(0.0, 1.0 - age * 3.0))
                if a < 8:
                    continue
                rad = 4.2 + 1.8 * _hash_f(idx, 2.7)
                rot = _hash_f(idx, 5.1) * 1.2
                for arm in range(3):
                    ag = rot + arm * (math.pi / 3.0)
                    cx, cy = math.cos(ag) * rad, math.sin(ag) * rad
                    adapter.line(fx - cx, fy - cy, fx + cx, fy + cy, ice[0], ice[1], ice[2], a, width=1.2)

        elif addon_id == "graviton_vortex":
            # 3 accretion motes spiraling inward into live cursor tip
            a = int(185 * opacity * head_fresh)
            if a >= 8:
                for k in range(3):
                    ph = ((now * 1.8) + k * 0.333) % 1.0
                    rad = 22.0 * (1.0 - ph) + 3.0
                    ang = ph * 7.5 + k * 2.094
                    gx, gy = hx + math.cos(ang) * rad, hy + math.sin(ang) * rad
                    adapter.circle(gx, gy, 2.0 + 1.2 * (1.0 - ph), primary_rgb[0], primary_rgb[1], primary_rgb[2], a, fill=True)

        elif addon_id == "phoenix_plume":
            # Buoyant embers rising UPWARD (-y) from recent cursor wake
            for idx in range(max(0, n_pts - 8), n_pts, 2):
                ex0, ey0, et = pts[idx][0] - ox, pts[idx][1] - oy, pts[idx][2]
                age = max(0.0, now - et)
                a = int(195 * opacity * max(0.0, 1.0 - age * 3.2))
                if a < 8:
                    continue
                drift_x = math.sin(age * 16.0 + idx) * 6.0
                ey = ey0 - age * 46.0
                adapter.circle(ex0 + drift_x, ey, 2.4, ember[0], ember[1], ember[2], a, fill=True)

        elif addon_id == "shrine_torii":
            # Crisp surgical dismantle slash hairlines on rapid flicks
            if speed > 320.0:
                step_s = int(now * 18.0)
                a = int(205 * opacity * head_fresh)
                for k in range(2):
                    ang = (_hash_f(step_s + k, 7.3) - 0.5) * 2.4
                    cx, cy = hx + (_hash_f(step_s + k, 2.1) - 0.5) * 18.0, hy + (_hash_f(step_s + k, 4.9) - 0.5) * 18.0
                    dx, dy = math.cos(ang) * 14.0, math.sin(ang) * 14.0
                    adapter.line(cx - dx, cy - dy, cx + dx, cy + dy, core_rgb[0], core_rgb[1], core_rgb[2], a, width=1.1)

        elif addon_id == "musical_eq":
            # Velocity-reactive miniature equalizer bars standing off trail points
            step_m = max(1, len(pts) // 7)
            bars = pts[-7:]
            for idx, p in enumerate(bars):
                bx, by, bt = p[0] - ox, p[1] - oy, p[2]
                a = int(185 * opacity * max(0.0, 1.0 - (now - bt) * 3.4))
                if a < 8:
                    continue
                h_bar = 4.0 + min(18.0, speed * 0.015) * (0.45 + 0.55 * abs(math.sin(now * 14.0 + idx * 1.1)))
                adapter.line(bx, by, bx, by - h_bar, primary_rgb[0], primary_rgb[1], primary_rgb[2], a, width=2.4)
                adapter.circle(bx, by - h_bar - 2.0, 1.2, core_rgb[0], core_rgb[1], core_rgb[2], a, fill=True)

        elif addon_id == "orbital_satellites":
            # Twin micro-drones circling actively around head while moving
            a = int(195 * opacity * head_fresh)
            if a >= 8:
                for k in range(2):
                    ang = now * 6.5 * (1.0 if k == 0 else -1.1) + k * math.pi
                    dx, dy = hx + math.cos(ang) * 17.0, hy + math.sin(ang) * 11.0
                    col = primary_rgb if k == 0 else secondary_rgb
                    adapter.circle(dx, dy, 2.5, col[0], col[1], col[2], a, fill=True)

        elif addon_id == "quantum_tesseract":
            # Trailing 4D displaced ghost frame following the cursor
            gx, gy = hx - vx * 0.028, hy - vy * 0.028
            a = int(155 * opacity * head_fresh)
            if a >= 8:
                r = 7.0
                adapter.line(gx - r, gy - r, gx + r, gy - r, primary_rgb[0], primary_rgb[1], primary_rgb[2], a, width=1.2)
                adapter.line(gx + r, gy - r, gx + r, gy + r, secondary_rgb[0], secondary_rgb[1], secondary_rgb[2], a, width=1.2)
                adapter.line(gx + r, gy + r, gx - r, gy + r, primary_rgb[0], primary_rgb[1], primary_rgb[2], a, width=1.2)
                adapter.line(gx - r, gy + r, gx - r, gy - r, secondary_rgb[0], secondary_rgb[1], secondary_rgb[2], a, width=1.2)

    # 2. Click-reactive behaviors (Left & Right click calibrated to exact ripple_dur!)
    r_dur_eff = max(0.14, float(ripple_dur))
    r_rad_base = max(16.0, float(ripple_size))
    for r_item in ripples:
        rx_w, ry_w, _col, born = r_item[0], r_item[1], r_item[2], r_item[3]
        is_right = bool(r_item[4]) if len(r_item) >= 5 else False
        age = now - born
        if age < 0.0 or age >= r_dur_eff:
            continue
        t = age / r_dur_eff
        # Hold crisp brightness early so intricate clockwork reads clearly even in 0.32s clicks
        fade = (1.0 - t) ** 1.05
        rx, ry = rx_w - ox, ry_w - oy
        a = int(242 * opacity * fade)
        if a < 8:
            continue

        if addon_id == "chrono_pendulum":
            rad = max(23.0, r_rad_base * 0.88) * (1.0 - 0.14 * t)
            if is_right:
                # RIGHT CLICK: Octagonal Chronograph Stopwatch — top crown + chronograph pushers, hourglass escapement & dual fast-forward hands!
                violet = (176, 132, 255)
                r_case = rad * 1.08
                oct_pts = [
                    (rx + math.cos(math.pi / 8.0 + k * math.pi * 0.25) * r_case, ry + math.sin(math.pi / 8.0 + k * math.pi * 0.25) * r_case)
                    for k in range(8)
                ]
                # Dark sapphire octagonal watch dial backplate so internal details read cleanly over any ripple/background
                if hasattr(adapter, "poly"):
                    adapter.poly(oct_pts, 8, 12, 22, min(230, int(a * 0.84)))
                else:
                    adapter.circle(rx, ry, r_case * 0.92, 8, 12, 22, min(230, int(a * 0.84)), fill=True)

                # Chronograph top winding crown + 2 angular pushers (2 & 10 o'clock -> unmistakable stopwatch silhouette!)
                _ink_line(adapter, rx - 3.0, ry - r_case - 3.5, rx + 3.0, ry - r_case - 3.5, dilate_rgb, a, width=2.4)
                _ink_line(adapter, rx, ry - r_case, rx, ry - r_case - 3.5, core_rgb, a, width=1.6)
                for p_ang in (-math.pi / 3.0, -2.0 * math.pi / 3.0):
                    px0, py0 = rx + math.cos(p_ang) * (r_case * 0.96), ry + math.sin(p_ang) * (r_case * 0.96)
                    px1, py1 = rx + math.cos(p_ang) * (r_case + 4.5), ry + math.sin(p_ang) * (r_case + 4.5)
                    _ink_line(adapter, px0, py0, px1, py1, gold, a, width=2.2)

                _draw_poly_ring(adapter, oct_pts, dilate_rgb, a, width=1.8)
                _ink_circle(adapter, rx, ry, r_case * 0.78, violet, int(a * 0.85), width=1.1)

                # 12 engraved bezel ticks inside chronograph
                for k in range(12):
                    ta = k * (math.pi / 6.0)
                    is_c = (k % 3 == 0)
                    r_in = r_case * (0.64 if is_c else 0.73)
                    r_out = r_case * 0.86
                    _ink_line(adapter, rx + math.cos(ta) * r_in, ry + math.sin(ta) * r_in, rx + math.cos(ta) * r_out, ry + math.sin(ta) * r_out, core_rgb if is_c else dilate_rgb, int(a * (0.95 if is_c else 0.72)), width=1.5 if is_c else 1.0)

                # Central hourglass core + opposing rotating chronograph sub-hands (FORWARD fast!)
                hg_h = r_case * 0.34
                hg_w = hg_h * 0.68
                cone_top = [(rx - hg_w, ry - hg_h), (rx + hg_w, ry - hg_h), (rx, ry)]
                cone_bot = [(rx - hg_w, ry + hg_h), (rx + hg_w, ry + hg_h), (rx, ry)]
                if hasattr(adapter, "poly"):
                    adapter.poly(cone_top, violet[0], violet[1], violet[2], int(a * 0.55))
                    adapter.poly(cone_bot, gold[0], gold[1], gold[2], int(a * 0.65))
                _draw_poly_ring(adapter, cone_top, dilate_rgb, int(a * 0.90), width=1.1)
                _draw_poly_ring(adapter, cone_bot, gold, int(a * 0.95), width=1.1)

                ha_fast = -math.pi * 0.5 + t * (math.pi * 1.9)
                ha_split = -math.pi * 0.5 + t * (math.pi * 0.7) + 1.8
                _ink_line(adapter, rx - math.cos(ha_fast) * (r_case * 0.22), ry - math.sin(ha_fast) * (r_case * 0.22), rx + math.cos(ha_fast) * (r_case * 0.78), ry + math.sin(ha_fast) * (r_case * 0.78), gold, a, width=1.5)
                _ink_line(adapter, rx, ry, rx + math.cos(ha_split) * (r_case * 0.52), ry + math.sin(ha_split) * (r_case * 0.52), core_rgb, a, width=2.0)
                adapter.circle(rx, ry, 2.4, core_rgb[0], core_rgb[1], core_rgb[2], a, fill=True)
            else:
                # LEFT CLICK: Full-open Luxury Pocket-Watch Chronometer — sapphire dial plate, crown + pendulum bob, 12 ticks, exposed 6-tooth cog & smooth rewinding twin hands!
                # 1. Sapphire dark watch dial fill so the clock NEVER blurs into background clicks/text
                adapter.circle(rx, ry, rad * 0.96, 8, 12, 22, min(230, int(a * 0.84)), fill=True)

                # 2. Top winding crown stem at 12 o'clock + hanging pendulum bob below 6 o'clock (unmistakable clock silhouette!)
                _ink_line(adapter, rx, ry - rad, rx, ry - rad - 4.0, gold, a, width=1.8)
                _ink_line(adapter, rx - 3.2, ry - rad - 4.0, rx + 3.2, ry - rad - 4.0, gold, a, width=2.6)
                sw = 0.42 * math.sin(t * math.pi * 2.0)
                bob_x = rx + math.sin(sw) * (rad * 0.46)
                bob_y = ry + rad + math.cos(sw) * (rad * 0.46)
                _ink_line(adapter, rx, ry + rad * 0.95, bob_x, bob_y, gold, int(a * 0.88), width=1.2)
                _ink_circle(adapter, bob_x, bob_y, 3.2, gold, a, width=1.4)
                adapter.circle(bob_x, bob_y, 2.0, core_rgb[0], core_rgb[1], core_rgb[2], a, fill=True)

                # 3. Outer bezel & inner chapter ring
                _ink_circle(adapter, rx, ry, rad, gold, a, width=1.8)
                _ink_circle(adapter, rx, ry, rad * 0.72, primary_rgb, int(a * 0.78), width=1.1)

                # 4. 12 engraved radial hour ticks (12/3/6/9 bolder & brighter)
                for k in range(12):
                    ta = k * (math.pi / 6.0)
                    is_card = (k % 3 == 0)
                    r_in = rad * (0.64 if is_card else 0.76)
                    r_out = rad * 0.94
                    _ink_line(
                        adapter,
                        rx + math.cos(ta) * r_in,
                        ry + math.sin(ta) * r_in,
                        rx + math.cos(ta) * r_out,
                        ry + math.sin(ta) * r_out,
                        core_rgb if is_card else gold,
                        int(a * (0.98 if is_card else 0.78)),
                        width=1.7 if is_card else 1.0,
                    )

                # 5. Internal 6-point rotating tourbillon gear hub
                r_gear = rad * 0.36
                rot_g = t * 1.6
                gear_pts = [(rx + math.cos(rot_g + k * math.pi / 3.0) * r_gear, ry + math.sin(rot_g + k * math.pi / 3.0) * r_gear) for k in range(6)]
                _draw_poly_ring(adapter, gear_pts, gold, int(a * 0.72), width=1.1)

                # 6. Counter-clockwise rewinding second hand (with counterweight tail!) + tapered hour hand + ruby center arbor
                ha_hr = -math.pi * 0.78 + t * 0.45
                ha_sec = -math.pi * 0.50 - t * (math.pi * 1.35)
                _ink_line(adapter, rx, ry, rx + math.cos(ha_hr) * (rad * 0.48), ry + math.sin(ha_hr) * (rad * 0.48), gold, a, width=2.2)
                _ink_line(adapter, rx - math.cos(ha_sec) * (rad * 0.22), ry - math.sin(ha_sec) * (rad * 0.22), rx + math.cos(ha_sec) * (rad * 0.78), ry + math.sin(ha_sec) * (rad * 0.78), core_rgb, a, width=1.4)
                adapter.circle(rx, ry, 2.5, core_rgb[0], core_rgb[1], core_rgb[2], a, fill=True)

        elif addon_id == "lightning_tesla":
            # 4 snapping electrostatic arcs bursting off click impact!
            for k in range(4):
                ang = _hash_f(k, born) * math.pi * 2.0
                r1 = 12.0 + 18.0 * t
                mx, my = rx + math.cos(ang + 0.25) * (r1 * 0.55), ry + math.sin(ang + 0.25) * (r1 * 0.55)
                ex, ey = rx + math.cos(ang) * r1, ry + math.sin(ang) * r1
                adapter.line(rx, ry, mx, my, core_rgb[0], core_rgb[1], core_rgb[2], a, width=1.5)
                adapter.line(mx, my, ex, ey, primary_rgb[0], primary_rgb[1], primary_rgb[2], a, width=1.3)

        elif addon_id == "radar_sweep":
            # Tactical rangefinder target lock brackets closing smoothly on click
            br = 22.0 - 11.0 * t
            bl = 6.0
            for sx_sign in (-1.0, 1.0):
                for sy_sign in (-1.0, 1.0):
                    cx = rx + sx_sign * br
                    cy = ry + sy_sign * br
                    adapter.line(cx, cy, cx - sx_sign * bl, cy, core_rgb[0], core_rgb[1], core_rgb[2], a, width=1.4)
                    adapter.line(cx, cy, cx, cy - sy_sign * bl, core_rgb[0], core_rgb[1], core_rgb[2], a, width=1.4)

        elif addon_id == "eclipse_corona":
            # Blinding starburst diffraction + on click
            sp = 22.0 * (1.0 - t * 0.4)
            adapter.line(rx - sp, ry, rx + sp, ry, core_rgb[0], core_rgb[1], core_rgb[2], a, width=1.4)
            adapter.line(rx, ry - sp, rx, ry + sp, core_rgb[0], core_rgb[1], core_rgb[2], a, width=1.4)
