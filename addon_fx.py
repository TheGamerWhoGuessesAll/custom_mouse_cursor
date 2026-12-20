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
    "rewind": 2.8,
    "overdrive": 3.2,
    "dilate": 3.0,
}


class ChronoweaveScheduler:
    """Manages 3 unpredictable time anomalies, each procing on an independent 20-30s timer."""

    def __init__(self, now: float | None = None):
        self.next_at: dict[str, float] = {}
        self.active_mode: str = "normal"
        self.active_start: float = 0.0
        self.active_until: float = 0.0
        if now is not None:
            self.reset(now)

    def reset(self, now: float):
        self.active_mode = "normal"
        self.active_start = 0.0
        self.active_until = 0.0
        self.next_at = {
            m: now + random.uniform(20.0, 30.0)
            for m in CHRONO_ANOMALIES
        }

    def update(self, now: float) -> tuple[str, bool, float]:
        """Advance scheduler -> returns (mode, changed_this_tick, progress_0_to_1)."""
        if not self.next_at:
            self.reset(now)

        changed = False
        if self.active_mode != "normal":
            if now >= self.active_until:
                self.active_mode = "normal"
                changed = True
            else:
                dur = max(0.1, self.active_until - self.active_start)
                return self.active_mode, False, min(1.0, max(0.0, (now - self.active_start) / dur))

        # Check earliest expired anomaly timer
        due = [(t, m) for m, t in self.next_at.items() if now >= t]
        if due:
            due.sort(key=lambda pair: pair[0])
            _, chosen = due[0]
            dur = CHRONO_DURATIONS[chosen]
            self.active_mode = chosen
            self.active_start = now
            self.active_until = now + dur
            self.next_at[chosen] = self.active_until + random.uniform(20.0, 30.0)
            # Stagger any other already-due anomaly cleanly past this proc
            for other in CHRONO_ANOMALIES:
                if other != chosen and self.next_at[other] <= self.active_until + 0.8:
                    self.next_at[other] = self.active_until + random.uniform(1.0, 3.0)
            return self.active_mode, True, 0.0

        return "normal", changed, 0.0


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
) -> None:
    """Render reactive desktop motion/click/anomaly behaviors tailored per add-on."""
    if not addon_id or addon_id == "none":
        return

    gold = (255, 212, 72)
    dilate_rgb = (115, 200, 255)
    ice = _mix(core_rgb, (140, 225, 255), 0.55)
    ember = _mix(primary_rgb, (255, 130, 35), 0.55)

    # 0. Active Chronoweave anomaly overlay (even if mouse is hovered steady!)
    if addon_id == "chrono_pendulum" and chrono_mode != "normal" and cursor_pos is not None:
        cx_w, cy_w = cursor_pos[0] - ox, cursor_pos[1] - oy
        env = math.sin(math.pi * max(0.0, min(1.0, chrono_progress)))
        if chrono_mode == "rewind":
            a_r = int(200 * opacity * max(0.25, env))
            rad = 18.0 + 6.0 * (1.0 - chrono_progress)
            adapter.circle(cx_w, cy_w, rad, gold[0], gold[1], gold[2], a_r, fill=False, width=1.6)
            ha = -now * 14.0
            adapter.line(cx_w, cy_w, cx_w + math.cos(ha) * (rad - 2.0), cy_w + math.sin(ha) * (rad - 2.0), core_rgb[0], core_rgb[1], core_rgb[2], a_r, width=1.5)
            # Replay recent cursor coordinates backwards!
            hist = chrono_history if (chrono_history and len(chrono_history) >= 2) else pts
            if len(hist) >= 2:
                n_h = len(hist)
                # Trace backward through history cleanly over chrono_progress
                f_idx = (1.0 - chrono_progress) * (n_h - 1)
                i0 = max(0, min(n_h - 2, int(f_idx)))
                frac = f_idx - i0
                gx = (hist[i0][0] * (1.0 - frac) + hist[i0 + 1][0] * frac) - ox
                gy = (hist[i0][1] * (1.0 - frac) + hist[i0 + 1][1] * frac) - oy
                adapter.circle(gx, gy, 5.5, gold[0], gold[1], gold[2], a_r, fill=False, width=1.5)
                adapter.circle(gx, gy, 2.5, core_rgb[0], core_rgb[1], core_rgb[2], a_r, fill=True)
                for k in range(max(0, i0), min(n_h - 1, i0 + 8)):
                    ax, ay = hist[k][0] - ox, hist[k][1] - oy
                    bx, by = hist[k + 1][0] - ox, hist[k + 1][1] - oy
                    adapter.line(ax, ay, bx, by, gold[0], gold[1], gold[2], int(a_r * 0.55), width=1.4)
        elif chrono_mode == "overdrive":
            a_o = int(210 * opacity * max(0.3, env))
            for k in range(3):
                ang = now * 16.0 + k * (math.pi * 2.0 / 3.0)
                sx = cx_w + math.cos(ang) * 16.0
                sy = cy_w + math.sin(ang) * 16.0
                tx = cx_w + math.cos(ang - 0.55) * 19.0
                ty = cy_w + math.sin(ang - 0.55) * 19.0
                adapter.line(tx, ty, sx, sy, gold[0], gold[1], gold[2], a_o, width=2.0)
                adapter.circle(sx, sy, 2.2, core_rgb[0], core_rgb[1], core_rgb[2], a_o, fill=True)
        elif chrono_mode == "dilate":
            a_d = int(175 * opacity * max(0.25, env))
            rad = 26.0 - 10.0 * math.sin(math.pi * chrono_progress)
            adapter.circle(cx_w, cy_w, rad, dilate_rgb[0], dilate_rgb[1], dilate_rgb[2], a_d, fill=False, width=1.8)
            adapter.circle(cx_w, cy_w, rad * 0.65, core_rgb[0], core_rgb[1], core_rgb[2], int(a_d * 0.55), fill=False, width=1.0)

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
            # Reverse-time rewind tracer racing BACKWARD along your cursor path!
            cycle = (now * 1.15) % 1.0
            # Sweep index backward n_pts-1 -> 0
            f_idx = (1.0 - cycle) * (n_pts - 1)
            i0 = max(0, min(n_pts - 2, int(f_idx)))
            frac = f_idx - i0
            rx = (pts[i0][0] * (1.0 - frac) + pts[i0 + 1][0] * frac) - ox
            ry = (pts[i0][1] * (1.0 - frac) + pts[i0 + 1][1] * frac) - oy
            alpha = int(205 * opacity * head_fresh)
            adapter.circle(rx, ry, 5.5, gold[0], gold[1], gold[2], alpha, fill=False, width=1.6)
            adapter.circle(rx, ry, 2.2, core_rgb[0], core_rgb[1], core_rgb[2], min(255, alpha + 30), fill=True)
            # Counterclockwise ticking vector at tracer
            ha = -now * 9.0
            adapter.line(rx, ry, rx + math.cos(ha) * 7.0, ry + math.sin(ha) * 7.0, gold[0], gold[1], gold[2], alpha, width=1.4)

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

    # 2. Click-reactive behaviors (enhances active click ripples!)
    for rx_w, ry_w, _col, born in ripples:
        age = now - born
        if age < 0.0 or age > 0.45:
            continue
        t = min(1.0, age / 0.45)
        rx, ry = rx_w - ox, ry_w - oy
        a = int(215 * opacity * (1.0 - t))
        if a < 8:
            continue

        if addon_id == "chrono_pendulum":
            # Rewinding analog clock hand spinning counterclockwise inside click!
            rad = 10.0 + 16.0 * (1.0 - t)
            adapter.circle(rx, ry, rad, gold[0], gold[1], gold[2], a, fill=False, width=1.5)
            ha = -t * math.pi * 4.0
            adapter.line(rx, ry, rx + math.cos(ha) * rad, ry + math.sin(ha) * rad, core_rgb[0], core_rgb[1], core_rgb[2], a, width=1.5)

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
