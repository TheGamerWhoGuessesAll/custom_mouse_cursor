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
    adapter.line(x0, y0, x1, y1, 10, 14, 26, min(255, int(a * 0.38)), width + 0.9)
    adapter.line(x0, y0, x1, y1, rgb[0], rgb[1], rgb[2], a, width)


def _ink_circle(adapter, cx: float, cy: float, rad: float, rgb: tuple[int, int, int], a: int, width: float = 1.5):
    if a < 6 or rad <= 0.4:
        return
    adapter.circle(cx, cy, rad, 10, 14, 26, min(255, int(a * 0.36)), fill=False, width=width + 0.9)
    adapter.circle(cx, cy, rad, rgb[0], rgb[1], rgb[2], a, fill=False, width=width)


def _draw_poly_ring(adapter, pts: list[tuple[float, float]], rgb: tuple[int, int, int], a: int, width: float = 1.5, inked: bool = False):
    n = len(pts)
    fn = _ink_line if inked else lambda ad, x0, y0, x1, y1, c, al, width=width: ad.line(x0, y0, x1, y1, c[0], c[1], c[2], al, width=width)
    for i in range(n):
        fn(adapter, pts[i][0], pts[i][1], pts[(i + 1) % n][0], pts[(i + 1) % n][1], rgb, a, width=width)


def _draw_gear_ring(
    adapter,
    cx: float,
    cy: float,
    r_root: float,
    r_tip: float,
    teeth: int,
    rot: float,
    rgb: tuple[int, int, int],
    a: int,
    width: float = 1.0,
) -> None:
    """Draw a stepped interlocking watch gear ring without heavy fill."""
    if a < 8 or r_tip <= 1.0 or teeth < 4:
        return
    pts: list[tuple[float, float]] = []
    step = math.pi * 2.0 / teeth
    for k in range(teeth):
        a0 = rot + k * step
        for frac, rad in ((0.0, r_root), (0.22, r_tip), (0.52, r_tip), (0.74, r_root)):
            ang = a0 + frac * step
            pts.append((cx + math.cos(ang) * rad, cy + math.sin(ang) * rad))
    _draw_poly_ring(adapter, pts, rgb, a, width=width, inked=False)


def _draw_sweep_wake(
    adapter,
    cx: float,
    cy: float,
    r_inner: float,
    r_outer: float,
    lead_ang: float,
    trail_sign: float,
    rgb_lead: tuple[int, int, int],
    rgb_tail: tuple[int, int, int],
    a: int,
    steps: int = 7,
    span_rad: float = 1.15,
) -> None:
    """Draw a curved luminous comet-fan wake trailing behind a sweeping clock hand."""
    if a < 10 or steps < 2:
        return
    prev_edge: tuple[float, float] | None = None
    for s in range(steps + 1):
        u = s / steps
        ang = lead_ang + trail_sign * (u * span_rad)
        fade = (1.0 - u) ** 1.65
        al = int(a * 0.56 * fade)
        col = _mix(rgb_lead, rgb_tail, u)
        ex = cx + math.cos(ang) * r_outer
        ey = cy + math.sin(ang) * r_outer
        if al >= 6:
            ix = cx + math.cos(ang) * r_inner
            iy = cy + math.sin(ang) * r_inner
            adapter.line(ix, iy, ex, ey, col[0], col[1], col[2], int(al * 0.72), width=1.0)
            if prev_edge is not None:
                adapter.line(prev_edge[0], prev_edge[1], ex, ey, col[0], col[1], col[2], min(255, int(al * 1.25)), width=1.35 - 0.5 * u)
        prev_edge = (ex, ey)


def _draw_arc(
    adapter,
    cx: float,
    cy: float,
    rad: float,
    ang0: float,
    ang1: float,
    rgb: tuple[int, int, int],
    a: int,
    width: float = 1.3,
    steps: int = 6,
) -> None:
    """Draw a smooth circular arc using polyline segments."""
    if a < 6 or rad <= 0.5 or steps < 1:
        return
    px = cx + math.cos(ang0) * rad
    py = cy + math.sin(ang0) * rad
    for k in range(1, steps + 1):
        ang = ang0 + (ang1 - ang0) * (k / steps)
        nx = cx + math.cos(ang) * rad
        ny = cy + math.sin(ang) * rad
        adapter.line(px, py, nx, ny, rgb[0], rgb[1], rgb[2], a, width=width)
        px, py = nx, ny


def _draw_chrono_clock_click(
    adapter,
    rx: float,
    ry: float,
    t: float,
    r_rad_base: float,
    a: int,
    is_right: bool,
    primary_rgb: tuple[int, int, int],
    core_rgb: tuple[int, int, int],
    ice_rgb: tuple[int, int, int],
) -> None:
    """Render Chronoweave Left/Right open-work horological click signatures."""
    amber = (238, 162, 20)
    gold_hi = (255, 224, 96)
    champagne = (255, 248, 214)
    cyan_v = (16, 174, 245)
    violet_v = (128, 72, 248)

    if is_right:
        # RIGHT-CLICK: Grand Complication Planetary Overdrive Chronograph & Expanding Time-Shock Brackets
        snap = math.sin(min(1.0, t / 0.18) * math.pi * 0.5)
        rad = max(24.0, r_rad_base * 1.00) * (0.86 + 0.24 * snap - 0.12 * (t ** 1.3))
        ease_shock = 1.0 - (1.0 - t) ** 2.0

        # 1. Four curved diagonal temporal shock-brackets pulsing outward past the bezel
        r_shock = rad * (1.08 + 0.32 * ease_shock)
        a_sh = int(a * (1.0 - t * 0.35))
        for k in range(4):
            ang_c = math.pi * 0.25 + k * (math.pi * 0.5) + t * 0.35
            _draw_arc(adapter, rx, ry, r_shock, ang_c - 0.24, ang_c + 0.24, cyan_v if k % 2 == 0 else violet_v, a_sh, width=1.45, steps=6)
            sx = rx + math.cos(ang_c) * (r_shock + 2.2)
            sy = ry + math.sin(ang_c) * (r_shock + 2.2)
            adapter.circle(sx, sy, 1.35, amber[0], amber[1], amber[2], a_sh, fill=True)

        # 2. Upright Chronograph Outer Bezel + Inner Violet Track + Top Winding Bow + Angled 2/10 Pushers
        _ink_circle(adapter, rx, ry, rad, cyan_v, a, width=1.7)
        adapter.circle(rx, ry, rad * 0.78, violet_v[0], violet_v[1], violet_v[2], int(a * 0.72), fill=False, width=1.05)
        _ink_line(adapter, rx, ry - rad, rx, ry - rad - 2.8, cyan_v, a, width=1.35)
        _ink_circle(adapter, rx, ry - rad - 5.0, 2.3, cyan_v, int(a * 0.94), width=1.15)
        for p_ang in (-math.pi / 3.0, -2.0 * math.pi / 3.0):
            px0, py0 = rx + math.cos(p_ang) * (rad * 0.96), ry + math.sin(p_ang) * (rad * 0.96)
            px1, py1 = rx + math.cos(p_ang) * (rad + 4.3), ry + math.sin(p_ang) * (rad + 4.3)
            _ink_line(adapter, px0, py0, px1, py1, amber, int(a * 0.94), width=1.9)

        # 3. 12 Crisp Chronometer Indices (cardinal spear notches + 8 azure pips)
        for k in range(12):
            ta = k * (math.pi / 6.0)
            if k % 3 == 0:
                tip_x, tip_y = rx + math.cos(ta) * (rad * 0.68), ry + math.sin(ta) * (rad * 0.68)
                for d_ang in (-0.055, 0.055):
                    _ink_line(
                        adapter,
                        rx + math.cos(ta + d_ang) * (rad * 0.94), ry + math.sin(ta + d_ang) * (rad * 0.94),
                        tip_x, tip_y, cyan_v, int(a * 0.96), width=1.1,
                    )
                adapter.circle(rx + math.cos(ta) * (rad * 0.95), ry + math.sin(ta) * (rad * 0.95), 1.35, amber[0], amber[1], amber[2], a, fill=True)
            else:
                adapter.line(
                    rx + math.cos(ta) * (rad * 0.82), ry + math.sin(ta) * (rad * 0.82),
                    rx + math.cos(ta) * (rad * 0.93), ry + math.sin(ta) * (rad * 0.93),
                    cyan_v[0], cyan_v[1], cyan_v[2], int(a * 0.82), width=1.05,
                )

        # 4. Meshing Planetary Gear Train: 10-tooth center sun gear (CW) + 2 orbiting 6-tooth satellite pinions (CCW) + bridge carrier bar
        orb_ang = -math.pi * 0.25 + t * 1.65
        orb_r = rad * 0.56
        bx_a, by_a = rx + math.cos(orb_ang) * orb_r, ry + math.sin(orb_ang) * orb_r
        bx_b, by_b = rx - math.cos(orb_ang) * orb_r, ry - math.sin(orb_ang) * orb_r
        adapter.line(bx_a, by_a, bx_b, by_b, amber[0], amber[1], amber[2], int(a * 0.50), width=1.0)
        _draw_gear_ring(adapter, rx, ry, rad * 0.22, rad * 0.33, 10, t * 5.2, violet_v, int(a * 0.90), width=1.0)
        for px, py in ((bx_a, by_a), (bx_b, by_b)):
            _draw_gear_ring(adapter, px, py, rad * 0.10, rad * 0.17, 6, -t * 8.4, amber, int(a * 0.92), width=0.95)
            adapter.circle(px, py, 1.3, cyan_v[0], cyan_v[1], cyan_v[2], a, fill=True)

        # 5. Supersonic Clockwise Split-Second Needles + Wide Luminous Cyan/Violet Comet Wake
        ease_cw = 1.0 - (1.0 - t) ** 1.85
        ha_fast = -math.pi * 0.50 + ease_cw * (math.pi * 2.95)
        ha_split = -math.pi * 0.50 + ease_cw * (math.pi * 0.90) + 2.2
        _draw_sweep_wake(adapter, rx, ry, rad * 0.24, rad * 0.86, ha_fast, -1.0, cyan_v, violet_v, a, steps=8, span_rad=1.35)
        _ink_line(adapter, rx, ry, rx + math.cos(ha_split) * (rad * 0.56), ry + math.sin(ha_split) * (rad * 0.56), amber, a, width=1.85)
        _ink_line(
            adapter,
            rx - math.cos(ha_fast) * (rad * 0.23), ry - math.sin(ha_fast) * (rad * 0.23),
            rx + math.cos(ha_fast) * (rad * 0.88), ry + math.sin(ha_fast) * (rad * 0.88),
            core_rgb, a, width=1.45,
        )
        adapter.circle(rx, ry, 2.4, cyan_v[0], cyan_v[1], cyan_v[2], a, fill=True)
        adapter.circle(rx, ry, 1.2, core_rgb[0], core_rgb[1], core_rgb[2], a, fill=True)
        return

    # LEFT-CLICK: Open-Work Rewind Tourbillon Chronometer (transparent luminous filigree — zero muddy blob!)
    snap = math.sin(min(1.0, t / 0.25) * math.pi * 0.5)
    rad = max(23.0, r_rad_base * 0.96) * (0.86 + 0.22 * snap - 0.22 * (t ** 1.35))

    # 1. Soft temporal outer aura ripple + double open-work gold/crimson bezel rings
    adapter.circle(rx, ry, rad * (1.14 + 0.10 * t), primary_rgb[0], primary_rgb[1], primary_rgb[2], int(a * 0.34), fill=False, width=1.1)
    _ink_circle(adapter, rx, ry, rad, amber, a, width=1.65)
    adapter.circle(rx, ry, rad * 0.77, primary_rgb[0], primary_rgb[1], primary_rgb[2], int(a * 0.70), fill=False, width=1.0)

    # 2. Pocket-watch winding crown bow ring at 12 o'clock
    _ink_line(adapter, rx, ry - rad, rx, ry - rad - 3.0, amber, a, width=1.4)
    _ink_circle(adapter, rx, ry - rad - 5.4, 2.4, amber, a, width=1.2)

    # 3. Delicate swinging pendulum arc below 6 o'clock (with motion afterimage bob)
    sw_now = 0.54 * math.sin(t * math.pi * 2.5 - 0.4)
    sw_prev = 0.54 * math.sin(max(0.0, t - 0.08) * math.pi * 2.5 - 0.4)
    pend_len = rad * 0.36
    bx0, by0 = rx + math.sin(sw_prev) * pend_len, ry + rad + math.cos(sw_prev) * pend_len
    bx1, by1 = rx + math.sin(sw_now) * pend_len, ry + rad + math.cos(sw_now) * pend_len
    adapter.circle(bx0, by0, 1.9, amber[0], amber[1], amber[2], int(a * 0.42), fill=True)
    _ink_line(adapter, rx, ry + rad * 0.96, bx1, by1, amber, int(a * 0.88), width=1.1)
    _ink_circle(adapter, bx1, by1, 2.5, gold_hi, a, width=1.2)
    adapter.circle(bx1, by1, 1.4, core_rgb[0], core_rgb[1], core_rgb[2], a, fill=True)

    # 4. 12 sculpted indices (crisp spear chevrons at cardinals + fine gold ticks)
    for k in range(12):
        ta = k * (math.pi / 6.0)
        if k % 3 == 0:
            tip_x, tip_y = rx + math.cos(ta) * (rad * 0.64), ry + math.sin(ta) * (rad * 0.64)
            for d_ang in (-0.065, 0.065):
                _ink_line(
                    adapter,
                    rx + math.cos(ta + d_ang) * (rad * 0.93), ry + math.sin(ta + d_ang) * (rad * 0.93),
                    tip_x, tip_y, gold_hi, int(a * 0.96), width=1.1,
                )
            adapter.circle(rx + math.cos(ta) * (rad * 0.94), ry + math.sin(ta) * (rad * 0.94), 1.4, primary_rgb[0], primary_rgb[1], primary_rgb[2], a, fill=True)
        else:
            adapter.line(
                rx + math.cos(ta) * (rad * 0.81), ry + math.sin(ta) * (rad * 0.81),
                rx + math.cos(ta) * (rad * 0.93), ry + math.sin(ta) * (rad * 0.93),
                amber[0], amber[1], amber[2], int(a * 0.84), width=1.05,
            )

    # 5. Exposed rotating 8-tooth serrated tourbillon escapement gear + 3-spoke skeleton Y-bridges
    _draw_gear_ring(adapter, rx, ry, rad * 0.28, rad * 0.40, 8, -t * 4.2, amber, int(a * 0.85), width=1.0)
    for k in range(3):
        ba = t * 1.15 + k * (math.pi * 2.0 / 3.0)
        adapter.line(rx, ry, rx + math.cos(ba) * (rad * 0.74), ry + math.sin(ba) * (rad * 0.74), amber[0], amber[1], amber[2], int(a * 0.42), width=0.9)

    # 6. Counter-clockwise rewinding sweep hand + curved luminous gold/crimson comet wake
    ease_ccw = 1.0 - (1.0 - t) ** 2.1
    ha_sec = -math.pi * 0.50 - ease_ccw * (math.pi * 2.35)
    ha_hr = -math.pi * 0.82 + t * 0.35
    _draw_sweep_wake(adapter, rx, ry, rad * 0.22, rad * 0.82, ha_sec, +1.0, gold_hi, primary_rgb, a, steps=7, span_rad=1.18)
    _ink_line(adapter, rx, ry, rx + math.cos(ha_hr) * (rad * 0.49), ry + math.sin(ha_hr) * (rad * 0.49), amber, a, width=2.0)
    _ink_line(
        adapter,
        rx - math.cos(ha_sec) * (rad * 0.23), ry - math.sin(ha_sec) * (rad * 0.23),
        rx + math.cos(ha_sec) * (rad * 0.84), ry + math.sin(ha_sec) * (rad * 0.84),
        champagne, a, width=1.45,
    )
    adapter.circle(rx, ry, 2.3, primary_rgb[0], primary_rgb[1], primary_rgb[2], a, fill=True)
    adapter.circle(rx, ry, 1.2, core_rgb[0], core_rgb[1], core_rgb[2], a, fill=True)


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
        rx, ry = rx_w - ox, ry_w - oy
        if addon_id == "chrono_pendulum":
            fade = max(0.0, 1.0 - (t ** 1.85))
            a = int(248 * opacity * fade)
            if a >= 8:
                _draw_chrono_clock_click(
                    adapter,
                    rx,
                    ry,
                    t,
                    r_rad_base,
                    a,
                    is_right,
                    primary_rgb,
                    core_rgb,
                    ice,
                )
            continue

        # Hold crisp brightness early for other click behaviors
        fade = (1.0 - t) ** 1.05
        a = int(242 * opacity * fade)
        if a < 8:
            continue

        if addon_id == "lightning_tesla":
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
