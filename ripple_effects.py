import colorsys
import math
from tesseract_4d_math import EDGES_4D, FACES_4D, draw_wireframe_tesseract, project_tesseract_free_fast

RIPPLE_CATALOG: list[tuple[str, str]] = [
    ("subtle", "Subtle Ring"),
    ("burst", "Starburst"),
    ("pulse", "Plasma Disc"),
    ("cyber_hex", "Cyber Diamond"),
    ("sonar", "Triple Sonar"),
    ("hexagon", "Hex Shield"),
    ("triangle", "Prism Delta"),
    ("crosshair", "Sniper Lock"),
    ("firework", "Firework Pop"),
    ("vortex", "Swirl Vortex"),
    ("lightning", "Arc Discharge"),
    ("orbit_dots", "Orbital Ring"),
    ("pixel_burst", "8-Bit Pixels"),
    ("heart", "Neon Heart"),
    ("star", "5-Point Star"),
    ("glitch", "Glitch Slice"),
    ("petal", "Lotus Bloom"),
    ("shock_square", "Cyber Square"),
    ("rainbow_ring", "Chromatic Ring"),
    ("implode", "Gravity Implode"),
    ("snowflake", "Frost Nova"),
    ("portal", "Warp Portal"),
    ("confetti_pop", "Confetti Burst"),
    ("radar_sweep", "Radar Ping"),
    ("none", "Off"),
]


def _hsv_rgb(h: float, s: float = 0.92, v: float = 1.0) -> tuple[int, int, int]:
    r, g, b = colorsys.hsv_to_rgb(h % 1.0, s, v)
    return (int(r * 255), int(g * 255), int(b * 255))


def _brighten(c: tuple[int, int, int], add: int = 75) -> tuple[int, int, int]:
    return (min(255, c[0] + add), min(255, c[1] + add), min(255, c[2] + add))


def _hash(idx: int, seed: float = 0.0) -> float:
    x = math.sin(idx * 127.1 + seed * 311.7) * 43758.5453123
    return x - math.floor(x)


def _draw_poly(adapter, pts: list[tuple[float, float]], r: int, g: int, b: int, a: int, width: float = 1.8):
    n = len(pts)
    for i in range(n):
        x0, y0 = pts[i]
        x1, y1 = pts[(i + 1) % n]
        adapter.line(x0, y0, x1, y1, 4, 8, 18, int(a * 0.50), width + 1.5)
        adapter.line(x0, y0, x1, y1, r, g, b, a, width)


def _draw_arc_segs(adapter, cx: float, cy: float, rad: float, a0: float, a1: float, steps: int, r: int, g: int, b: int, alpha: int, width: float):
    for i in range(steps):
        u0 = a0 + (a1 - a0) * (i / steps)
        u1 = a0 + (a1 - a0) * ((i + 1) / steps)
        x0, y0 = cx + math.cos(u0) * rad, cy + math.sin(u0) * rad
        x1, y1 = cx + math.cos(u1) * rad, cy + math.sin(u1) * rad
        adapter.line(x0, y0, x1, y1, 4, 8, 18, int(alpha * 0.45), width + 1.4)
        adapter.line(x0, y0, x1, y1, r, g, b, alpha, width)


def draw_ripple(
    adapter,
    lx: float,
    ly: float,
    t: float,
    style: str,
    color: tuple[int, int, int],
    max_rad: float,
    opacity: float,
    seed_val: float = 0.0,
):
    """
    Render any of the 24 click ripple styles at (lx, ly) for normalized age t in [0, 1).
    """
    if style == "none" or t < 0.0 or t >= 1.0:
        return

    cr, cg, cb = color
    br, bg, bb = _brighten(color, 75)
    ease = 1.0 - (1.0 - t) ** 2.3
    fade = (1.0 - t) ** 1.25
    a_main = int(245 * fade * opacity)
    if a_main < 5:
        return

    # 1. SUBTLE SINGLE RING
    if style == "subtle":
        rad = 3.5 + (max_rad - 3.5) * ease
        adapter.circle(lx, ly, rad, 4, 8, 18, int(a_main * 0.45), False, 3.0)
        adapter.circle(lx, ly, rad, cr, cg, cb, a_main, False, 1.6)
        return

    # 2. STARBURST + RAYS
    if style == "burst":
        rad1 = 5.0 + (max_rad * 1.15) * ease
        if t < 0.30:
            cf = 1.0 - t / 0.30
            adapter.circle(lx, ly, 3.0 + 7.0 * (1.0 - cf), cr, cg, cb, int(200 * cf * opacity), True)
        adapter.circle(lx, ly, rad1, 4, 8, 18, int(a_main * 0.48), False, 3.4)
        adapter.circle(lx, ly, rad1, cr, cg, cb, a_main, False, 1.9)
        if t > 0.08:
            t2 = (t - 0.08) / 0.92
            rad2 = 3.0 + (max_rad * 0.68) * (1.0 - (1.0 - t2) ** 2.3)
            adapter.circle(lx, ly, rad2, br, bg, bb, int(210 * ((1.0 - t2) ** 1.3) * opacity), False, 1.3)
        r_in = rad1 * 0.55
        r_out = rad1 * 1.35 + 5.0 * (1.0 - t)
        for k in range(8):
            ang = k * (math.pi / 4.0)
            ca, sa = math.cos(ang), math.sin(ang)
            adapter.line(lx + ca * r_in, ly + sa * r_in, lx + ca * r_out, ly + sa * r_out, 4, 8, 18, int(a_main * 0.5), 3.2)
            adapter.line(lx + ca * r_in, ly + sa * r_in, lx + ca * r_out, ly + sa * r_out, cr, cg, cb, a_main, 1.8)
        return

    # 3. PLASMA DISC
    if style == "pulse":
        rad = 4.0 + (max_rad * 1.12) * ease
        adapter.circle(lx, ly, rad, cr, cg, cb, int(145 * fade * opacity), True)
        adapter.circle(lx, ly, max(1.5, 5.2 * (1.0 - t)), br, bg, bb, a_main, True)
        adapter.circle(lx, ly, rad, 4, 8, 18, int(a_main * 0.45), False, 3.0)
        adapter.circle(lx, ly, rad, cr, cg, cb, a_main, False, 1.7)
        return

    # 4. CYBER DIAMOND
    if style == "cyber_hex":
        rad = 5.0 + (max_rad * 1.12) * ease
        rot = t * (math.pi * 0.35)
        pts = [(lx + math.cos(rot + k * math.pi / 2.0) * rad, ly + math.sin(rot + k * math.pi / 2.0) * rad) for k in range(4)]
        _draw_poly(adapter, pts, cr, cg, cb, a_main, 1.9)
        for k in range(4):
            ang = rot + k * (math.pi / 2.0) + math.pi / 4.0
            ca, sa = math.cos(ang), math.sin(ang)
            adapter.line(lx + ca * rad * 0.55, ly + sa * rad * 0.55, lx + ca * rad * 1.05, ly + sa * rad * 1.05, 4, 8, 18, int(a_main * 0.48), 3.2)
            adapter.line(lx + ca * rad * 0.55, ly + sa * rad * 0.55, lx + ca * rad * 1.05, ly + sa * rad * 1.05, cr, cg, cb, a_main, 1.8)
        return

    # 5. TRIPLE SONAR (3 staggered concentric echo waves)
    if style == "sonar":
        for idx, delay in enumerate((0.0, 0.16, 0.32)):
            if t <= delay:
                continue
            tu = (t - delay) / (1.0 - delay)
            eu = 1.0 - (1.0 - tu) ** 2.2
            au = int(240 * ((1.0 - tu) ** 1.3) * opacity)
            if au < 6:
                continue
            rad = 3.5 + (max_rad * (1.22 - idx * 0.16)) * eu
            adapter.circle(lx, ly, rad, 4, 8, 18, int(au * 0.45), False, 2.8)
            adapter.circle(lx, ly, rad, cr if idx != 1 else br, cg if idx != 1 else bg, cb if idx != 1 else bb, au, False, 1.6)
        return

    # 6. HEX SHIELD (rotating 6-sided hexagon with glowing corner vertices)
    if style == "hexagon":
        rad = 5.0 + (max_rad * 1.15) * ease
        rot = t * 0.9
        pts = [(lx + math.cos(rot + k * math.pi / 3.0) * rad, ly + math.sin(rot + k * math.pi / 3.0) * rad) for k in range(6)]
        _draw_poly(adapter, pts, cr, cg, cb, a_main, 1.8)
        for px, py in pts:
            adapter.circle(px, py, 2.5, 255, 255, 255, a_main, True)
        return

    # 7. PRISM DELTA (counter-rotating twin triangles -> hexagram star)
    if style == "triangle":
        rad = 5.0 + (max_rad * 1.15) * ease
        for sign, col in ((1.0, color), (-1.0, (br, bg, bb))):
            rot = sign * t * 1.4 - math.pi / 2.0 + (0.0 if sign > 0 else math.pi)
            pts = [(lx + math.cos(rot + k * 2.0 * math.pi / 3.0) * rad, ly + math.sin(rot + k * 2.0 * math.pi / 3.0) * rad) for k in range(3)]
            _draw_poly(adapter, pts, col[0], col[1], col[2], a_main, 1.7)
        return

    # 8. SNIPER LOCK (4 tactical corner brackets snapping outward + center dot)
    if style == "crosshair":
        rad = 6.0 + (max_rad * 1.05) * ease
        arm = max(5.0, rad * 0.34)
        for sx in (-1.0, 1.0):
            for sy in (-1.0, 1.0):
                cx = lx + sx * rad * 0.78
                cy = ly + sy * rad * 0.78
                adapter.line(cx, cy, cx - sx * arm, cy, 4, 8, 18, int(a_main * 0.5), 3.4)
                adapter.line(cx, cy, cx, cy - sy * arm, 4, 8, 18, int(a_main * 0.5), 3.4)
                adapter.line(cx, cy, cx - sx * arm, cy, cr, cg, cb, a_main, 2.0)
                adapter.line(cx, cy, cx, cy - sy * arm, cr, cg, cb, a_main, 2.0)
        adapter.circle(lx, ly, 2.4, br, bg, bb, a_main, True)
        return

    # 9. FIREWORK POP (12 sparks shooting outward with gentle gravity arc)
    if style == "firework":
        for k in range(12):
            ang = k * (2.0 * math.pi / 12.0) + _hash(k, seed_val) * 0.25
            spd = 0.8 + 0.45 * _hash(k + 20, seed_val)
            dist = (max_rad * 1.25 * spd) * ease
            grav = (t * t) * 16.0
            px = lx + math.cos(ang) * dist
            py = ly + math.sin(ang) * dist + grav
            px0 = lx + math.cos(ang) * max(0.0, dist - 7.5 * (1.0 - t))
            py0 = ly + math.sin(ang) * max(0.0, dist - 7.5 * (1.0 - t)) + grav * 0.75
            adapter.line(px0, py0, px, py, 4, 8, 18, int(a_main * 0.48), 3.2)
            adapter.line(px0, py0, px, py, cr, cg, cb, a_main, 1.8)
            adapter.circle(px, py, 2.2 * (1.0 - t * 0.5), 255, 255, 255, a_main, True)
        return

    # 10. SWIRL VORTEX (6 curved spiraling cyclone arms)
    if style == "vortex":
        rad = 4.0 + (max_rad * 1.15) * ease
        for k in range(6):
            base_a = k * (math.pi / 3.0) + t * 3.2
            prev = (lx, ly)
            for s in range(1, 7):
                u = s / 6.0
                ang = base_a + u * 1.15
                rr = rad * u
                nx = lx + math.cos(ang) * rr
                ny = ly + math.sin(ang) * rr
                if s >= 2:
                    adapter.line(prev[0], prev[1], nx, ny, 4, 8, 18, int(a_main * 0.45), 3.0)
                    adapter.line(prev[0], prev[1], nx, ny, cr, cg, cb, a_main, 1.7)
                prev = (nx, ny)
        return

    # 11. ARC DISCHARGE (6 crackling jagged electric lightning bolts)
    if style == "lightning":
        rad = 6.0 + (max_rad * 1.25) * ease
        tick = int(t * 14.0)
        for k in range(6):
            ang = k * (math.pi / 3.0) + _hash(k, seed_val) * 0.4
            ca, sa = math.cos(ang), math.sin(ang)
            nx, ny = -sa, ca
            prev = (lx, ly)
            for s in range(1, 5):
                u = s / 4.0
                jit = (_hash(k * 10 + s + tick * 7, seed_val) - 0.5) * 11.0 * (1.0 - u * 0.3)
                px = lx + ca * rad * u + nx * jit
                py = ly + sa * rad * u + ny * jit
                adapter.line(prev[0], prev[1], px, py, 4, 8, 18, int(a_main * 0.48), 3.6)
                adapter.line(prev[0], prev[1], px, py, cr, cg, cb, a_main, 2.2)
                adapter.line(prev[0], prev[1], px, py, 240, 252, 255, a_main, 1.0)
                prev = (px, py)
        return

    # 12. ORBITAL RING (8 glowing beads orbiting rapidly as ring expands)
    if style == "orbit_dots":
        rad = 4.0 + (max_rad * 1.12) * ease
        adapter.circle(lx, ly, rad, cr, cg, cb, int(a_main * 0.42), False, 1.2)
        for k in range(8):
            ang = k * (math.pi / 4.0) + t * 3.8
            px = lx + math.cos(ang) * rad
            py = ly + math.sin(ang) * rad
            r_dot = 2.0 + 2.4 * (1.0 - t)
            adapter.circle(px, py, r_dot + 1.0, 4, 8, 18, int(a_main * 0.5), True)
            adapter.circle(px, py, r_dot, cr if k % 2 == 0 else br, cg if k % 2 == 0 else bg, cb if k % 2 == 0 else bb, a_main, True)
        return

    # 13. 8-BIT PIXELS (retro square pixel burst)
    if style == "pixel_burst":
        for k in range(12):
            ang = k * (2.0 * math.pi / 12.0)
            dist = (max_rad * (0.75 + 0.45 * (k % 2))) * ease
            px = lx + math.cos(ang) * dist
            py = ly + math.sin(ang) * dist
            sz = 3.0 + 3.5 * (1.0 - t)
            adapter.rect(px - sz * 0.5 - 1, py - sz * 0.5 - 1, sz + 2, sz + 2, 4, 8, 18, int(a_main * 0.5))
            adapter.rect(px - sz * 0.5, py - sz * 0.5, sz, sz, cr if k % 2 == 0 else br, cg if k % 2 == 0 else bg, cb if k % 2 == 0 else bb, a_main)
        return

    # 14. NEON HEART (crisp parametric pulsing heart outline)
    if style == "heart":
        sc = (0.35 + 1.05 * ease) * (max_rad / 17.0)
        pts = []
        for i in range(24):
            a = i * (2.0 * math.pi / 24.0)
            hx = 16.0 * (math.sin(a) ** 3)
            hy = -(13.0 * math.cos(a) - 5.0 * math.cos(2 * a) - 2.0 * math.cos(3 * a) - math.cos(4 * a))
            pts.append((lx + hx * sc, ly + hy * sc))
        _draw_poly(adapter, pts, cr, cg, cb, a_main, 2.0)
        return

    # 15. 5-POINT STAR (spinning glowing 5-pointed star)
    if style == "star":
        r_out = 5.0 + (max_rad * 1.18) * ease
        r_in = r_out * 0.44
        rot = -math.pi / 2.0 + t * 1.6
        pts = []
        for k in range(10):
            ang = rot + k * (math.pi / 5.0)
            rr = r_out if (k % 2 == 0) else r_in
            pts.append((lx + math.cos(ang) * rr, ly + math.sin(ang) * rr))
        _draw_poly(adapter, pts, cr, cg, cb, a_main, 1.8)
        return

    # 16. GLITCH SLICE (RGB-split horizontal chromatic aberration bars)
    if style == "glitch":
        spread = (max_rad * 1.1) * ease
        for k in range(5):
            dy = (k - 2) * (4.0 + spread * 0.28)
            w_bar = (14.0 + max_rad * 1.1) * (1.0 - t * 0.45) * (0.6 + 0.4 * _hash(k + int(t * 20), seed_val))
            jx = (_hash(k + 5 + int(t * 20), seed_val) - 0.5) * 18.0
            adapter.rect(lx - w_bar * 0.5 + jx - 4, ly + dy - 1.5, w_bar, 2.5, 255, 35, 95, int(a_main * 0.85))
            adapter.rect(lx - w_bar * 0.5 + jx + 4, ly + dy + 0.5, w_bar, 2.5, 0, 235, 255, int(a_main * 0.85))
            adapter.rect(lx - w_bar * 0.5 + jx, ly + dy - 0.5, w_bar * 0.7, 2.0, 255, 255, 255, a_main)
        return

    # 17. LOTUS BLOOM (6 geometric blooming lotus petals)
    if style == "petal":
        rad = 5.0 + (max_rad * 1.18) * ease
        rot = t * 0.8
        for k in range(6):
            ang = rot + k * (math.pi / 3.0)
            ca, sa = math.cos(ang), math.sin(ang)
            nx, ny = -sa, ca
            p_tip = (lx + ca * rad, ly + sa * rad)
            p_mid_l = (lx + ca * rad * 0.52 + nx * rad * 0.24, ly + sa * rad * 0.52 + ny * rad * 0.24)
            p_mid_r = (lx + ca * rad * 0.52 - nx * rad * 0.24, ly + sa * rad * 0.52 - ny * rad * 0.24)
            p_base = (lx + ca * rad * 0.14, ly + sa * rad * 0.14)
            _draw_poly(adapter, [p_base, p_mid_l, p_tip, p_mid_r], cr, cg, cb, a_main, 1.5)
        return

    # 18. CYBER SQUARE (counter-rotating double neon squares)
    if style == "shock_square":
        r1 = 5.0 + (max_rad * 1.15) * ease
        r2 = 4.0 + (max_rad * 0.75) * ease
        for rr, rot, col in ((r1, t * 1.3, color), (r2, -t * 1.8 + math.pi / 4.0, (br, bg, bb))):
            pts = [(lx + math.cos(rot + k * math.pi / 2.0) * rr, ly + math.sin(rot + k * math.pi / 2.0) * rr) for k in range(4)]
            _draw_poly(adapter, pts, col[0], col[1], col[2], a_main, 1.8)
        return

    # 19. CHROMATIC RING (multi-ring rainbow spectrum wave)
    if style == "rainbow_ring":
        for k in range(3):
            rad = 4.0 + (max_rad * (1.22 - k * 0.22)) * ease
            rr, rg, rb = _hsv_rgb(t * 1.5 + k * 0.30, 0.92, 1.0)
            adapter.circle(lx, ly, rad, 4, 8, 18, int(a_main * 0.40), False, 3.0)
            adapter.circle(lx, ly, rad, rr, rg, rb, a_main, False, 1.8)
        return

    # 20. GRAVITY IMPLODE (reverse ring + 8 particles collapsing INWARD into flash!)
    if style == "implode":
        inv = 1.0 - ease
        rad = 3.0 + (max_rad * 1.15) * inv
        a_in = int(245 * (0.35 + 0.65 * math.sin(t * math.pi)) * opacity)
        adapter.circle(lx, ly, rad, 4, 8, 18, int(a_in * 0.45), False, 3.0)
        adapter.circle(lx, ly, rad, cr, cg, cb, a_in, False, 1.8)
        for k in range(8):
            ang = k * (math.pi / 4.0) + t * 1.2
            px = lx + math.cos(ang) * rad
            py = ly + math.sin(ang) * rad
            adapter.circle(px, py, 2.4, br, bg, bb, a_in, True)
        if t > 0.70:
            cf = (t - 0.70) / 0.30
            adapter.circle(lx, ly, 2.0 + 7.0 * (1.0 - cf), 255, 255, 255, int(230 * (1.0 - cf) * opacity), True)
        return

    # 21. FROST NOVA (6-arm crystalline snowflake with side barbs)
    if style == "snowflake":
        rad = 5.0 + (max_rad * 1.18) * ease
        rot = t * 0.7
        for k in range(6):
            ang = rot + k * (math.pi / 3.0)
            ca, sa = math.cos(ang), math.sin(ang)
            ex, ey = lx + ca * rad, ly + sa * rad
            adapter.line(lx, ly, ex, ey, 4, 8, 18, int(a_main * 0.45), 3.0)
            adapter.line(lx, ly, ex, ey, br, bg, bb, a_main, 1.6)
            bx, by = lx + ca * rad * 0.62, ly + sa * rad * 0.62
            barb = rad * 0.28
            for side in (-0.75, 0.75):
                ba = ang + side
                adapter.line(bx, by, bx + math.cos(ba) * barb, by + math.sin(ba) * barb, br, bg, bb, a_main, 1.4)
        return

    # 22. WARP PORTAL (counter-rotating segmented sci-fi portal arcs)
    if style == "portal":
        r1 = 5.0 + (max_rad * 1.15) * ease
        r2 = 3.5 + (max_rad * 0.74) * ease
        for k in range(3):
            a0 = t * 4.0 + k * (2.0 * math.pi / 3.0)
            _draw_arc_segs(adapter, lx, ly, r1, a0, a0 + 1.25, 6, cr, cg, cb, a_main, 2.0)
        for k in range(2):
            a0 = -t * 5.0 + k * math.pi
            _draw_arc_segs(adapter, lx, ly, r2, a0, a0 + 1.9, 6, br, bg, bb, a_main, 1.6)
        return

    # 23. CONFETTI BURST (12 colorful tumbling mini-ribbons popping outward)
    if style == "confetti_pop":
        for k in range(12):
            ang = k * (2.0 * math.pi / 12.0) + _hash(k, seed_val) * 0.35
            dist = (max_rad * (0.75 + 0.55 * _hash(k + 33, seed_val))) * ease
            px = lx + math.cos(ang) * dist
            py = ly + math.sin(ang) * dist + (t * t) * 12.0
            rr, rg, rb = _hsv_rgb(_hash(k + 7, seed_val), 0.90, 1.0)
            spin = t * 9.0 + k
            dx, dy = math.cos(spin) * 4.5, math.sin(spin) * 4.5
            adapter.line(px - dx, py - dy, px + dx, py + dy, 4, 8, 18, int(a_main * 0.45), 4.0)
            adapter.line(px - dx, py - dy, px + dx, py + dy, rr, rg, rb, a_main, 2.6)
        return

    # 24. RADAR PING (outer circle + fast sweeping glowing radar beam)
    if style == "radar_sweep":
        rad = 5.0 + (max_rad * 1.12) * ease
        adapter.circle(lx, ly, rad, 4, 8, 18, int(a_main * 0.45), False, 2.8)
        adapter.circle(lx, ly, rad, cr, cg, cb, a_main, False, 1.6)
        adapter.circle(lx, ly, rad * 0.5, cr, cg, cb, int(a_main * 0.45), False, 1.1)
        beam_a = t * 2.0 * math.pi * 1.35 - math.pi / 2.0
        for s in range(4):
            ang = beam_a - s * 0.16
            ab = int(a_main * (1.0 - s * 0.22))
            adapter.line(lx, ly, lx + math.cos(ang) * rad, ly + math.sin(ang) * rad, cr if s > 0 else br, cg if s > 0 else bg, cb if s > 0 else bb, ab, 2.2 - s * 0.35)
        return

    # 25. MALEVOLENT CLEAVE & WCS (Crimson Katana Exclusive: Left-Click = 6 Feral Cleaves, Right-Click = Colossal WCS!)
    if style == "cleave_impact":
        def _draw_cleave_blade(sx0, sy0, sx1, sy1, hw, a_v, mono=True, crimson_rim=False):
            vx, vy = sx1 - sx0, sy1 - sy0
            L = math.hypot(vx, vy)
            if L < 3.0 or hw < 0.25 or a_v < 8:
                return
            ux, uy = vx / L, vy / L
            nx, ny = -uy, ux

            def _lens(t_lo: float, t_hi: float, w_m: float):
                ts = (0.0, 0.20, 0.50, 0.80, 1.0)
                top_p, bot_p = [], []
                for f in ts:
                    u = t_lo + (t_hi - t_lo) * f
                    bx, by = sx0 + vx * u, sy0 + vy * u
                    wl = w_m * (math.sin(f * math.pi) ** 1.12)
                    top_p.append((bx + nx * wl, by + ny * wl))
                    if 0.0 < f < 1.0:
                        bot_p.append((bx - nx * wl, by - ny * wl))
                return top_p + list(reversed(bot_p))

            if hasattr(adapter, "poly"):
                adapter.poly(_lens(0.00, 1.00, hw * 1.62 + 0.85), 4, 0, 2, min(255, int(a_v * 0.96)))
                if crimson_rim:
                    adapter.poly(_lens(0.02, 0.98, hw * 1.24 + 0.45), 255, 20, 60, int(a_v * 0.86))
                if mono:
                    adapter.poly(_lens(0.04, 0.96, hw * 0.98 + 0.25), 246, 248, 254, a_v)
                    adapter.poly(_lens(0.10, 0.90, max(0.55, hw * 0.50)), 5, 0, 3, min(255, int(a_v * 0.98)))
                else:
                    adapter.poly(_lens(0.04, 0.96, hw * 0.96 + 0.20), cr, cg, cb, min(255, int(a_v * 0.98)))
                    adapter.poly(_lens(0.14, 0.86, max(0.45, hw * 0.44)), 255, 248, 250, a_v)
            else:
                adapter.line(sx0, sy0, sx1, sy1, 246, 248, 254, a_v, max(1.0, hw))

        # Right-click uses pale silver-white (#e8f4ff) -> trigger colossal World-Cutting Slash; Left-click -> Feral Cleave!
        is_wcs_click = (cg > 195 and cb > 195)
        if is_wcs_click:
            # Full unbiased 180° vicious katana cut angle on every right-click (never horizontal-biased!)
            ang = _hash(1, seed_val) * math.pi
            ca, sa = math.cos(ang), math.sin(ang)
            nx, ny = -sa, ca
            # Extended macro reach (~4.7x max_rad) so the WCS tears cleanly FAR beyond the 64x64 cursor box
            # and never visually muddies into the cursor's Cleave animation when both fire together!
            full_len = max_rad * 4.70
            if t < 0.11:
                u_p = t / 0.11
                hl = full_len * 0.52 * (u_p ** 0.50)
                a_p = int(255 * opacity)
                adapter.line(lx - ca * hl, ly - sa * hl, lx + ca * hl, ly + sa * hl, 4, 0, 2, a_p, 4.4)
                adapter.line(lx - ca * hl, ly - sa * hl, lx + ca * hl, ly + sa * hl, 255, 252, 255, a_p, 1.6)
            else:
                u_s = (t - 0.11) / 0.89
                env_s = (1.0 - u_s) ** 1.15
                a_s = int(255 * env_s * opacity)
                trem = (2.2 * math.sin(u_s * 65.0) * (1.0 - u_s / 0.30)) if u_s < 0.30 else 0.0
                cx_w, cy_w = lx + nx * trem, ly + ny * trem
                hw_main = (4.4 + max_rad * 0.10) * ((1.0 - u_s) ** 0.88)
                hl = full_len * 0.5 * (0.90 + 0.22 * ease)

                # Clean pitch-black separation cutout (zero fuzzy red wash!) so the WCS stays razor-distinct
                # even directly behind the crimson Cleave detonation!
                if u_s < 0.55:
                    cut_a = int(215 * ((1.0 - u_s / 0.55) ** 0.85) * opacity)
                    adapter.line(cx_w - ca * hl * 0.90, cy_w - sa * hl * 0.90, cx_w + ca * hl * 0.90, cy_w + sa * hl * 0.90, 2, 0, 2, cut_a, hw_main * 3.1)

                # ONE single colossal STARK MONOCHROME WORLD-CUTTING SLASH (pure black-white-black, zero red clash!)
                _draw_cleave_blade(
                    cx_w - ca * hl, cy_w - sa * hl, cx_w + ca * hl, cy_w + sa * hl,
                    hw_main, a_s, mono=True, crimson_rim=False,
                )

                # Blinding 8-point stark monochrome starburst with black ink backing
                if u_s < 0.44 and hasattr(adapter, "poly"):
                    fl_e = (1.0 - u_s / 0.44) ** 0.78
                    fl_a = int(255 * fl_e * opacity)
                    for r_ang, r_len, r_w in ((ang, 1.45, 2.8), (ang + math.pi * 0.5, 0.85, 2.2), (ang + math.pi * 0.25, 0.62, 1.5), (ang - math.pi * 0.25, 0.62, 1.5)):
                        rc, rs = math.cos(r_ang), math.sin(r_ang)
                        rnx, rny = -rs, rc
                        rl = max_rad * r_len * (0.45 + 0.65 * fl_e)
                        adapter.poly(
                            [(cx_w - rc * rl, cy_w - rs * rl), (cx_w + rnx * (r_w + 1.6), cy_w + rny * (r_w + 1.6)),
                             (cx_w + rc * rl, cy_w + rs * rl), (cx_w - rnx * (r_w + 1.6), cy_w - rny * (r_w + 1.6))],
                            4, 0, 2, int(fl_a * 0.92),
                        )
                        adapter.poly(
                            [(cx_w - rc * rl * 0.92, cy_w - rs * rl * 0.92), (cx_w + rnx * r_w, cy_w + rny * r_w),
                             (cx_w + rc * rl * 0.92, cy_w + rs * rl * 0.92), (cx_w - rnx * r_w, cy_w - rny * r_w)],
                            255, 252, 255, fl_a,
                        )

                # 12 sharp sparks erupting cleanly OUTSIDE the cursor body along the extended WCS rift!
                for sk in range(12):
                    side = 1.0 if (sk % 2 == 0) else -1.0
                    # Spread wider along the extended WCS line (outside center clutter)
                    along = ((sk - 5.5) / 6.0) * max_rad * 1.65
                    hk = _hash(sk + 11, seed_val)
                    out_d = side * (9.0 + max_rad * (0.85 + 0.60 * hk) * (u_s ** 0.65))
                    sx = cx_w + ca * along + nx * out_d
                    sy = cy_w + sa * along + ny * out_d
                    slen = (7.0 + 6.0 * hk) * env_s
                    vx_s = nx * side * 0.88 + ca * ((hk - 0.5) * 0.55)
                    vy_s = ny * side * 0.88 + sa * ((hk - 0.5) * 0.55)
                    adapter.line(sx, sy, sx + vx_s * slen, sy + vy_s * slen, 4, 0, 2, int(a_s * 0.94), 2.8)
                    adapter.line(sx, sy, sx + vx_s * slen, sy + vy_s * slen, 245, 248, 255, a_s, 1.5)
                    adapter.line(sx, sy, sx + vx_s * slen * 0.55, sy + vy_s * slen * 0.55, 255, 24, 64, int(a_s * 0.85), 0.9)
        else:
            # LEFT-CLICK: Clean, tactile, non-distracting 3-cut Sukuna Cleave snap (crisp monochrome, fast fade!)
            base_ang = _hash(3, seed_val) * math.pi
            cuts_spec = (
                (0.00, 0.00, 0.30, -0.22, 1.05, True),
                (1.18, 0.04, -0.28, 0.24, 0.88, False),
                (2.26, 0.08, 0.22, 0.28, 0.72, False),
            )
            for idx_c, (a_off, st, ox_f, oy_f, sc_c, is_primary) in enumerate(cuts_spec):
                if t < st:
                    continue
                lu = (t - st) / max(0.15, 1.0 - st)
                if lu >= 1.0:
                    continue
                rip = min(1.0, lu / 0.14) ** 0.55
                env_c = (1.0 - lu) ** 1.55
                a_c = int(232 * env_c * opacity)
                ang_c = base_ang + a_off + (_hash(idx_c + 7, seed_val) - 0.5) * 0.24
                cc, sc = math.cos(ang_c), math.sin(ang_c)
                exp_r = max_rad * (0.35 + 0.35 * ease)
                cx_c = lx + ox_f * exp_r
                cy_c = ly + oy_f * exp_r
                full_l = max_rad * (1.10 + 0.24 * _hash(idx_c + 19, seed_val)) * sc_c
                sx0 = cx_c - cc * (full_l * 0.5)
                sy0 = cy_c - sc * (full_l * 0.5)
                sx1 = sx0 + cc * (full_l * rip)
                sy1 = sy0 + sc * (full_l * rip)
                hw_c = (1.25 if is_primary else 0.90) * sc_c * ((1.0 - lu) ** 1.25)
                _draw_cleave_blade(sx0, sy0, sx1, sy1, hw_c, a_c, mono=True, crimson_rim=is_primary)

            # Just 3 tiny crisp micro-shards snapping out cleanly (zero screen clutter!)
            for sk in range(3):
                ang_s = base_ang + sk * (2.0 * math.pi / 3.0) + _hash(sk + 29, seed_val) * 0.45
                cs, ss = math.cos(ang_s), math.sin(ang_s)
                dist_s = max_rad * (0.42 + 0.58 * (t ** 0.70))
                slen = (3.8 + 2.5 * _hash(sk + 41, seed_val)) * (fade ** 1.2)
                sx0, sy0 = lx + cs * dist_s, ly + ss * dist_s
                a_sp = int(a_main * 0.85)
                adapter.line(sx0, sy0, sx0 + cs * slen, sy0 + ss * slen, 6, 0, 3, int(a_sp * 0.85), 1.8)
                adapter.line(sx0, sy0, sx0 + cs * slen, sy0 + ss * slen, 246, 248, 254, a_sp, 1.0)
        return

    # 26. PRISMATIC SHATTER & OVERCLOCK (Cyber Prism Exclusive: L-Click = Crisp Holo Diamond, R-Click = Chromatic Overclock!)
    if style == "prism_shatter":
        # Right-click uses cyber-violet (#9d6bff -> cr > 100 and cb > 200); Left-click uses electric cyan (#00ebff)
        is_overclock = (cr > 95 and cb > 190 and cg < 190)
        if is_overclock:
            # RIGHT-CLICK: Expanding chromatic hex-prism shockwave + 6 razor-tapered refraction rays extending far past cursor!
            rad_out = 8.0 + (max_rad * 1.65) * ease
            rad_in = 5.0 + (max_rad * 1.12) * (ease ** 1.15)
            rot_o = t * 0.65 + _hash(1, seed_val) * 0.8
            rot_i = -t * 0.95 + rot_o + math.pi / 6.0
            a_o = int(248 * ((1.0 - t) ** 1.15) * opacity)

            # Nested chromatic hex-prism frames (cyan outer hex + cyber-violet counter-rotating inner hex)
            hex_o = [(lx + math.cos(rot_o + k * math.pi / 3.0) * rad_out, ly + math.sin(rot_o + k * math.pi / 3.0) * rad_out) for k in range(6)]
            hex_i = [(lx + math.cos(rot_i + k * math.pi / 3.0) * rad_in, ly + math.sin(rot_i + k * math.pi / 3.0) * rad_in) for k in range(6)]
            _draw_poly(adapter, hex_o, 0, 235, 255, a_o, 1.8)
            _draw_poly(adapter, hex_i, 157, 107, 255, int(a_o * 0.92), 1.5)

            # 6 sharp razor-tapered chromatic refraction rays shooting cleanly past the 64x64 cursor box!
            for k in range(6):
                ang = rot_o + k * (math.pi / 3.0)
                ca, sa = math.cos(ang), math.sin(ang)
                nx, ny = -sa, ca
                r0 = max_rad * (0.45 + 0.55 * ease)
                r1 = r0 + max_rad * (1.25 * (1.0 - t * 0.45))
                if hasattr(adapter, "poly") and r1 > r0 + 4.0:
                    hw = (2.2 if k % 2 == 0 else 1.5) * (1.0 - t * 0.65)
                    col_r = (0, 235, 255) if k % 2 == 0 else (180, 120, 255)
                    mx, my = lx + ca * (0.5 * (r0 + r1)), ly + sa * (0.5 * (r0 + r1))
                    adapter.poly(
                        [(lx + ca * r0, ly + sa * r0), (mx + nx * (hw + 1.1), my + ny * (hw + 1.1)),
                         (lx + ca * r1, ly + sa * r1), (mx - nx * (hw + 1.1), my - ny * (hw + 1.1))],
                        4, 8, 22, int(a_o * 0.88),
                    )
                    adapter.poly(
                        [(lx + ca * r0, ly + sa * r0), (mx + nx * hw, my + ny * hw),
                         (lx + ca * r1, ly + sa * r1), (mx - nx * hw, my - ny * hw)],
                        col_r[0], col_r[1], col_r[2], a_o,
                    )
                    adapter.poly(
                        [(lx + ca * (r0 + 2.0), ly + sa * (r0 + 2.0)), (mx + nx * (hw * 0.42), my + ny * (hw * 0.42)),
                         (lx + ca * (r1 - 2.0), ly + sa * (r1 - 2.0)), (mx - nx * (hw * 0.42), my - ny * (hw * 0.42))],
                        255, 255, 255, a_o,
                    )

            # Crisp white-cyan holographic diamond flash at the core (first 38% of click)
            if t < 0.38 and hasattr(adapter, "poly"):
                fl = (1.0 - t / 0.38) ** 0.8
                fa = int(248 * fl * opacity)
                fr = max_rad * 0.48 * (0.4 + 0.7 * fl)
                adapter.poly([(lx, ly - fr), (lx + fr * 0.55, ly), (lx, ly + fr), (lx - fr * 0.55, ly)], 255, 255, 255, fa)
        else:
            # LEFT-CLICK: Crisp, compact rotating cyan-white holographic diamond lock-on + 4 tiny prism shards!
            a_l = int(238 * ((1.0 - t) ** 1.45) * opacity)
            rad = 4.5 + (max_rad * 0.85) * ease
            rot = t * 0.95 + math.pi / 4.0
            dia = [(lx + math.cos(rot + k * math.pi * 0.5) * rad, ly + math.sin(rot + k * math.pi * 0.5) * rad) for k in range(4)]
            _draw_poly(adapter, dia, 0, 235, 255, a_l, 1.5)
            # Subtle counter-rotated violet inner micro-diamond
            rad_i = rad * 0.58
            dia_i = [(lx + math.cos(-rot + k * math.pi * 0.5) * rad_i, ly + math.sin(-rot + k * math.pi * 0.5) * rad_i) for k in range(4)]
            _draw_poly(adapter, dia_i, 165, 118, 255, int(a_l * 0.78), 1.1)
            # 4 tiny refracted diamond shards snapping cleanly outward
            if hasattr(adapter, "poly"):
                for k in range(4):
                    ang = rot + k * (math.pi * 0.5)
                    dist_s = max_rad * (0.48 + 0.65 * (t ** 0.70))
                    sx, sy = lx + math.cos(ang) * dist_s, ly + math.sin(ang) * dist_s
                    sr = (3.4 + 1.2 * (k % 2)) * (1.0 - t * 0.6)
                    sc = (0, 235, 255) if k % 2 == 0 else (180, 128, 255)
                    adapter.poly([(sx, sy - sr), (sx + sr * 0.7, sy), (sx, sy + sr), (sx - sr * 0.7, sy)], 4, 8, 22, int(a_l * 0.82))
                    adapter.poly([(sx, sy - sr * 0.78), (sx + sr * 0.52, sy), (sx, sy + sr * 0.78), (sx - sr * 0.52, sy)], sc[0], sc[1], sc[2], a_l)
                    adapter.poly([(sx, sy - sr * 0.42), (sx + sr * 0.28, sy), (sx, sy + sr * 0.42), (sx - sr * 0.28, sy)], 255, 255, 255, a_l)
        return

    # 27. INFINITY-MIRROR 4D COLLAPSE & ROSE-CORE RIFT (4D Tesseract Exclusive)
    if style == "tesseract_collapse":
        # Support both legacy #7b4dff right-click and warm rose-champagne #ffb49e right-click
        is_rift = (cr > 90 and cb > 180 and cg < 190) or (cr > 185 and cg > 95 and cr > cb + 15)
        c_obs = (5, 11, 22)
        c_teal = (22, 112, 152)
        c_aqua = (64, 226, 240)
        c_ice = (158, 246, 255)
        c_white = (244, 253, 255)
        c_rose = (255, 174, 146)
        c_pearl = (255, 226, 212)

        def _render_obsidian_faces(verts: list[tuple[float, float, float, float]], hull_a: int, wall_ring_a: int = 0) -> None:
            if not hasattr(adapter, "poly") or hull_a < 8:
                return
            for f in FACES_4D:
                pts_f = [(verts[idx][0], verts[idx][1]) for idx in f]
                dm_f = sum(verts[idx][2] for idx in f) * 0.25
                uf = max(0.0, min(1.0, (dm_f + 1.45) / 2.9))
                # Fill dark obsidian translucent panes strictly inside exact 4D geometry (clean on #ffffff!)
                fa = int(hull_a * (0.35 + 0.65 * uf))
                if fa >= 6:
                    adapter.poly(pts_f, c_obs[0], c_obs[1], c_obs[2], fa)
                if wall_ring_a >= 8 and uf > 0.42:
                    fcx = sum(p[0] for p in pts_f) * 0.25
                    fcy = sum(p[1] for p in pts_f) * 0.25
                    step_pts = [(fcx + (px - fcx) * 0.78, fcy + (py - fcy) * 0.78) for px, py in pts_f]
                    ra = int(wall_ring_a * (0.35 + 0.65 * uf))
                    for k_e in range(4):
                        p0, p1 = step_pts[k_e], step_pts[(k_e + 1) & 3]
                        adapter.line(p0[0], p0[1], p1[0], p1[1], c_teal[0], c_teal[1], c_teal[2], ra, 0.85)

        def _render_glass_cube(
            scale_4d: float,
            rxw: float,
            ryz: float,
            rxz: float,
            a_base: int,
            c_n: tuple[int, int, int],
            c_f: tuple[int, int, int],
            bevel_sep: float,
            ink_a: int,
            w_base: float,
            cx_off: float = 0.0,
            cy_off: float = 0.0,
            obsidian_hull_a: int = 0,
            wall_ring_a: int = 0,
        ) -> list[tuple[float, float, float, float]]:
            verts = project_tesseract_free_fast(lx + cx_off, ly + cy_off, scale_4d, rxw, ryz, rot_xz=rxz, d4=3.55, d3=5.35)
            if obsidian_hull_a > 0:
                _render_obsidian_faces(verts, obsidian_hull_a, wall_ring_a=wall_ring_a)
            edges_s = sorted(EDGES_4D, key=lambda e: 0.5 * (verts[e[0]][2] + verts[e[1]][2]))
            for i, j in edges_s:
                va, vb = verts[i], verts[j]
                dm = 0.5 * (va[2] + vb[2])
                u = max(0.0, min(1.0, (dm + 1.45) / 2.9))
                wm = 0.5 * (va[3] + vb[3])
                wu = max(0.0, min(1.0, (wm + 1.2) / 2.4))
                ae = int(a_base * (0.48 + 0.52 * u))
                if ae < 8:
                    continue
                if ink_a > 6:
                    adapter.line(va[0], va[1], vb[0], vb[1], c_obs[0], c_obs[1], c_obs[2], int(ink_a * (0.55 + 0.45 * u)), w_base + 1.75)
                er = int(c_f[0] * (1.0 - wu) + c_n[0] * wu)
                eg = int(c_f[1] * (1.0 - wu) + c_n[1] * wu)
                eb = int(c_f[2] * (1.0 - wu) + c_n[2] * wu)
                we = max(0.90, w_base * (0.72 + 0.48 * u))
                if bevel_sep > 0.1 and u > 0.48:
                    dx_e, dy_e = vb[0] - va[0], vb[1] - va[1]
                    elen = math.hypot(dx_e, dy_e)
                    if elen > 2.0:
                        nx, ny = -dy_e / elen * bevel_sep, dx_e / elen * bevel_sep
                        adapter.line(va[0] + nx, va[1] + ny, vb[0] + nx, vb[1] + ny, c_white[0], c_white[1], c_white[2], int(ae * 0.94), max(0.85, we * 0.70))
                        adapter.line(va[0] - nx, va[1] - ny, vb[0] - nx, vb[1] - ny, er, eg, eb, int(ae * 0.90), max(0.85, we * 0.70))
                        continue
                adapter.line(va[0], va[1], vb[0], vb[1], er, eg, eb, ae, we)
            return verts

        if is_rift:
            # RIGHT-CLICK: SHOWSTOPPER MIRROR-DIMENSION REALITY FRACTURE (Kaleidoscope Portals + 6 Rift Blades + 4D Mirrors)
            sc_out = 6.2 + (max_rad * 0.82) * ease
            a_r = int(252 * ((1.0 - t) ** 0.82) * opacity)
            rxw = t * 2.25 + _hash(1, seed_val) * 1.1
            ryz = -t * 1.72 + 0.56

            # 1. Counter-rotating Kaleidoscopic Mirror-Dimension Octagon Portal Frame
            if hasattr(adapter, "poly") and a_r >= 14:
                rad_oct = max_rad * (0.65 + 1.15 * ease)
                oct1 = [(lx + math.cos(t * 0.7 + k * math.pi * 0.25) * rad_oct, ly + math.sin(t * 0.7 + k * math.pi * 0.25) * rad_oct) for k in range(8)]
                oct2 = [(lx + math.cos(-t * 0.9 + k * math.pi * 0.25) * (rad_oct * 0.76), ly + math.sin(-t * 0.9 + k * math.pi * 0.25) * (rad_oct * 0.76)) for k in range(8)]
                _draw_poly(adapter, oct1, c_aqua[0], c_aqua[1], c_aqua[2], int(a_r * 0.72), 1.35)
                _draw_poly(adapter, oct2, c_rose[0], c_rose[1], c_rose[2], int(a_r * 0.65), 1.05)

            # 2. Outer Cut-Glass 4D Obsidian Hull + 4 Corner-Pocket Mirrors + Mid & Rose-Gold Hero Core
            v_out = _render_glass_cube(
                sc_out, rxw, ryz, 0.52, a_r, c_ice, c_aqua,
                1.45 * (1.0 - t * 0.28), int(a_r * 0.90), 1.35,
                obsidian_hull_a=int(a_r * 0.26), wall_ring_a=int(a_r * 0.48),
            )

            corner_verts = sorted(enumerate(v_out), key=lambda it: it[1][2])[-4:]
            for c_idx, (vx, vy, dm_c, _) in corner_verts:
                uc = max(0.0, min(1.0, (dm_c + 1.45) / 2.9))
                cx_k, cy_k = (vx - lx) * 0.68, (vy - ly) * 0.68
                adapter.line(vx, vy, lx + cx_k * 0.88, ly + cy_k * 0.88, c_aqua[0], c_aqua[1], c_aqua[2], int(a_r * (0.40 + 0.45 * uc)), 0.95)
                _render_glass_cube(
                    sc_out * 0.19, rxw, ryz, 0.52, int(a_r * (0.62 + 0.32 * uc)), c_ice, c_teal,
                    0.0, int(a_r * 0.38), 0.90, cx_off=cx_k, cy_off=cy_k,
                )

            _render_glass_cube(sc_out * 0.56, rxw, ryz, 0.52, int(a_r * 0.80), c_aqua, c_teal, 0.0, int(a_r * 0.32), 0.95)
            _render_glass_cube(sc_out * 0.30, -rxw * 1.15, ryz + 0.36, 0.44, int(a_r * 0.96), c_pearl, c_rose, 0.90, int(a_r * 0.72), 1.10)
            _render_glass_cube(sc_out * 0.14, -rxw * 1.15, ryz + 0.36, 0.44, int(a_r * 0.94), c_white, c_pearl, 0.0, 0, 0.85)

            # 3. 6 Razor-Tapered Dimensional Fracture Blades slicing cleanly outward past cursor box!
            if hasattr(adapter, "poly"):
                rot_b = t * 0.45 + _hash(3, seed_val) * 1.05
                for k in range(6):
                    ang = rot_b + k * (math.pi / 3.0)
                    ca, sa = math.cos(ang), math.sin(ang)
                    nx, ny = -sa, ca
                    r0 = max_rad * (0.52 + 0.60 * ease)
                    r1 = r0 + max_rad * (1.55 * (1.0 - t * 0.38))
                    if r1 > r0 + 5.0:
                        hw = (2.3 if k % 2 == 0 else 1.6) * (1.0 - t * 0.58)
                        col_b = c_ice if k % 2 == 0 else c_rose
                        mx, my = lx + ca * (0.5 * (r0 + r1)), ly + sa * (0.5 * (r0 + r1))
                        adapter.poly(
                            [(lx + ca * r0, ly + sa * r0), (mx + nx * (hw + 1.2), my + ny * (hw + 1.2)),
                             (lx + ca * r1, ly + sa * r1), (mx - nx * (hw + 1.2), my - ny * (hw + 1.2))],
                            c_obs[0], c_obs[1], c_obs[2], int(a_r * 0.88),
                        )
                        adapter.poly(
                            [(lx + ca * r0, ly + sa * r0), (mx + nx * hw, my + ny * hw),
                             (lx + ca * r1, ly + sa * r1), (mx - nx * hw, my - ny * hw)],
                            col_b[0], col_b[1], col_b[2], a_r,
                        )
                        adapter.poly(
                            [(lx + ca * (r0 + 2.0), ly + sa * (r0 + 2.0)), (mx + nx * (hw * 0.42), my + ny * (hw * 0.42)),
                             (lx + ca * (r1 - 2.0), ly + sa * (r1 - 2.0)), (mx - nx * (hw * 0.42), my - ny * (hw * 0.42))],
                            c_white[0], c_white[1], c_white[2], a_r,
                        )

            # 4. Blazing Rose-Champagne Core Singularity + Long Anamorphic Optical Cross-Flare (t < 0.55)
            if t < 0.55:
                pa = int(248 * ((1.0 - t / 0.55) ** 0.78) * opacity)
                pr = (2.8 + 1.2 * (1.0 - t)) * (1.0 - t * 0.35)
                adapter.circle(lx, ly, pr, c_rose[0], c_rose[1], c_rose[2], int(pa * 0.72), True)
                adapter.circle(lx - pr * 0.2, ly - pr * 0.2, pr * 0.58, c_white[0], c_white[1], c_white[2], pa, True)
                fl_h = max_rad * (1.45 * (1.0 - t / 0.55))
                fl_v = fl_h * 0.65
                adapter.line(lx - fl_h, ly, lx + fl_h, ly, c_obs[0], c_obs[1], c_obs[2], int(pa * 0.75), 2.4)
                adapter.line(lx - fl_h, ly, lx + fl_h, ly, c_white[0], c_white[1], c_white[2], pa, 1.2)
                adapter.line(lx, ly - fl_v, lx, ly + fl_v, c_ice[0], c_ice[1], c_ice[2], int(pa * 0.90), 1.05)
        else:
            # LEFT-CLICK: Crisp 4D Mirror Iris Collapse + Anamorphic Lens Flash + 6 Obsidian Glass Shards
            pulse_env = math.sin(min(1.0, t * 1.18) * math.pi * 0.52) - 0.18 * (t ** 1.45)
            sc_l = 4.6 + (max_rad * 0.54) * max(0.20, 0.48 + 0.72 * pulse_env)
            a_l = int(250 * ((1.0 - t) ** 0.88) * opacity)
            rxw = t * 1.95 + _hash(2, seed_val) * 0.85
            ryz = t * 1.38 + 0.45

            v_out = _render_glass_cube(
                sc_l, rxw, ryz, 0.48, a_l, c_ice, c_aqua,
                1.25 * (1.0 - t * 0.28), int(a_l * 0.88), 1.25,
                obsidian_hull_a=int(a_l * 0.24), wall_ring_a=int(a_l * 0.42),
            )
            _render_glass_cube(sc_l * 0.38, -rxw * 0.95, ryz + 0.32, 0.44, int(a_l * 0.95), c_pearl, c_rose, 0.80, int(a_l * 0.68), 1.05)

            # Razor horizontal/vertical optical crystal flare on initial snap (t < 0.38)
            if t < 0.38:
                fa = int(245 * (1.0 - t / 0.38) * opacity)
                fh = max_rad * (1.05 * (1.0 - t / 0.38))
                adapter.line(lx - fh, ly, lx + fh, ly, c_obs[0], c_obs[1], c_obs[2], int(fa * 0.70), 2.2)
                adapter.line(lx - fh, ly, lx + fh, ly, c_white[0], c_white[1], c_white[2], fa, 1.15)
                adapter.line(lx, ly - fh * 0.55, lx, ly + fh * 0.55, c_ice[0], c_ice[1], c_ice[2], int(fa * 0.85), 0.95)
                adapter.circle(lx, ly, 2.1 * (1.0 - t * 0.4), c_pearl[0], c_pearl[1], c_pearl[2], fa, True)

            # 6 Faceted Obsidian & Ice/Rose Glass Shards snapping radially outward
            if hasattr(adapter, "poly"):
                rot_s = rxw * 0.5 + math.pi / 6.0
                for k in range(6):
                    ang = rot_s + k * (math.pi / 3.0)
                    dist_s = max_rad * (0.48 + 0.72 * (t ** 0.70))
                    sx, sy = lx + math.cos(ang) * dist_s, ly + math.sin(ang) * dist_s
                    sr = (3.1 + 1.0 * (k % 2)) * (1.0 - t * 0.50)
                    sc_col = c_ice if k % 2 == 0 else c_rose
                    adapter.poly([(sx, sy - sr), (sx + sr * 0.68, sy), (sx, sy + sr), (sx - sr * 0.68, sy)], c_obs[0], c_obs[1], c_obs[2], int(a_l * 0.90))
                    adapter.poly([(sx, sy - sr * 0.68), (sx + sr * 0.44, sy), (sx, sy + sr * 0.68), (sx - sr * 0.44, sy)], sc_col[0], sc_col[1], sc_col[2], a_l)
                    adapter.poly([(sx, sy - sr * 0.34), (sx + sr * 0.22, sy), (sx, sy + sr * 0.34), (sx - sr * 0.22, sy)], c_white[0], c_white[1], c_white[2], a_l)
            for vx, vy, dm, _ in sorted(v_out, key=lambda v: v[2])[-4:]:
                adapter.circle(vx, vy, 1.20, c_white[0], c_white[1], c_white[2], int(a_l * 0.92), True)
        return

    # 28. GARGANTUA SINGULARITY COLLAPSE & QUASAR RIFT (Black Hole Exclusive)
    if style == "singularity_collapse":
        is_quasar = (cr > 200 and cg < 145 and cb < 90)
        c_void = (8, 4, 14)
        c_gold = (255, 208, 118)
        c_amber = (255, 102, 22)
        c_crimson = (168, 28, 6)
        c_hot = (255, 248, 232)

        def _draw_tilted_ellipse(cx_e: float, cy_e: float, rx: float, ry: float, tilt_a: float, col: tuple[int, int, int], alpha_e: int, w_e: float, steps: int = 24) -> None:
            if alpha_e < 6 or rx < 0.5:
                return
            ca, sa = math.cos(tilt_a), math.sin(tilt_a)
            pts_e: list[tuple[float, float]] = []
            for k in range(steps):
                ang = (k / steps) * 2.0 * math.pi
                px_l = math.cos(ang) * rx
                py_l = math.sin(ang) * ry
                pts_e.append((cx_e + px_l * ca - py_l * sa, cy_e + px_l * sa + py_l * ca))
            for k in range(steps):
                p0, p1 = pts_e[k], pts_e[(k + 1) % steps]
                adapter.line(p0[0], p0[1], p1[0], p1[1], c_void[0], c_void[1], c_void[2], int(alpha_e * 0.72), w_e + 1.4)
                adapter.line(p0[0], p0[1], p1[0], p1[1], col[0], col[1], col[2], alpha_e, w_e)

        if is_quasar:
            # RIGHT-CLICK: Full Tilted Gargantua Accretion Disc + Twin Relativistic Polar Quasar Jets!
            a_r = int(250 * ((1.0 - t) ** 0.82) * opacity)
            tilt_q = -0.44 + t * 0.25
            r_eh = (5.0 + max_rad * 0.22 * math.sin(min(1.0, t * 1.1) * math.pi * 0.7)) * (1.0 - t * 0.25)
            r_disc = 10.0 + max_rad * (1.28 * ease)

            # 1. Twin Blazing Relativistic Polar Quasar Jets perpendicular to disc tilt!
            if hasattr(adapter, "poly"):
                jet_ang = tilt_q - math.pi * 0.5
                for sg in (-1.0, 1.0):
                    ja = jet_ang + (0.0 if sg > 0 else math.pi)
                    ca_j, sa_j = math.cos(ja), math.sin(ja)
                    nx_j, ny_j = -sa_j, ca_j
                    r0 = r_eh * 0.9
                    r1 = r0 + max_rad * (1.85 * (1.0 - t * 0.32))
                    hw = 2.6 * (1.0 - t * 0.55)
                    mx, my = lx + ca_j * (0.5 * (r0 + r1)), ly + sa_j * (0.5 * (r0 + r1))
                    adapter.poly(
                        [(lx + ca_j * r0, ly + sa_j * r0), (mx + nx_j * (hw + 1.3), my + ny_j * (hw + 1.3)),
                         (lx + ca_j * r1, ly + sa_j * r1), (mx - nx_j * (hw + 1.3), my - ny_j * (hw + 1.3))],
                        c_void[0], c_void[1], c_void[2], int(a_r * 0.88),
                    )
                    adapter.poly(
                        [(lx + ca_j * r0, ly + sa_j * r0), (mx + nx_j * hw, my + ny_j * hw),
                         (lx + ca_j * r1, ly + sa_j * r1), (mx - nx_j * hw, my - ny_j * hw)],
                        c_amber[0], c_amber[1], c_amber[2], a_r,
                    )
                    adapter.poly(
                        [(lx + ca_j * (r0 + 2.0), ly + sa_j * (r0 + 2.0)), (mx + nx_j * (hw * 0.45), my + ny_j * (hw * 0.45)),
                         (lx + ca_j * (r1 - 2.0), ly + sa_j * (r1 - 2.0)), (mx - nx_j * (hw * 0.45), my - ny_j * (hw * 0.45))],
                        c_hot[0], c_hot[1], c_hot[2], a_r,
                    )

            # 2. Gravitational Lensing Halo Ring + Outer & Inner Tilted Accretion Disc
            _draw_tilted_ellipse(lx, ly, r_disc * 0.82, r_disc * 0.24, tilt_q, c_amber, int(a_r * 0.85), 1.65)
            _draw_tilted_ellipse(lx, ly, r_disc * 0.56, r_disc * 0.16, tilt_q, c_gold, int(a_r * 0.94), 1.35)
            adapter.circle(lx, ly, r_eh * 1.38, c_void[0], c_void[1], c_void[2], int(a_r * 0.72), False, 2.2)
            adapter.circle(lx, ly, r_eh * 1.38, c_gold[0], c_gold[1], c_gold[2], int(a_r * 0.92), False, 1.15)

            # 3. Pitch-Black Event Horizon Void (#000000) + Razor Photon Sphere
            adapter.circle(lx, ly, r_eh, 0, 0, 0, a_r, True)
            adapter.circle(lx, ly, r_eh * 1.06, c_hot[0], c_hot[1], c_hot[2], a_r, False, 1.25)

            # 4. Orbiting Molten Tidal Shards flung outward
            for k in range(8):
                ang_s = t * 2.4 + k * (math.pi * 0.25) + _hash(k, seed_val) * 0.35
                dist_s = max_rad * (0.45 + 0.88 * (t ** 0.68))
                sx, sy = lx + math.cos(ang_s) * dist_s, ly + math.sin(ang_s) * dist_s
                col_k = c_gold if k % 2 == 0 else c_crimson
                adapter.circle(sx, sy, 2.1 * (1.0 - t * 0.45), c_void[0], c_void[1], c_void[2], int(a_r * 0.88), True)
                adapter.circle(sx, sy, 1.3 * (1.0 - t * 0.45), col_k[0], col_k[1], col_k[2], a_r, True)
        else:
            # LEFT-CLICK: Hawking Singularity Implosion + Golden Photon Lensing Pulse + Polar Needle Flash
            a_l = int(248 * ((1.0 - t) ** 0.86) * opacity)
            # Outer golden gravitational wave ring expanding cleanly
            rad_ring = 5.0 + max_rad * (0.95 * ease)
            adapter.circle(lx, ly, rad_ring, c_void[0], c_void[1], c_void[2], int(a_l * 0.78), False, 2.4)
            adapter.circle(lx, ly, rad_ring, c_amber[0], c_amber[1], c_amber[2], int(a_l * 0.90), False, 1.25)
            _draw_tilted_ellipse(lx, ly, rad_ring * 1.12, rad_ring * 0.30, -0.42 + t * 0.4, c_gold, int(a_l * 0.92), 1.20)

            # Imploding pitch-black event horizon collapsing to zero
            r_void = max(0.8, (max_rad * 0.36) * (1.0 - t * 0.88))
            adapter.circle(lx, ly, r_void, 0, 0, 0, a_l, True)
            adapter.circle(lx, ly, r_void + 0.8, c_hot[0], c_hot[1], c_hot[2], a_l, False, 1.15)

            if t < 0.38:
                fa = int(246 * (1.0 - t / 0.38) * opacity)
                fl = max_rad * (0.95 * (1.0 - t / 0.38))
                adapter.line(lx - fl, ly - fl * 0.4, lx + fl, ly + fl * 0.4, c_void[0], c_void[1], c_void[2], int(fa * 0.70), 2.1)
                adapter.line(lx - fl, ly - fl * 0.4, lx + fl, ly + fl * 0.4, c_hot[0], c_hot[1], c_hot[2], fa, 1.1)
        return
