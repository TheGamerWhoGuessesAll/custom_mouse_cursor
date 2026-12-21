import colorsys
import math
from tesseract_4d_math import EDGES_4D, FACES_4D, project_tesseract_free_fast

TRAIL_CATALOG: list[tuple[str, str]] = [
    ("laser", "Laser Dotted"),
    ("solid", "Neon Ribbon"),
    ("particles", "Cyber Sparks"),
    ("comet", "Blazing Comet"),
    ("lightning", "Tesla Arc"),
    ("dna", "DNA Helix"),
    ("rainbow", "Prismatic Spectrum"),
    ("stardust", "Twinkling Stardust"),
    ("rings", "Sonar Rings"),
    ("diamonds", "Crystal Shards"),
    ("matrix", "Digital Rain"),
    ("fireflies", "Firefly Swarm"),
    ("vortex", "Spiral Vortex"),
    ("flame", "Rising Embers"),
    ("frost", "Ice Crystals"),
    ("heartbeat", "ECG Pulse"),
    ("chevrons", "Cyber Chevrons"),
    ("constellation", "Constellation"),
    ("bubbles", "Floating Bubbles"),
    ("double_rail", "Twin Tron Rails"),
    ("glitch", "Cyber Glitch"),
    ("ribbon_wave", "Silk Wave"),
    ("confetti", "Prism Confetti"),
    ("none", "Off"),
]


def _hash(idx: int, seed: float = 0.0) -> float:
    x = math.sin(idx * 127.1 + seed * 311.7) * 43758.5453123
    return x - math.floor(x)


def _hsv_rgb(h: float, s: float = 0.92, v: float = 1.0) -> tuple[int, int, int]:
    r, g, b = colorsys.hsv_to_rgb(h % 1.0, s, v)
    return (int(r * 255), int(g * 255), int(b * 255))


def _mix(c1: tuple[int, int, int], c2: tuple[int, int, int], t: float) -> tuple[int, int, int]:
    u = max(0.0, min(1.0, t))
    return (
        int(c1[0] * (1.0 - u) + c2[0] * u),
        int(c1[1] * (1.0 - u) + c2[1] * u),
        int(c1[2] * (1.0 - u) + c2[2] * u),
    )


def _brighten(c: tuple[int, int, int], add: int = 85) -> tuple[int, int, int]:
    return (min(255, c[0] + add), min(255, c[1] + add), min(255, c[2] + add))


def _complement(c: tuple[int, int, int], shift: float = 0.36) -> tuple[int, int, int]:
    h, s, v = colorsys.rgb_to_hsv(c[0] / 255.0, c[1] / 255.0, c[2] / 255.0)
    return _hsv_rgb(h + shift, max(0.75, s), max(0.92, v))


def _smooth_spline(pts: list, sub: int = 2) -> list[tuple[float, float, float]]:
    """Fast Catmull-Rom subdivision so every curve/ribbon is butter-smooth."""
    n = len(pts)
    if n < 3 or sub <= 1:
        return [(float(p[0]), float(p[1]), float(p[2])) for p in pts]
    out: list[tuple[float, float, float]] = []
    for i in range(n - 1):
        p0 = pts[max(0, i - 1)]
        p1 = pts[i]
        p2 = pts[i + 1]
        p3 = pts[min(n - 1, i + 2)]
        for s in range(sub):
            t = s / sub
            t2 = t * t
            t3 = t2 * t
            x = 0.5 * (
                (2.0 * p1[0])
                + (-p0[0] + p2[0]) * t
                + (2.0 * p0[0] - 5.0 * p1[0] + 4.0 * p2[0] - p3[0]) * t2
                + (-p0[0] + 3.0 * p1[0] - 3.0 * p2[0] + p3[0]) * t3
            )
            y = 0.5 * (
                (2.0 * p1[1])
                + (-p0[1] + p2[1]) * t
                + (2.0 * p0[1] - 5.0 * p1[1] + 4.0 * p2[1] - p3[1]) * t2
                + (-p0[1] + 3.0 * p1[1] - 3.0 * p2[1] + p3[1]) * t3
            )
            tm = p1[2] + (p2[2] - p1[2]) * t
            out.append((x, y, tm))
    out.append((float(pts[-1][0]), float(pts[-1][1]), float(pts[-1][2])))
    return out


def _segment_normal(pts: list, i: int) -> tuple[float, float, float, float]:
    n = len(pts)
    if i <= 0:
        dx, dy = pts[1][0] - pts[0][0], pts[1][1] - pts[0][1]
    elif i >= n - 1:
        dx, dy = pts[n - 1][0] - pts[n - 2][0], pts[n - 1][1] - pts[n - 2][1]
    else:
        dx, dy = pts[i + 1][0] - pts[i - 1][0], pts[i + 1][1] - pts[i - 1][1]
    L = math.hypot(dx, dy) + 1e-6
    tx, ty = dx / L, dy / L
    return tx, ty, -ty, tx


def _glow_line(adapter, x0, y0, x1, y1, col, core_col, a: int, w: float):
    """3-pass AAA neon stroke: subtle contrast halo -> rich color bloom -> crisp bright core."""
    if a < 6:
        return
    adapter.line(x0, y0, x1, y1, 4, 8, 18, int(a * 0.30), w + 4.2)
    adapter.line(x0, y0, x1, y1, col[0], col[1], col[2], int(a * 0.42), w + 3.0)
    adapter.line(x0, y0, x1, y1, col[0], col[1], col[2], int(a * 0.90), w + 0.6)
    adapter.line(x0, y0, x1, y1, core_col[0], core_col[1], core_col[2], a, max(1.0, w * 0.48))


def _glow_orb(adapter, cx, cy, rad, col, core_col, a: int):
    if a < 6 or rad <= 0.2:
        return
    adapter.circle(cx, cy, rad + 2.6, col[0], col[1], col[2], int(a * 0.26), True)
    adapter.circle(cx, cy, rad + 1.0, 4, 8, 18, int(a * 0.38), True)
    adapter.circle(cx, cy, rad, col[0], col[1], col[2], a, True)
    adapter.circle(cx, cy, max(0.8, rad * 0.48), core_col[0], core_col[1], core_col[2], a, True)


def draw_trail(
    adapter,
    pts: list,
    ox: float,
    oy: float,
    now: float,
    style: str,
    color: tuple[int, int, int],
    max_age: float,
    opacity: float,
):
    """
    AAA multi-layer trail renderer for all 23 styles.
    Uses Catmull-Rom smoothing, atmospheric bloom halos, specular cores, and crisp dark contrast backing.
    """
    if style == "none" or len(pts) < 2:
        return

    tr, tg, tb = color
    core = _brighten(color, 110)
    comp = _complement(color, 0.36)
    n = len(pts)

    # 1. LASER DOTTED (hairline targeting beam + glowing precision nodes + bloom)
    if style == "laser":
        sp = _smooth_spline(pts, sub=2)
        for i in range(len(sp) - 1):
            x0, y0, t0 = sp[i]
            x1, y1, t1 = sp[i + 1]
            life = max(0.0, 1.0 - (now - 0.5 * (t0 + t1)) / max_age)
            a = int(245 * life * opacity)
            if a < 8:
                continue
            # Faint precision guide beam connecting laser beads
            adapter.line(x0 - ox, y0 - oy, x1 - ox, y1 - oy, tr, tg, tb, int(a * 0.32), 1.3)
            dist = math.hypot(x1 - x0, y1 - y0)
            steps = max(1, int(dist // 8.0))
            rad = 1.4 + 1.6 * life
            for s_i in range(steps):
                u = s_i / steps
                px = (x0 + (x1 - x0) * u) - ox
                py = (y0 + (y1 - y0) * u) - oy
                _glow_orb(adapter, px, py, rad, color, core, a)
        return

    # 2. NEON RIBBON (butter-smooth Catmull-Rom 3-layer lightsaber plasma ribbon)
    if style == "solid":
        sp = _smooth_spline(pts, sub=3)
        for i in range(len(sp) - 1):
            x0, y0, t0 = sp[i]
            x1, y1, t1 = sp[i + 1]
            life = max(0.0, 1.0 - (now - 0.5 * (t0 + t1)) / max_age)
            a = int(248 * (life ** 0.9) * opacity)
            if a < 8:
                continue
            w = 1.0 + 4.4 * (life ** 1.35)
            _glow_line(adapter, x0 - ox, y0 - oy, x1 - ox, y1 - oy, color, core, a, w)
        return

    # 3. CYBER SPARKS (directional high-velocity sparks with glowing tails & cores)
    if style == "particles":
        for i, (px, py, pt_t) in enumerate(pts):
            life = max(0.0, 1.0 - (now - pt_t) / max_age)
            age_u = 1.0 - life
            a = int(245 * life * opacity)
            if a < 8:
                continue
            seed = int(pt_t * 380) + i * 7
            ang = _hash(seed, 1.0) * 6.283
            spd = 8.0 + 18.0 * _hash(seed, 2.0)
            cx = px - ox + math.cos(ang) * spd * age_u
            cy = py - oy + math.sin(ang) * spd * age_u + age_u * age_u * 10.0
            tail_x = cx - math.cos(ang) * (5.5 * life)
            tail_y = cy - math.sin(ang) * (5.5 * life)
            scol = color if (i % 3 != 0) else comp
            adapter.line(tail_x, tail_y, cx, cy, scol[0], scol[1], scol[2], int(a * 0.78), 1.8)
            _glow_orb(adapter, cx, cy, 1.4 + 2.0 * life, scol, (255, 255, 255), a)
        return

    # 4. BLAZING COMET (silky spline incandescent fireball head + dual slipstream wake + trailing sparks)
    if style == "comet":
        sp = _smooth_spline(pts, sub=3)
        for i in range(len(sp) - 1):
            x0, y0, t0 = sp[i]
            x1, y1, t1 = sp[i + 1]
            life = max(0.0, 1.0 - (now - 0.5 * (t0 + t1)) / max_age)
            a = int(248 * (life ** 1.05) * opacity)
            if a < 8:
                continue
            w = 0.8 + 8.5 * (life ** 1.75)
            tail_col = _mix(comp, color, life ** 0.7)
            adapter.line(x0 - ox, y0 - oy, x1 - ox, y1 - oy, tail_col[0], tail_col[1], tail_col[2], int(a * 0.28), w + 5.5)
            adapter.line(x0 - ox, y0 - oy, x1 - ox, y1 - oy, tail_col[0], tail_col[1], tail_col[2], int(a * 0.75), w + 1.4)
            adapter.line(x0 - ox, y0 - oy, x1 - ox, y1 - oy, 245, 252, 255, a, max(1.0, w * 0.45))
        for i in range(0, n - 1):
            px, py, pt_t = pts[i]
            life = max(0.0, 1.0 - (now - pt_t) / max_age)
            a = int(235 * life * opacity)
            if a < 10:
                continue
            seed = int(pt_t * 600) + i
            ex = px - ox + (_hash(seed, 1.0) - 0.5) * 22.0 * (1.0 - life)
            ey = py - oy + (_hash(seed, 2.0) - 0.5) * 22.0 * (1.0 - life)
            _glow_orb(adapter, ex, ey, 1.1 + 1.5 * life, color, (255, 255, 255), a)
        hx, hy, _ = pts[-1]
        adapter.circle(hx - ox, hy - oy, 11.5, tr, tg, tb, int(75 * opacity), True)
        adapter.circle(hx - ox, hy - oy, 6.8, core[0], core[1], core[2], int(165 * opacity), True)
        adapter.circle(hx - ox, hy - oy, 3.6, 255, 255, 255, int(245 * opacity), True)
        return

    # 5. TESLA ARC (high-voltage crackling lightning bolt + forked offshoot branches + ionized bloom)
    if style == "lightning":
        tick = int(now * 26.0)
        prev_x, prev_y = pts[0][0] - ox, pts[0][1] - oy
        for i in range(1, n):
            px, py, pt_t = pts[i]
            life = max(0.0, 1.0 - (now - pt_t) / max_age)
            a = int(250 * life * opacity)
            _, _, nx, ny = _segment_normal(pts, i)
            jit = (_hash(i + tick * 13, 3.0) - 0.5) * 22.0 * (0.35 + 0.65 * life) if i < n - 1 else 0.0
            cx, cy = px - ox + nx * jit, py - oy + ny * jit
            if a > 8:
                # Ionized wide bloom + razor white-hot arc
                adapter.line(prev_x, prev_y, cx, cy, tr, tg, tb, int(a * 0.28), 7.0)
                adapter.line(prev_x, prev_y, cx, cy, 4, 8, 18, int(a * 0.45), 4.4)
                adapter.line(prev_x, prev_y, cx, cy, tr, tg, tb, int(a * 0.92), 2.8)
                adapter.line(prev_x, prev_y, cx, cy, 248, 253, 255, a, 1.3)
                # Crackling forked offshoot branch on alternating nodes
                if i % 3 == 1 and life > 0.25:
                    b_ang = _hash(i + tick * 19, 4.0) * 6.283
                    b_len = (10.0 + 14.0 * _hash(i + tick * 7, 5.0)) * life
                    mx = cx + math.cos(b_ang) * b_len * 0.55 + (_hash(i + tick, 6.0) - 0.5) * 6.0
                    my = cy + math.sin(b_ang) * b_len * 0.55 + (_hash(i + tick, 7.0) - 0.5) * 6.0
                    ex = cx + math.cos(b_ang) * b_len
                    ey = cy + math.sin(b_ang) * b_len
                    adapter.line(cx, cy, mx, my, tr, tg, tb, int(a * 0.75), 1.8)
                    adapter.line(cx, cy, mx, my, 240, 252, 255, int(a * 0.85), 1.0)
                    adapter.line(mx, my, ex, ey, tr, tg, tb, int(a * 0.55), 1.2)
            prev_x, prev_y = cx, cy
        return

    # 6. DNA DOUBLE HELIX (3D depth-cued braided strands + glowing nucleotide base-pair rungs)
    if style == "dna":
        sp = _smooth_spline(pts, sub=2)
        m = len(sp)
        s1, s2 = [], []
        for i, (px, py, pt_t) in enumerate(sp):
            life = max(0.0, 1.0 - (now - pt_t) / max_age)
            _, _, nx, ny = _segment_normal(sp, i)
            ph = i * 0.48 - now * 9.0
            depth = math.cos(ph)  # +1 front, -1 back
            amp = (4.0 + 9.0 * life) * math.sin(ph)
            s1.append((px - ox + nx * amp, py - oy + ny * amp, life, depth))
            s2.append((px - ox - nx * amp, py - oy - ny * amp, life, -depth))
        for i in range(m - 1):
            x0, y0, l0, d0 = s1[i]
            x1, y1, l1, _ = s1[i + 1]
            u0, v0, _, _ = s2[i]
            u1, v1, _, _ = s2[i + 1]
            a_base = int(245 * (0.5 * (l0 + l1)) * opacity)
            if a_base < 8:
                continue
            if i % 3 == 0:
                adapter.line(x0, y0, u0, v0, 225, 245, 255, int(a_base * 0.55), 1.4)
                adapter.circle(x0, y0, 2.1, core[0], core[1], core[2], int(a_base * 0.9), True)
                adapter.circle(u0, v0, 2.1, 255, 230, 255, int(a_base * 0.9), True)
            # Draw back strand first, front strand on top with brighter bloom
            a1 = int(a_base * (0.62 + 0.38 * max(0.0, d0)))
            a2 = int(a_base * (0.62 + 0.38 * max(0.0, -d0)))
            w1 = 1.6 + 1.6 * max(0.0, d0)
            w2 = 1.6 + 1.6 * max(0.0, -d0)
            if d0 >= 0:
                _glow_line(adapter, u0, v0, u1, v1, comp, _brighten(comp, 90), a2, w2)
                _glow_line(adapter, x0, y0, x1, y1, color, core, a1, w1)
            else:
                _glow_line(adapter, x0, y0, x1, y1, color, core, a1, w1)
                _glow_line(adapter, u0, v0, u1, v1, comp, _brighten(comp, 90), a2, w2)
        return

    # 7. PRISMATIC SPECTRUM (silky Catmull-Rom multi-layer rainbow bloom + prism glitter)
    if style == "rainbow":
        sp = _smooth_spline(pts, sub=3)
        for i in range(len(sp) - 1):
            x0, y0, t0 = sp[i]
            x1, y1, t1 = sp[i + 1]
            life = max(0.0, 1.0 - (now - 0.5 * (t0 + t1)) / max_age)
            a = int(248 * life * opacity)
            if a < 8:
                continue
            rcol = _hsv_rgb(now * 0.85 + i * 0.028, 0.94, 1.0)
            w = 1.6 + 4.2 * (life ** 1.2)
            _glow_line(adapter, x0 - ox, y0 - oy, x1 - ox, y1 - oy, rcol, _brighten(rcol, 110), a, w)
        for i in range(0, n, 2):
            px, py, pt_t = pts[i]
            life = max(0.0, 1.0 - (now - pt_t) / max_age)
            a = int(225 * life * opacity)
            if a > 12:
                seed = int(pt_t * 500) + i
                gx = px - ox + (_hash(seed, 1.0) - 0.5) * 18.0
                gy = py - oy + (_hash(seed, 2.0) - 0.5) * 18.0
                adapter.circle(gx, gy, 1.4, 255, 255, 255, a, True)
        return

    # 8. TWINKLING STARDUST (8-point tapered diamond star flares + soft halo + micro-glitter)
    if style == "stardust":
        for i, (px, py, pt_t) in enumerate(pts):
            life = max(0.0, 1.0 - (now - pt_t) / max_age)
            tw = 0.45 + 0.55 * abs(math.sin(now * 13.0 + i * 1.9))
            a = int(248 * life * tw * opacity)
            if a < 8:
                continue
            seed = int(pt_t * 500) + i
            sx = px - ox + (_hash(seed, 4.0) - 0.5) * 24.0 * (1.0 - life * 0.4)
            sy = py - oy + (_hash(seed, 5.0) - 0.5) * 24.0 * (1.0 - life * 0.4)
            scol = color if (i % 3 != 0) else comp
            arm = 3.5 + 7.5 * life * tw
            diag = arm * 0.48
            # Soft atmospheric star halo
            adapter.circle(sx, sy, arm * 0.65, scol[0], scol[1], scol[2], int(a * 0.25), True)
            # Primary 4 spikes + diagonal 4 micro-spikes
            for dx_s, dy_s, w_s in ((arm, 0, 1.8), (0, arm, 1.8), (diag, diag, 1.1), (diag, -diag, 1.1)):
                adapter.line(sx - dx_s, sy - dy_s, sx + dx_s, sy + dy_s, 4, 8, 18, int(a * 0.42), w_s + 1.5)
                adapter.line(sx - dx_s, sy - dy_s, sx + dx_s, sy + dy_s, scol[0], scol[1], scol[2], a, w_s)
            adapter.circle(sx, sy, 2.0 * life + 0.8, 255, 255, 255, a, True)
        return

    # 9. SONAR RINGS (double concentric harmonic echo waves + soft pulse fill + core ping)
    if style == "rings":
        for i in range(0, n, 2):
            px, py, pt_t = pts[i]
            life = max(0.0, 1.0 - (now - pt_t) / max_age)
            age_u = 1.0 - life
            a = int(242 * (life ** 1.15) * opacity)
            if a < 8:
                continue
            rad = 3.0 + 18.0 * age_u
            cx, cy = px - ox, py - oy
            adapter.circle(cx, cy, rad, tr, tg, tb, int(a * 0.14), True)
            adapter.circle(cx, cy, rad, 4, 8, 18, int(a * 0.45), False, 3.2)
            adapter.circle(cx, cy, rad, tr, tg, tb, a, False, 1.8)
            if rad > 7.5:
                adapter.circle(cx, cy, rad * 0.60, core[0], core[1], core[2], int(a * 0.72), False, 1.2)
            adapter.circle(cx, cy, 1.6 * life + 0.6, 255, 255, 255, int(a * 0.85), True)
        return

    # 10. CRYSTAL SHARDS (3D faceted spinning diamond gems with internal facet cross + glint)
    if style == "diamonds":
        for i in range(0, n, 2):
            px, py, pt_t = pts[i]
            life = max(0.0, 1.0 - (now - pt_t) / max_age)
            a = int(245 * life * opacity)
            if a < 8:
                continue
            cx, cy = px - ox, py - oy
            rot = now * 4.2 + i * 0.65
            r_long = 3.5 + 6.5 * life
            r_short = r_long * 0.62
            scol = color if (i % 3 != 0) else comp
            pts_d = [
                (cx + math.cos(rot) * r_long, cy + math.sin(rot) * r_long),
                (cx + math.cos(rot + math.pi * 0.5) * r_short, cy + math.sin(rot + math.pi * 0.5) * r_short),
                (cx - math.cos(rot) * r_long, cy - math.sin(rot) * r_long),
                (cx - math.cos(rot + math.pi * 0.5) * r_short, cy - math.sin(rot + math.pi * 0.5) * r_short),
            ]
            # Soft crystal glow backing
            adapter.circle(cx, cy, r_short * 1.15, scol[0], scol[1], scol[2], int(a * 0.25), True)
            for k in range(4):
                x0, y0 = pts_d[k]
                x1, y1 = pts_d[(k + 1) % 4]
                adapter.line(x0, y0, x1, y1, 4, 8, 18, int(a * 0.48), 3.2)
                adapter.line(x0, y0, x1, y1, scol[0], scol[1], scol[2], a, 1.7)
            # Internal crystal facet lines + specular heart
            adapter.line(pts_d[0][0], pts_d[0][1], pts_d[2][0], pts_d[2][1], core[0], core[1], core[2], int(a * 0.72), 1.1)
            adapter.line(pts_d[1][0], pts_d[1][1], pts_d[3][0], pts_d[3][1], core[0], core[1], core[2], int(a * 0.55), 1.0)
            adapter.circle(cx, cy, 1.7, 255, 255, 255, a, True)
        return

    # 11. DIGITAL RAIN / MATRIX (vertical cascading code streaks with blazing droplet heads!)
    if style == "matrix":
        for i in range(0, n, 2):
            px, py, pt_t = pts[i]
            life = max(0.0, 1.0 - (now - pt_t) / max_age)
            age_u = 1.0 - life
            a = int(245 * life * opacity)
            if a < 8:
                continue
            seed = int(pt_t * 300) + i
            drop = age_u * age_u * 44.0
            sx = px - ox + (_hash(seed, 6.0) - 0.5) * 16.0
            head_y = py - oy + drop
            sz = 2.6 + 2.2 * life
            # Vertical stacked fading digital code tail (4 blocks above the head)
            for blk in range(4):
                by = head_y - blk * (sz + 2.2)
                ab = int(a * (1.0 - blk * 0.23))
                if ab < 8:
                    continue
                is_head = (blk == 0)
                c_blk = (235, 255, 245) if is_head else (tr, tg, tb)
                adapter.rect(sx - sz * 0.5 - 1, by - sz * 0.5 - 1, sz + 2, sz + 2, 4, 8, 18, int(ab * 0.45))
                adapter.rect(sx - sz * 0.5, by - sz * 0.5, sz, sz * 0.85, c_blk[0], c_blk[1], c_blk[2], ab)
        return

    # 12. FIREFLY SWARM (warm bioluminescent multi-ring orbs weaving with glowing micro-trails)
    if style == "fireflies":
        for i, (px, py, pt_t) in enumerate(pts):
            life = max(0.0, 1.0 - (now - pt_t) / max_age)
            pulse = 0.55 + 0.45 * math.sin(now * 10.0 + i * 1.5)
            a = int(248 * life * pulse * opacity)
            if a < 8:
                continue
            ang = now * 4.2 + i * 1.7
            ox_f = math.sin(ang) * 15.0 * (1.0 - life * 0.35)
            oy_f = math.sin(ang * 2.0) * 9.0 * (1.0 - life * 0.35)
            cx, cy = px - ox + ox_f, py - oy + oy_f
            # Subtle wing-flutter wake
            tx = px - ox + math.sin(ang - 0.35) * 15.0 * (1.0 - life * 0.35)
            ty = py - oy + math.sin((ang - 0.35) * 2.0) * 9.0 * (1.0 - life * 0.35)
            warm = _mix(color, (255, 210, 45), 0.78)
            adapter.line(tx, ty, cx, cy, warm[0], warm[1], warm[2], int(a * 0.55), 1.6)
            adapter.circle(cx, cy, 8.5 * life + 2.5, warm[0], warm[1], warm[2], int(a * 0.28), True)
            adapter.circle(cx, cy, 4.2 * life + 1.4, warm[0], warm[1], warm[2], int(a * 0.78), True)
            adapter.circle(cx, cy, 2.0 * life + 0.9, 255, 255, 230, a, True)
        return

    # 13. SPIRAL VORTEX (twin counter-spiraling luminous ribbons + orbiting plasma beads)
    if style == "vortex":
        sp = _smooth_spline(pts, sub=2)
        m = len(sp)
        prev_a = None
        prev_b = None
        for i, (px, py, pt_t) in enumerate(sp):
            life = max(0.0, 1.0 - (now - pt_t) / max_age)
            a = int(245 * life * opacity)
            rad_orb = 2.5 + 12.5 * (1.0 - life)
            ang = now * 13.0 + i * 0.60
            ax, ay = px - ox + math.cos(ang) * rad_orb, py - oy + math.sin(ang) * rad_orb
            bx, by = px - ox - math.cos(ang) * rad_orb, py - oy - math.sin(ang) * rad_orb
            if prev_a is not None and a > 8:
                _glow_line(adapter, prev_a[0], prev_a[1], ax, ay, color, core, int(a * 0.85), 1.6)
                _glow_line(adapter, prev_b[0], prev_b[1], bx, by, comp, _brighten(comp, 90), int(a * 0.72), 1.3)
            if i % 4 == 0 and a > 12:
                _glow_orb(adapter, ax, ay, 1.8 + 1.5 * life, color, (255, 255, 255), a)
            prev_a, prev_b = (ax, ay), (bx, by)
        return

    # 14. RISING EMBERS / FLAME (volumetric glowing fire tongues + white-gold core + flying sparks)
    if style == "flame":
        for i, (px, py, pt_t) in enumerate(pts):
            life = max(0.0, 1.0 - (now - pt_t) / max_age)
            age_u = 1.0 - life
            a = int(245 * (life ** 0.95) * opacity)
            if a < 8:
                continue
            seed = int(pt_t * 420) + i
            rise = age_u * 30.0
            sway = math.sin(now * 14.0 + i * 0.9) * 6.5 * age_u + (_hash(seed, 7.0) - 0.5) * 6.0
            cx, cy = px - ox + sway, py - oy - rise
            outer_c = _mix((255, 130, 20), (220, 25, 10), age_u)
            mid_c = _mix((255, 245, 150), (255, 85, 15), age_u ** 0.75)
            r = 2.4 + 6.2 * life
            # Flickering tapered flame tongue + glowing ember core + flying spark
            tip_y = cy - (6.0 + 10.0 * life)
            adapter.line(cx, cy + r * 0.4, cx + sway * 0.25, tip_y, outer_c[0], outer_c[1], outer_c[2], int(a * 0.35), r * 1.45)
            adapter.line(cx, cy + r * 0.2, cx + sway * 0.15, tip_y + 3.0, mid_c[0], mid_c[1], mid_c[2], int(a * 0.82), r * 0.85)
            adapter.circle(cx, cy + r * 0.1, r * 0.45, 255, 255, 220, a, True)
            if i % 2 == 0:
                ex = cx + (_hash(seed, 8.0) - 0.5) * 20.0
                ey = tip_y - 6.0 * age_u - 2.0
                adapter.circle(ex, ey, 1.4, 255, 235, 130, int(a * 0.95), True)
        return

    # 15. ICE CRYSTALS / FROST (true 6-arm dendritic snowflakes with 12 side barbs + frost mist)
    if style == "frost":
        for i in range(0, n, 2):
            px, py, pt_t = pts[i]
            life = max(0.0, 1.0 - (now - pt_t) / max_age)
            age_u = 1.0 - life
            a = int(245 * life * opacity)
            if a < 8:
                continue
            cx = px - ox + math.sin(i * 1.5 + now * 3.0) * 7.5 * age_u
            cy = py - oy + age_u * 16.0
            arm = 3.5 + 6.5 * life
            rot = now * 1.6 + i
            adapter.circle(cx, cy, arm * 0.85, tr, tg, tb, int(a * 0.20), True)
            for k in range(6):
                ang = rot + k * (math.pi / 3.0)
                ca, sa = math.cos(ang), math.sin(ang)
                ex, ey = cx + ca * arm, cy + sa * arm
                adapter.line(cx, cy, ex, ey, 4, 8, 18, int(a * 0.42), 2.6)
                adapter.line(cx, cy, ex, ey, core[0], core[1], core[2], a, 1.4)
                # Angled dendritic frost barbs
                if arm > 5.0:
                    bx, by = cx + ca * arm * 0.62, cy + sa * arm * 0.62
                    bl = arm * 0.32
                    for side in (-0.75, 0.75):
                        ba = ang + side
                        adapter.line(bx, by, bx + math.cos(ba) * bl, by + math.sin(ba) * bl, tr, tg, tb, int(a * 0.9), 1.1)
            adapter.circle(cx, cy, 1.6, 255, 255, 255, a, True)
        return

    # 16. ECG PULSE WAVE (realistic sharp P-Q-R-S-T oscilloscope spike trace + phosphor bloom + scanner dot)
    if style == "heartbeat":
        sp = _smooth_spline(pts, sub=2)
        prev = None
        pattern_h = (0.0, 0.0, 2.5, -3.5, 16.0, -11.5, 4.5, 0.0)
        for i, (px, py, pt_t) in enumerate(sp):
            life = max(0.0, 1.0 - (now - pt_t) / max_age)
            _, _, nx, ny = _segment_normal(sp, i)
            spike = pattern_h[i % len(pattern_h)] * (0.45 + 0.55 * life)
            cx, cy = px - ox + nx * spike, py - oy + ny * spike
            a = int(248 * life * opacity)
            if prev is not None and a > 8:
                _glow_line(adapter, prev[0], prev[1], cx, cy, color, core, a, 2.0)
            prev = (cx, cy)
        if prev is not None:
            _glow_orb(adapter, prev[0], prev[1], 3.2, color, (255, 255, 255), int(245 * opacity))
        return

    # 17. CYBER CHEVRONS (nested double holographic boost >>> arrows + slipstream rails)
    if style == "chevrons":
        for i in range(1, n, 2):
            px, py, pt_t = pts[i]
            life = max(0.0, 1.0 - (now - pt_t) / max_age)
            a = int(248 * life * opacity)
            if a < 8:
                continue
            tx, ty, nx, ny = _segment_normal(pts, i)
            cx, cy = px - ox, py - oy
            sz = 5.0 + 6.5 * life
            for scale, col_c, w_c, a_mul in ((1.0, color, 2.2, 1.0), (0.58, core, 1.4, 0.85)):
                s = sz * scale
                tip_x, tip_y = cx - tx * (sz * (1.0 - scale) * 0.85), cy - ty * (sz * (1.0 - scale) * 0.85)
                bx, by = tip_x - tx * s, tip_y - ty * s
                lx, ly = bx + nx * s * 0.9, by + ny * s * 0.9
                rx, ry = bx - nx * s * 0.9, by - ny * s * 0.9
                aa = int(a * a_mul)
                adapter.line(lx, ly, tip_x, tip_y, 4, 8, 18, int(aa * 0.45), w_c + 2.0)
                adapter.line(rx, ry, tip_x, tip_y, 4, 8, 18, int(aa * 0.45), w_c + 2.0)
                adapter.line(lx, ly, tip_x, tip_y, col_c[0], col_c[1], col_c[2], aa, w_c)
                adapter.line(rx, ry, tip_x, tip_y, col_c[0], col_c[1], col_c[2], aa, w_c)
        return

    # 18. STAR CONSTELLATION (luminous star flares + multi-pass glowing constellation filaments)
    if style == "constellation":
        nodes = []
        for i in range(0, n, 2):
            px, py, pt_t = pts[i]
            life = max(0.0, 1.0 - (now - pt_t) / max_age)
            seed = int(pt_t * 260) + i
            nx_p = px - ox + (_hash(seed, 8.0) - 0.5) * 28.0
            ny_p = py - oy + (_hash(seed, 9.0) - 0.5) * 28.0
            nodes.append((nx_p, ny_p, life))
        for i in range(len(nodes)):
            x0, y0, l0 = nodes[i]
            for j in range(i + 1, min(len(nodes), i + 5)):
                x1, y1, l1 = nodes[j]
                d = math.hypot(x1 - x0, y1 - y0)
                if d < 75.0:
                    a_l = int(200 * min(l0, l1) * (1.0 - d / 85.0) * opacity)
                    if a_l > 8:
                        adapter.line(x0, y0, x1, y1, tr, tg, tb, int(a_l * 0.38), 3.0)
                        adapter.line(x0, y0, x1, y1, core[0], core[1], core[2], a_l, 1.2)
            a_n = int(248 * l0 * opacity)
            if a_n > 8:
                arm = 3.2 + 2.5 * l0
                adapter.line(x0 - arm, y0, x0 + arm, y0, tr, tg, tb, int(a_n * 0.75), 1.1)
                adapter.line(x0, y0 - arm, x0, y0 + arm, tr, tg, tb, int(a_n * 0.75), 1.1)
                _glow_orb(adapter, x0, y0, 2.0 + 1.2 * l0, color, (255, 255, 255), a_n)
        return

    # 19. FLOATING BUBBLES (iridescent dual-rim soap/plasma bubbles + glossy specular highlight)
    if style == "bubbles":
        for i in range(0, n, 2):
            px, py, pt_t = pts[i]
            life = max(0.0, 1.0 - (now - pt_t) / max_age)
            age_u = 1.0 - life
            a = int(235 * life * opacity)
            if a < 8:
                continue
            seed = int(pt_t * 300) + i
            cx = px - ox + math.sin(now * 5.0 + i) * 7.5 * age_u + (_hash(seed, 10.0) - 0.5) * 10.0
            cy = py - oy - age_u * 26.0
            r = 3.8 + 5.2 * (0.4 + 0.6 * age_u)
            # Soft translucent fill + iridescent shifted rims + crisp top-left glossy highlight
            adapter.circle(cx, cy, r, tr, tg, tb, int(a * 0.22), True)
            adapter.circle(cx - 0.8, cy - 0.8, r, tr, tg, tb, int(a * 0.85), False, 1.5)
            adapter.circle(cx + 0.8, cy + 0.8, r, comp[0], comp[1], comp[2], int(a * 0.75), False, 1.3)
            adapter.circle(cx - r * 0.34, cy - r * 0.34, max(1.2, r * 0.25), 255, 255, 255, a, True)
            adapter.circle(cx + r * 0.28, cy + r * 0.30, max(0.8, r * 0.12), 255, 255, 255, int(a * 0.7), True)
        return

    # 20. TWIN TRON RAILS (silky parallel light-cycle tracks + energy cross-bridges + central plasma wake)
    if style == "double_rail":
        sp = _smooth_spline(pts, sub=2)
        m = len(sp)
        gap = 6.2
        for i in range(m - 1):
            x0, y0, t0 = sp[i]
            x1, y1, t1 = sp[i + 1]
            life = max(0.0, 1.0 - (now - 0.5 * (t0 + t1)) / max_age)
            a = int(245 * life * opacity)
            if a < 8:
                continue
            _, _, nx0, ny0 = _segment_normal(sp, i)
            _, _, nx1, ny1 = _segment_normal(sp, i + 1)
            lx0, ly0 = x0 - ox + nx0 * gap, y0 - oy + ny0 * gap
            lx1, ly1 = x1 - ox + nx1 * gap, y1 - oy + ny1 * gap
            rx0, ry0 = x0 - ox - nx0 * gap, y0 - oy - ny0 * gap
            rx1, ry1 = x1 - ox - nx1 * gap, y1 - oy - ny1 * gap
            # Central faint energy wake + glowing cross-bridges every 4th segment
            adapter.line(x0 - ox, y0 - oy, x1 - ox, y1 - oy, tr, tg, tb, int(a * 0.22), gap * 1.4)
            if i % 4 == 0:
                adapter.line(lx0, ly0, rx0, ry0, comp[0], comp[1], comp[2], int(a * 0.65), 1.3)
            _glow_line(adapter, lx0, ly0, lx1, ly1, color, core, a, 2.0)
            _glow_line(adapter, rx0, ry0, rx1, ry1, color, core, a, 2.0)
        return

    # 21. CYBER GLITCH (cinematic datamosh RGB-split scanline blocks + vertical sync tear + pixel static)
    if style == "glitch":
        tick = int(now * 24.0)
        for i in range(0, n, 2):
            px, py, pt_t = pts[i]
            life = max(0.0, 1.0 - (now - pt_t) / max_age)
            a = int(245 * life * opacity)
            if a < 8:
                continue
            h1 = _hash(i + tick * 7, 11.0)
            w_bar = 10.0 + 24.0 * h1 * life
            h_bar = 1.8 + 2.2 * _hash(i + tick * 3, 15.0)
            jx = (_hash(i + tick * 11, 12.0) - 0.5) * 22.0
            cx, cy = px - ox + jx, py - oy
            adapter.rect(cx - w_bar * 0.5 - 4, cy - h_bar * 0.5 - 1, w_bar, h_bar, 255, 25, 95, int(a * 0.85))
            adapter.rect(cx - w_bar * 0.5 + 4, cy - h_bar * 0.5 + 1, w_bar, h_bar, 0, 238, 255, int(a * 0.85))
            adapter.rect(cx - w_bar * 0.5, cy - h_bar * 0.5, w_bar * 0.65, h_bar * 0.8, 255, 255, 255, a)
            if h1 > 0.65:
                # Crisp micro-static pixel artifact
                adapter.rect(cx + w_bar * 0.4, cy - 6.0, 3.0, 3.0, tr, tg, tb, int(a * 0.9))
        return

    # 22. SILK SINE WAVE (3 braided phase-shifted translucent silk ribbons on smooth spline)
    if style == "ribbon_wave":
        sp = _smooth_spline(pts, sub=3)
        for strand_idx, (ph_off, amp_s, col_s, a_mul, w_s) in enumerate((
            (0.0, 10.5, color, 1.0, 2.4),
            (2.1, 8.0, comp, 0.78, 1.8),
            (4.2, 5.5, core, 0.65, 1.2),
        )):
            prev = None
            for i, (px, py, pt_t) in enumerate(sp):
                life = max(0.0, 1.0 - (now - pt_t) / max_age)
                _, _, nx, ny = _segment_normal(sp, i)
                wave = math.sin(i * 0.35 - now * 11.0 + ph_off) * amp_s * (1.0 - life * 0.3)
                cx, cy = px - ox + nx * wave, py - oy + ny * wave
                a = int(245 * life * a_mul * opacity)
                if prev is not None and a > 8:
                    _glow_line(adapter, prev[0], prev[1], cx, cy, col_s, _brighten(col_s, 95), a, w_s * (0.4 + 0.6 * life))
                prev = (cx, cy)
        return

    # 23. PRISM CONFETTI (tumbling 3D-foreshortened metallic confetti strips + bright glitter glints)
    if style == "confetti":
        for i, (px, py, pt_t) in enumerate(pts):
            life = max(0.0, 1.0 - (now - pt_t) / max_age)
            age_u = 1.0 - life
            a = int(248 * life * opacity)
            if a < 8:
                continue
            seed = int(pt_t * 450) + i
            rcol = _hsv_rgb(_hash(seed, 13.0), 0.92, 1.0)
            cx = px - ox + (_hash(seed, 14.0) - 0.5) * 30.0 * age_u
            cy = py - oy + age_u * 22.0 + (_hash(seed, 15.0) - 0.5) * 16.0 * age_u
            ang = now * 8.5 + seed
            spin_w = 1.6 + 2.8 * abs(math.cos(now * 11.0 + seed))
            dx, dy = math.cos(ang) * 4.8, math.sin(ang) * 4.8
            adapter.line(cx - dx, cy - dy, cx + dx, cy + dy, 4, 8, 18, int(a * 0.45), spin_w + 1.8)
            adapter.line(cx - dx, cy - dy, cx + dx, cy + dy, rcol[0], rcol[1], rcol[2], a, spin_w)
            if i % 3 == 0:
                adapter.circle(cx, cy, 1.4, 255, 255, 255, a, True)
        return

    # 24. RAZOR-GLASS HAIRLINE (Crimson Katana Exclusive: surgical 1px glass-scoring cut line + corner fracture glints!)
    if style == "dismantle_slash":
        sp = _smooth_spline(pts, sub=2)
        ns = len(sp)
        if ns < 2:
            return

        # 1) Ultra-crisp 1px surgical glass-cut hairline (zero neon laser glow, subtle dark bevel so it reads on white & dark!)
        for i in range(ns - 1):
            x0, y0, t0 = sp[i]
            x1, y1, t1 = sp[i + 1]
            if math.hypot(x1 - x0, y1 - y0) < 0.4:
                continue
            life = max(0.0, 1.0 - (now - 0.5 * (t0 + t1)) / max_age)
            if life <= 0.03:
                continue
            u_prog = i / max(1, ns - 1)
            # Crisp needle fade at both tail and cursor tip
            edge_fade = min(1.0, u_prog * 4.5) * min(1.0, (1.0 - u_prog) * 6.0 + 0.35)
            a = int(245 * (life ** 1.15) * edge_fade * opacity)
            if a < 8:
                continue
            _, _, nx, ny = _segment_normal(sp, i)
            ax0, ay0, ax1, ay1 = x0 - ox, y0 - oy, x1 - ox, y1 - oy
            # Hair-thin pitch-black incised bevel offset 0.85px beside the glass score
            adapter.line(ax0 + nx * 0.85, ay0 + ny * 0.85, ax1 + nx * 0.85, ay1 + ny * 0.85, 8, 2, 5, int(a * 0.82), 1.0)
            # Razor-thin blood-crimson micro-edge on the fresh half near the blade
            if life > 0.55:
                a_r = int(a * 0.72 * ((life - 0.55) / 0.45))
                if a_r >= 8:
                    adapter.line(ax0 - nx * 0.65, ay0 - ny * 0.65, ax1 - nx * 0.65, ay1 - ny * 0.65, tr, tg, tb, a_r, 1.0)
            # Pure 1px surgical white glass-cut hairline
            adapter.line(ax0, ay0, ax1, ay1, 255, 252, 254, a, 1.0)

        # 2) Tiny surgical fracture glint ONLY on sudden sharp direction snaps!
        for i in range(2, n - 1):
            px0, py0, _ = pts[i - 2]
            px1, py1, pt_t = pts[i]
            px2, py2, _ = pts[i + 1]
            v1x, v1y = px1 - px0, py1 - py0
            v2x, v2y = px2 - px1, py2 - py1
            l1, l2 = math.hypot(v1x, v1y), math.hypot(v2x, v2y)
            if l1 < 5.0 or l2 < 5.0:
                continue
            dot = (v1x * v2x + v1y * v2y) / (l1 * l2)
            if dot > 0.62:
                continue
            life = max(0.0, 1.0 - (now - pt_t) / max_age)
            if life < 0.25:
                continue
            gl_a = int(240 * ((life - 0.25) / 0.75) * min(1.0, (0.62 - dot) * 2.2) * opacity)
            if gl_a < 14:
                continue
            gx, gy = px1 - ox, py1 - oy
            r_gl = 5.5 + 3.5 * life
            adapter.line(gx - r_gl, gy, gx + r_gl, gy, 8, 2, 5, int(gl_a * 0.65), 1.6)
            adapter.line(gx, gy - r_gl, gx, gy + r_gl, 8, 2, 5, int(gl_a * 0.65), 1.6)
            adapter.line(gx - r_gl * 0.85, gy, gx + r_gl * 0.85, gy, 255, 250, 252, gl_a, 1.0)
            adapter.line(gx, gy - r_gl * 0.85, gx, gy + r_gl * 0.85, tr, tg, tb, gl_a, 1.0)
        return

    # 25. PRISMATIC REFRACTION BEAM (Cyber Prism Exclusive: sleek crystal core that splits into cyan/violet rails on speed!)
    if style == "prism_beam":
        sp = _smooth_spline(pts, sub=2)
        ns = len(sp)
        if ns < 2:
            return
        # Smooth velocity estimate so chromatic refraction rails widen gracefully on curves & fast flicks!
        speeds: list[float] = [0.0] * ns
        for i in range(1, ns):
            dt_s = max(0.006, sp[i][2] - sp[i - 1][2])
            speeds[i] = math.hypot(sp[i][0] - sp[i - 1][0], sp[i][1] - sp[i - 1][1]) / dt_s
        if ns > 1:
            speeds[0] = speeds[1]

        for i in range(ns - 1):
            x0, y0, t0 = sp[i]
            x1, y1, t1 = sp[i + 1]
            if math.hypot(x1 - x0, y1 - y0) < 0.4:
                continue
            life = max(0.0, 1.0 - (now - 0.5 * (t0 + t1)) / max_age)
            if life <= 0.03:
                continue
            u_prog = i / max(1, ns - 1)
            taper = math.sin(max(0.02, min(0.98, u_prog)) * math.pi) ** 0.52
            a = int(248 * (life ** 1.05) * taper * opacity)
            if a < 8:
                continue

            _, _, nx0, ny0 = _segment_normal(sp, i)
            _, _, nx1, ny1 = _segment_normal(sp, i + 1)
            ax0, ay0, ax1, ay1 = x0 - ox, y0 - oy, x1 - ox, y1 - oy
            spd = 0.5 * (speeds[i] + speeds[i + 1])
            # Minimal sleek hairline when slow; opens crisp cyan (+) & violet (-) chromatic split rails when fast!
            sep = min(5.2, 0.8 + (spd / 420.0) * 2.8) * taper * (0.45 + 0.55 * life)

            # Subtle dark obsidian contrast backing so the crystal beam reads sharply on white & dark screens
            adapter.line(ax0, ay0, ax1, ay1, 4, 8, 22, int(a * 0.58), 2.8)
            # Chromatic cyan rail (+normal) & cyber-violet rail (-normal)
            if sep > 0.7:
                a_ch = int(a * min(0.95, 0.45 + spd / 950.0))
                adapter.line(ax0 + nx0 * sep, ay0 + ny0 * sep, ax1 + nx1 * sep, ay1 + ny1 * sep, 0, 235, 255, a_ch, 1.35)
                adapter.line(ax0 - nx0 * sep, ay0 - ny0 * sep, ax1 - nx1 * sep, ay1 - ny1 * sep, 157, 107, 255, a_ch, 1.35)
                if spd > 900.0:
                    # Extra magenta dispersion whisper on ultra-fast prismatic flicks
                    adapter.line(ax0 - nx0 * (sep * 1.65), ay0 - ny0 * (sep * 1.65), ax1 - nx1 * (sep * 1.65), ay1 - ny1 * (sep * 1.65), 255, 79, 216, int(a_ch * 0.58), 1.0)
            # Crisp surgical white-cyan crystal center beam
            adapter.line(ax0, ay0, ax1, ay1, 240, 252, 255, a, 1.25)

        # Occasional crisp holographic diamond prism micro-glints pinned to 90ms movement slots on fast motion
        seen_slots: set[int] = set()
        for i in range(1, n):
            px0, py0, t0 = pts[i - 1]
            px, py, pt_t = pts[i]
            seg_d = math.hypot(px - px0, py - py0)
            if seg_d < 8.0:
                continue
            slot = int(pt_t / 0.09)
            if slot in seen_slots:
                continue
            seen_slots.add(slot)
            life = max(0.0, 1.0 - (now - pt_t) / max_age)
            if life < 0.20:
                continue
            h0 = _hash(slot, 2.3)
            if h0 < 0.42:
                continue
            _, _, nx, ny = _segment_normal(pts, i)
            side = 1.0 if (slot % 2 == 0) else -1.0
            gx = px - ox + nx * side * (4.0 + 7.0 * (1.0 - life))
            gy = py - oy + ny * side * (4.0 + 7.0 * (1.0 - life))
            ga = int(242 * life * opacity)
            r_d = (2.6 + 2.2 * _hash(slot, 6.1)) * life
            if hasattr(adapter, "poly") and ga >= 12:
                col_g = (0, 235, 255) if (slot % 3 != 0) else (168, 118, 255)
                adapter.poly([(gx, gy - r_d * 1.35), (gx + r_d, gy), (gx, gy + r_d * 1.35), (gx - r_d, gy)], 4, 8, 22, int(ga * 0.85))
                adapter.poly([(gx, gy - r_d * 1.10), (gx + r_d * 0.78, gy), (gx, gy + r_d * 1.10), (gx - r_d * 0.78, gy)], col_g[0], col_g[1], col_g[2], ga)
                adapter.poly([(gx, gy - r_d * 0.55), (gx + r_d * 0.40, gy), (gx, gy + r_d * 0.55), (gx - r_d * 0.40, gy)], 255, 255, 255, ga)
        return

    # 26. 4D MIRROR-DIMENSION WAKE (4D Tesseract Exclusive: Sleek Glass Spine + Shattered Mirror Panes + 4D Echoes)
    if style == "hypercube_trail":
        sp = _smooth_spline(pts, sub=2)
        ns = len(sp)
        if ns < 2:
            return

        c_obs = (5, 11, 22)
        c_teal = (22, 112, 152)
        c_aqua = (52, 220, 242)
        c_ice = (164, 247, 255)
        c_white = (244, 253, 255)
        c_rose = (255, 168, 138)
        c_pearl = (255, 226, 212)
        has_poly = hasattr(adapter, "poly")

        # Instantaneous speed along spline so chromatic glass rails widen & flare on fast flicks
        speeds: list[float] = [0.0] * ns
        for i in range(1, ns):
            dt_s = max(0.006, sp[i][2] - sp[i - 1][2])
            speeds[i] = math.hypot(sp[i][0] - sp[i - 1][0], sp[i][1] - sp[i - 1][1]) / dt_s
        if ns > 1:
            speeds[0] = speeds[1]

        # 1. Razor-sleek obsidian-sheathed chromatic glass filament (thin, luminous, high-contrast on white & dark)
        for i in range(ns - 1):
            x0, y0, t0 = sp[i]
            x1, y1, t1 = sp[i + 1]
            if math.hypot(x1 - x0, y1 - y0) < 0.4:
                continue
            life = max(0.0, 1.0 - (now - 0.5 * (t0 + t1)) / max_age)
            if life <= 0.04:
                continue
            u_prog = i / max(1, ns - 1)
            taper = math.sin(max(0.02, min(0.98, u_prog)) * math.pi) ** 0.55
            a = int(246 * (life ** 1.02) * taper * opacity)
            if a < 8:
                continue

            _, _, nx0, ny0 = _segment_normal(sp, i)
            _, _, nx1, ny1 = _segment_normal(sp, i + 1)
            ax0, ay0, ax1, ay1 = x0 - ox, y0 - oy, x1 - ox, y1 - oy
            spd = 0.5 * (speeds[i] + speeds[i + 1])
            sep = (0.9 + min(3.2, spd / 360.0) * 1.4) * taper * (0.45 + 0.55 * life)

            # Dark obsidian contrast backing
            adapter.line(ax0, ay0, ax1, ay1, c_obs[0], c_obs[1], c_obs[2], int(a * 0.72), 2.6)
            # Chromatic split bevel rails (Ice-Aqua + Rose-Champagne)
            if sep > 0.75:
                adapter.line(ax0 + nx0 * sep, ay0 + ny0 * sep, ax1 + nx1 * sep, ay1 + ny1 * sep, c_obs[0], c_obs[1], c_obs[2], int(a * 0.65), 1.8)
                adapter.line(ax0 + nx0 * sep, ay0 + ny0 * sep, ax1 + nx1 * sep, ay1 + ny1 * sep, c_aqua[0], c_aqua[1], c_aqua[2], int(a * 0.92), 1.05)
                adapter.line(ax0 - nx0 * sep, ay0 - ny0 * sep, ax1 - nx1 * sep, ay1 - ny1 * sep, c_obs[0], c_obs[1], c_obs[2], int(a * 0.60), 1.7)
                adapter.line(ax0 - nx0 * sep, ay0 - ny0 * sep, ax1 - nx1 * sep, ay1 - ny1 * sep, c_rose[0], c_rose[1], c_rose[2], int(a * 0.86), 0.95)
            # Blazing white-ice central glass core
            adapter.line(ax0, ay0, ax1, ay1, c_white[0], c_white[1], c_white[2], a, 1.15)

        # 2. Shattered Mirror-Dimension Glass Panes, Optical Lens Flares & 3 Tumbling 4D Crystal Echoes
        cube3d_e = ((0, 1), (0, 2), (0, 4), (1, 3), (1, 5), (2, 3), (2, 6), (3, 7), (4, 5), (4, 6), (5, 7), (6, 7))
        seen_slots: set[int] = set()
        echo_count = 0
        for i in range(n - 2, 0, -1):
            px0, py0, t0 = pts[i - 1]
            px, py, pt_t = pts[i]
            seg_d = math.hypot(px - px0, py - py0)
            if seg_d < 7.0:
                continue
            slot = int(pt_t / 0.036)
            if slot in seen_slots:
                continue
            seen_slots.add(slot)
            life = max(0.0, 1.0 - (now - pt_t) / max_age)
            if life < 0.16 or life > 0.95:
                continue
            ga = int(244 * (life ** 0.95) * opacity)
            if ga < 12:
                continue

            gx, gy = px - ox, py - oy
            _, _, nx, ny = _segment_normal(pts, i)
            spd_pt = seg_d / max(0.006, pt_t - t0)

            # Every 3rd slot (up to 3 active): crisp Obsidian + Rose-Core 4D Tesseract Echo tumbling in wake!
            if echo_count < 3 and (slot % 3 == 0):
                echo_count += 1
                sc_4d = (5.2 + 2.4 * _hash(slot, 3.1)) * (0.50 + 0.50 * life)
                rxw = now * 2.1 + slot * 0.65
                ryz = now * 1.5 + _hash(slot, 7.2) * 3.14
                v_out = project_tesseract_free_fast(gx, gy, sc_4d, rxw, ryz, rot_xz=0.50, d4=3.55, d3=5.35)

                if has_poly:
                    for f in FACES_4D:
                        dm_f = (v_out[f[0]][2] + v_out[f[1]][2] + v_out[f[2]][2] + v_out[f[3]][2]) * 0.25
                        if dm_f > -0.22:
                            adapter.poly([(v_out[idx][0], v_out[idx][1]) for idx in f], c_obs[0], c_obs[1], c_obs[2], int(ga * 0.44))

                for e0, e1 in sorted(EDGES_4D, key=lambda e: 0.5 * (v_out[e[0]][2] + v_out[e[1]][2])):
                    va, vb = v_out[e0], v_out[e1]
                    dm = 0.5 * (va[2] + vb[2])
                    u = max(0.0, min(1.0, (dm + 1.45) / 2.9))
                    ae = int(ga * (0.50 + 0.50 * u))
                    if ae < 8:
                        continue
                    adapter.line(va[0], va[1], vb[0], vb[1], c_obs[0], c_obs[1], c_obs[2], int(ae * 0.88), 2.1)
                    col_r = _mix(c_aqua, c_ice, u)
                    adapter.line(va[0], va[1], vb[0], vb[1], col_r[0], col_r[1], col_r[2], ae, 0.95 + 0.35 * u)

                v_core = project_tesseract_free_fast(gx, gy, sc_4d * 0.40, -rxw * 1.15, ryz + 0.32, rot_xz=0.44, d4=3.55, d3=5.35)
                for c0, c1 in cube3d_e:
                    va, vb = v_core[c0], v_core[c1]
                    adapter.line(va[0], va[1], vb[0], vb[1], c_rose[0], c_rose[1], c_rose[2], int(ga * 0.95), 0.95)
                adapter.circle(gx, gy, max(1.2, sc_4d * 0.16), c_pearl[0], c_pearl[1], c_pearl[2], int(ga * 0.95), True)

            elif has_poly:
                # Shattered Mirror-Dimension Triangular Glass Panes drifting & rotating smoothly off the wake!
                side = 1.0 if (slot & 1) == 0 else -1.0
                drift = (4.5 + 11.0 * _hash(slot, 4.7)) * (1.0 - life)
                sx = gx + nx * side * drift
                sy = gy + ny * side * drift
                ang_s = _hash(slot, 9.1) * 6.28 + now * (1.8 if side > 0 else -1.8)
                rad_s = (4.2 + 3.4 * _hash(slot, 2.3)) * (0.45 + 0.55 * life)
                # Skewed crystal glass shard polygon (3 asymmetric mirror vertices)
                tri = [
                    (sx + math.cos(ang_s) * rad_s, sy + math.sin(ang_s) * rad_s),
                    (sx + math.cos(ang_s + 2.15) * (rad_s * 0.72), sy + math.sin(ang_s + 2.15) * (rad_s * 0.72)),
                    (sx + math.cos(ang_s + 4.35) * (rad_s * 0.58), sy + math.sin(ang_s + 4.35) * (rad_s * 0.58)),
                ]
                adapter.poly(tri, c_obs[0], c_obs[1], c_obs[2], int(ga * 0.55))
                edge_c = c_ice if (slot % 4 != 0) else c_rose
                for m in range(3):
                    p0, p1 = tri[m], tri[(m + 1) % 3]
                    ec = c_white if m == 0 else edge_c
                    adapter.line(p0[0], p0[1], p1[0], p1[1], c_obs[0], c_obs[1], c_obs[2], int(ga * 0.85), 1.8)
                    adapter.line(p0[0], p0[1], p1[0], p1[1], ec[0], ec[1], ec[2], int(ga * 0.94), 0.95)

                # On fast cursor flicks, spark a crisp 4-point optical diffraction glint at alternating shards!
                if spd_pt > 460.0 and (slot % 2 == 1) and life > 0.45:
                    fl = (4.0 + 2.5 * life) * min(1.5, spd_pt / 600.0)
                    adapter.line(sx - fl, sy, sx + fl, sy, c_white[0], c_white[1], c_white[2], int(ga * 0.90), 0.9)
                    adapter.line(sx, sy - fl, sx, sy + fl, c_ice[0], c_ice[1], c_ice[2], int(ga * 0.85), 0.9)
        return

    # 27. GRAVITATIONAL LENSING WAKE (Black Hole Exclusive: Helical Accretion Streams & Micro-Singularities)
    if style == "event_horizon_wake":
        sp = _smooth_spline(pts, sub=2)
        ns = len(sp)
        if ns < 2:
            return
        c_void = (8, 4, 14)
        c_gold = (255, 206, 112)
        c_amber = (255, 108, 24)
        c_crimson = (165, 28, 6)
        c_hot = (255, 248, 232)

        # 1. Helical spaghettified accretion streams (white-gold core + molten crimson-orange twisted plasma orbiters)
        for i in range(ns - 1):
            x0, y0, t0 = sp[i]
            x1, y1, t1 = sp[i + 1]
            if math.hypot(x1 - x0, y1 - y0) < 0.4:
                continue
            life = max(0.0, 1.0 - (now - 0.5 * (t0 + t1)) / max_age)
            if life <= 0.04:
                continue
            u_prog = i / max(1, ns - 1)
            taper = math.sin(max(0.02, min(0.98, u_prog)) * math.pi) ** 0.52
            a = int(244 * (life ** 1.02) * taper * opacity)
            if a < 8:
                continue

            _, _, nx0, ny0 = _segment_normal(sp, i)
            _, _, nx1, ny1 = _segment_normal(sp, i + 1)
            ax0, ay0, ax1, ay1 = x0 - ox, y0 - oy, x1 - ox, y1 - oy

            ph0 = t0 * 14.0
            ph1 = t1 * 14.0
            amp = 5.4 * taper * (0.45 + 0.55 * life)
            s0, s1 = math.sin(ph0) * amp, math.sin(ph1) * amp
            c0, c1 = math.cos(ph0) * (amp * 0.65), math.cos(ph1) * (amp * 0.65)

            # Dark space-void sheath + molten amber helix
            adapter.line(ax0 + nx0 * s0, ay0 + ny0 * s0, ax1 + nx1 * s1, ay1 + ny1 * s1, c_void[0], c_void[1], c_void[2], int(a * 0.72), 2.3)
            adapter.line(ax0 + nx0 * s0, ay0 + ny0 * s0, ax1 + nx1 * s1, ay1 + ny1 * s1, c_amber[0], c_amber[1], c_amber[2], int(a * 0.92), 1.25)
            # Counter-spiral golden stream
            adapter.line(ax0 - nx0 * c0, ay0 - ny0 * c0, ax1 - nx1 * c1, ay1 - ny1 * c1, c_void[0], c_void[1], c_void[2], int(a * 0.62), 1.8)
            adapter.line(ax0 - nx0 * c0, ay0 - ny0 * c0, ax1 - nx1 * c1, ay1 - ny1 * c1, c_gold[0], c_gold[1], c_gold[2], int(a * 0.88), 1.0)
            # Blazing relativistic white-hot spine
            adapter.line(ax0, ay0, ax1, ay1, c_void[0], c_void[1], c_void[2], int(a * 0.75), 2.4)
            adapter.line(ax0, ay0, ax1, ay1, c_hot[0], c_hot[1], c_hot[2], a, 1.1)

        # 2. Orbiting Pitch-Black Micro-Singularities ringed by glowing photon spheres + stretched starlight motes
        seen_slots: set[int] = set()
        void_count = 0
        for i in range(n - 2, 0, -1):
            px0, py0, _ = pts[i - 1]
            px, py, pt_t = pts[i]
            if math.hypot(px - px0, py - py0) < 8.0:
                continue
            slot = int(pt_t / 0.044)
            if slot in seen_slots:
                continue
            seen_slots.add(slot)
            life = max(0.0, 1.0 - (now - pt_t) / max_age)
            if life < 0.18 or life > 0.93:
                continue
            ga = int(242 * (life ** 0.95) * opacity)
            if ga < 12:
                continue
            gx, gy = px - ox, py - oy
            if void_count < 3 and (slot % 3 == 0):
                void_count += 1
                rv = (2.8 + 1.4 * _hash(slot, 2.7)) * (0.50 + 0.50 * life)
                # Golden-amber photon sphere surrounding solid pitch-black micro-horizon
                adapter.circle(gx, gy, rv + 1.4, c_amber[0], c_amber[1], c_amber[2], int(ga * 0.85), False, 1.4)
                adapter.circle(gx, gy, rv + 0.4, c_hot[0], c_hot[1], c_hot[2], ga, False, 0.95)
                adapter.circle(gx, gy, rv, 0, 0, 0, ga, True)
            else:
                _, _, nx, ny = _segment_normal(pts, i)
                side = 1.0 if (slot & 1) == 0 else -1.0
                drift = (4.0 + 9.0 * _hash(slot, 5.3)) * (1.0 - life)
                sx, sy = gx + nx * side * drift, gy + ny * side * drift
                col_s = c_gold if (slot % 2 == 0) else c_crimson
                adapter.circle(sx, sy, 1.5 * life, c_void[0], c_void[1], c_void[2], int(ga * 0.85), True)
                adapter.circle(sx, sy, 0.9 * life, col_s[0], col_s[1], col_s[2], ga, True)
        return
