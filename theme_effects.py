import math
import random
import numpy as np


def _smoothstep(edge0, edge1, x):
    t = np.clip((x - edge0) / (edge1 - edge0 + 1e-12), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _sd_seg(px, py, ax, ay, bx, by):
    pax, pay = px - ax, py - ay
    bax, bay = bx - ax, by - ay
    h = np.clip((pax * bax + pay * bay) / (bax * bax + bay * bay + 1e-12), 0.0, 1.0)
    dx, dy = pax - bax * h, pay - bay * h
    return np.sqrt(dx * dx + dy * dy)


def _alpha_over(dst, rgb, a):
    a = np.clip(a, 0.0, 1.0)[..., None]
    out_a = a + dst[..., 3:4] * (1.0 - a)
    out_rgb = rgb * a + dst[..., :3] * (1.0 - a)
    return np.concatenate([out_rgb, out_a], axis=-1)


def _add_glow(dst, rgb, a):
    a = np.clip(a, 0.0, 1.0)[..., None]
    out_rgb = np.clip(dst[..., :3] + rgb * a, 0.0, 1.0)
    out_a = np.clip(dst[..., 3:4] + a * 0.94, 0.0, 1.0)
    return np.concatenate([out_rgb, out_a], axis=-1)


def _star4(dx, dy, r_core=0.018, arm=0.048):
    d_c = np.sqrt(dx * dx + dy * dy)
    d_x = np.abs(dy) + np.abs(dx) * 0.24
    d_y = np.abs(dx) + np.abs(dy) * 0.24
    cross = np.minimum(d_x, d_y)
    return np.maximum(
        1.0 - _smoothstep(r_core * 0.4, r_core, d_c),
        (1.0 - _smoothstep(0.004, 0.014, cross)) * (1.0 - _smoothstep(arm * 0.4, arm, d_c)),
    )


def _col(r, g, b):
    return np.array([r, g, b], dtype=np.float32)


# =============================================================================
# 1. EXCLUSIVE THEME-ONLY SIGNATURE EFFECTS (25 UNIQUE EFFECTS)
#    Never runs for cyber_prism or custom!
# =============================================================================

def render_theme_signature(
    canvas,
    preset: str,
    x,
    y,
    sd_blade,
    verts,
    core_cx: float,
    core_cy: float,
    phase: float,
    theta: float,
    frame_idx: int,
    border_fade,
    c_b1,
    c_b2,
    c_core,
    layer: str = "over",
):
    """
    layer='under' renders elements behind the blade (moons, suns, planets, auroras, plumes).
    layer='over' renders foreground sparkles, slashes, petals, embers, shooting stars, lens flares.
    """
    # Only the 12 elite 1-of-1 special themes render theme-specific signatures
    # (Celestial Nebula's cosmic effect is toggleable via outside_effect='celestial_cosmos';
    #  all other 13 themes stay sleek & clean classic so special effects stay truly special!)
    if preset not in (
        "crimson_katana",
        "magma_forge",
        "blood_moon",
        "laser_lemon",
        "void_walker",
        "arctic_frost",
        "royal_amethyst",
        "sakura_blade",
        "copper_spark",
        "toxic_venom",
        "synthwave_84",
        "aurora_borealis",
    ):
        return canvas

    tau = 2.0 * math.pi
    obs = _col(0.0, 0.0, 0.0)
    out_mask = _smoothstep(0.010, 0.022, sd_blade) * border_fade
    tail_x = 0.5 * (verts[4][0] + verts[5][0])
    tail_y = 0.5 * (verts[4][1] + verts[5][1])
    wing_x, wing_y = verts[8]

    # --- UNDER-BLADE SIGNATURES ---
    if layer == "under":
        if preset == "blood_moon":
            mx, my = min(0.76, wing_x + 0.14), max(0.24, wing_y - 0.18)
            r_moon = np.sqrt((x - mx) ** 2 + (y - my) ** 2)
            sx = mx - 0.048 - 0.010 * math.sin(phase * tau)
            sy = my - 0.022
            r_shad = np.sqrt((x - sx) ** 2 + (y - sy) ** 2)
            crescent = (1.0 - _smoothstep(0.115, 0.128, r_moon)) * _smoothstep(0.092, 0.108, r_shad) * out_mask
            rim = (1.0 - _smoothstep(0.006, 0.018, np.abs(r_moon - 0.122))) * out_mask * 0.85
            canvas = _alpha_over(canvas, _col(0.16, 0.0, 0.02), (1.0 - _smoothstep(0.122, 0.148, r_moon)) * 0.88 * out_mask)
            canvas = _alpha_over(canvas, _col(0.95, 0.06, 0.16), crescent * 0.96)
            canvas = _add_glow(canvas, _col(1.0, 0.72, 0.15), rim * 0.85)
            return canvas

        if preset == "synthwave_84":
            # Polished 80s Outrun sliced retro sun: smooth 3-stop sunset gradient + progressively wider lower scanlines + horizon glow!
            sx, sy = min(0.74, wing_x + 0.12), min(0.62, wing_y + 0.15)
            rs = np.sqrt((x - sx) ** 2 + (y - sy) ** 2)
            disc = (1.0 - _smoothstep(0.142, 0.154, rs)) * out_mask
            # Atmospheric soft neon-magenta Outrun horizon glow behind the sun
            halo = np.exp(-((np.maximum(rs - 0.142, 0.0) / 0.055) ** 1.5)) * out_mask
            canvas = _add_glow(canvas, _col(1.0, 0.05, 0.56), halo * 0.45)
            canvas = _alpha_over(canvas, _col(0.06, 0.0, 0.15), (1.0 - _smoothstep(0.148, 0.172, rs)) * 0.90 * out_mask)
            # Classic progressive Outrun horizontal scanlines (razor-thin near equator, thicker near bottom!)
            rel_y = np.clip((y - (sy - 0.02)) / 0.17, 0.0, 1.0)
            slice_u = np.mod((y - (sy - 0.02)) * 26.0 - phase * 2.0, 1.0)
            gap_w = 0.12 + 0.42 * rel_y
            cut = np.where(y > sy - 0.015, _smoothstep(gap_w, gap_w + 0.07, slice_u), 1.0)
            # 3-stop sunset gradient: bright lemon-gold -> sunset orange -> hot outrun magenta
            gt = np.clip((y - (sy - 0.15)) / 0.30, 0.0, 1.0)[..., None]
            sun_col = np.where(
                gt < 0.50,
                _col(1.0, 0.94, 0.22) * (1.0 - gt * 2.0) + _col(1.0, 0.38, 0.10) * (gt * 2.0),
                _col(1.0, 0.38, 0.10) * (1.0 - (gt - 0.50) * 2.0) + _col(1.0, 0.02, 0.52) * ((gt - 0.50) * 2.0),
            )
            canvas = _alpha_over(canvas, np.clip(sun_col, 0.0, 1.0), disc * cut * 0.98)
            return canvas

        if preset == "aurora_borealis":
            rib_x = wing_x + 0.10 + 0.06 * np.sin(y * 9.0 - phase * tau)
            d_rib = np.abs(x - rib_x)
            curtain = np.exp(-((d_rib / 0.058) ** 2)) * _smoothstep(0.10, 0.25, y) * _smoothstep(0.88, 0.65, y) * out_mask
            t_col = np.clip(0.5 + 0.5 * np.sin(y * 7.0 + phase * tau), 0.0, 1.0)[..., None]
            aur_col = _col(0.0, 1.0, 0.62) * (1.0 - t_col) + _col(0.75, 0.25, 1.0) * t_col
            canvas = _alpha_over(canvas, _col(0.01, 0.08, 0.12), curtain * 0.72)
            canvas = _add_glow(canvas, aur_col, curtain * 0.95)
            return canvas

        if preset == "solar_gold":
            l1x, l1y = wing_x + 0.04, wing_y - 0.06
            r1 = np.sqrt((x - l1x) ** 2 + (y - l1y) ** 2)
            loop1 = (1.0 - _smoothstep(0.008, 0.022, np.abs(r1 - (0.095 + 0.014 * math.sin(phase * tau))))) * (x > l1x - 0.02) * out_mask
            l2x, l2y = tail_x - 0.06, tail_y - 0.04
            r2 = np.sqrt((x - l2x) ** 2 + (y - l2y) ** 2)
            loop2 = (1.0 - _smoothstep(0.008, 0.020, np.abs(r2 - (0.075 + 0.012 * math.cos(phase * tau))))) * (y > l2y - 0.02) * out_mask
            loops = np.maximum(loop1, loop2)
            canvas = _alpha_over(canvas, _col(0.24, 0.03, 0.0), loops * 0.85)
            canvas = _add_glow(canvas, _col(1.0, 0.35, 0.0), loops * 0.95)
            canvas = _add_glow(canvas, _col(1.0, 0.92, 0.35), (loops ** 2.0) * 0.85)
            return canvas

        if preset == "blue_inferno":
            dx_t, dy_t = x - tail_x, y - tail_y
            ux, uy = 0.45, 0.89
            nx, ny = -uy, ux
            along = dx_t * ux + dy_t * uy
            perp = np.abs(dx_t * nx + dy_t * ny)
            flick = 0.14 + 0.035 * math.sin(phase * tau * 3.0)
            in_jet = (along > -0.01) & (along < flick)
            width = np.clip(0.055 * (1.0 - along / (flick + 1e-6)), 0.004, 0.06)
            jet_a = np.where(in_jet, 1.0 - _smoothstep(width * 0.35, width, perp), 0.0) * out_mask
            mach = np.where(in_jet, (0.5 + 0.5 * np.cos(along * 78.0 - theta * 3.0)) ** 2.5, 0.0) * jet_a
            canvas = _alpha_over(canvas, _col(0.0, 0.08, 0.28), (1.0 - _smoothstep(width * 0.7, width * 1.4, perp)) * in_jet * 0.85 * out_mask)
            canvas = _alpha_over(canvas, _col(0.0, 0.55, 1.0), jet_a * 0.95)
            canvas = _add_glow(canvas, _col(0.75, 0.97, 1.0), mach * 0.98)
            return canvas

        if preset == "imperial_jade":
            dx_d, dy_d = x - (core_cx + 0.14), y - (core_cy + 0.04)
            ang = np.arctan2(dy_d, dx_d)
            r = np.sqrt(dx_d * dx_d + dy_d * dy_d)
            r_coil = 0.25 + 0.038 * np.sin(3.0 * ang - phase * tau)
            d_coil = np.abs(r - r_coil)
            ribbon = (1.0 - _smoothstep(0.007, 0.022, d_coil)) * (0.5 + 0.5 * np.sin(ang * 2.0 - phase * tau)) * out_mask
            canvas = _alpha_over(canvas, _col(0.04, 0.14, 0.04), (1.0 - _smoothstep(0.016, 0.032, d_coil)) * 0.80 * out_mask)
            canvas = _add_glow(canvas, _col(1.0, 0.84, 0.12), ribbon * 0.95)
            return canvas

        if preset == "cyber_mint":
            for k in range(3):
                u = (phase + k / 3.0) % 1.0
                px = tail_x + 0.05 + u * 0.12 + 0.02 * math.sin(u * tau)
                py = tail_y - 0.02 + u * 0.08
                rad = 0.024 + u * 0.042
                fade = math.sin(u * math.pi)
                d = np.sqrt((x - px) ** 2 + (y - py) ** 2)
                puff = (1.0 - _smoothstep(rad * 0.35, rad, d)) * fade * out_mask
                canvas = _alpha_over(canvas, _col(0.02, 0.22, 0.18), puff * 0.65)
                canvas = _add_glow(canvas, _col(0.45, 1.0, 0.88), puff * 0.72)
            return canvas

        if preset == "desert_mirage":
            haze_y1 = wing_y + 0.04 + 0.032 * np.sin(x * 20.0 - phase * tau * 2.0)
            haze_y2 = wing_y + 0.12 + 0.028 * np.cos(x * 18.0 - phase * tau * 2.0)
            x_span = _smoothstep(wing_x - 0.02, wing_x + 0.06, x) * _smoothstep(0.90, 0.78, x)
            m1 = (1.0 - _smoothstep(0.005, 0.017, np.abs(y - haze_y1))) * x_span * out_mask
            m2 = (1.0 - _smoothstep(0.005, 0.016, np.abs(y - haze_y2))) * x_span * out_mask * 0.80
            mirage = np.maximum(m1, m2)
            canvas = _alpha_over(canvas, _col(0.12, 0.06, 0.01), mirage * 0.78)
            canvas = _add_glow(canvas, _col(0.0, 0.92, 0.85), mirage * 0.92)
            return canvas

        return canvas

    # --- OVER-BLADE / FOREGROUND SIGNATURES ---
    if preset == "crimson_katana":
        # 10 violent kinetic severed splinters — thin to 2 during the 5-Dismantle lull (4.67-5.17s),
        # 3-4 during the 10-Dismantle Cleave buildup (5.17-6.37s), roar on detonation & WCS!
        t_sec = phase * 10.0
        sp_amp = 1.0
        sp_stride = 1
        if (25.0 / 6.0) <= t_sec < (28.0 / 6.0):
            u_sp_d = (t_sec - (25.0 / 6.0)) / 0.50
            sp_amp = 1.0 - 0.25 * u_sp_d
            sp_stride = 1 if u_sp_d < 0.35 else (2 if u_sp_d < 0.70 else 5)
        elif (28.0 / 6.0) <= t_sec < (31.0 / 6.0):
            sp_stride = 5  # 2 sparse splinters matching the 5 lull Dismantle slashes!
            sp_amp = 0.72
        elif (31.0 / 6.0) <= t_sec < 6.37:
            sp_stride = 3  # 3-4 splinters matching the 10 buildup Dismantle slashes!
            sp_amp = 0.82
        elif 6.37 <= t_sec < 7.20:
            sp_amp = 1.35
        elif 0.40 <= t_sec < 1.20:
            sp_amp = 1.35
        splinters = (
            (0.56, 0.30, 0.84, -0.56, 0.00),
            (0.48, 0.68, 0.74, 0.68, 0.10),
            (0.14, 0.56, -0.84, 0.54, 0.20),
            (0.36, 0.16, 0.50, -0.86, 0.30),
            (0.60, 0.52, 0.94, 0.32, 0.40),
            (0.26, 0.78, -0.38, 0.92, 0.50),
            (0.64, 0.20, 0.90, -0.34, 0.60),
            (0.18, 0.36, -0.92, -0.28, 0.70),
            (0.54, 0.78, 0.58, 0.82, 0.80),
            (0.30, 0.64, -0.68, 0.74, 0.90),
        )
        for s_idx, (ox_s, oy_s, vx_s, vy_s, off) in enumerate(splinters):
            if sp_stride > 1 and (s_idx % sp_stride) != 0:
                continue
            u = (phase * 12.0 + off) % 1.0
            fade = min(1.0, (math.sin(u * math.pi) ** 0.70) * sp_amp)
            dist = 0.03 + u * 0.18
            seg_len = 0.058 * (1.0 - 0.32 * u)
            x0 = ox_s + vx_s * dist
            y0 = oy_s + vy_s * dist
            x1 = x0 + vx_s * seg_len
            y1 = y0 + vy_s * seg_len
            ds = _sd_seg(x, y, x0, y0, x1, y1)
            canvas = _alpha_over(canvas, obs, (1.0 - _smoothstep(0.006, 0.015, ds)) * fade * 0.94 * out_mask)
            canvas = _add_glow(canvas, _col(1.0, 0.04, 0.18), (1.0 - _smoothstep(0.002, 0.009, ds)) * fade * 1.0 * out_mask)
            canvas = _add_glow(canvas, _col(1.0, 0.96, 0.98), (1.0 - _smoothstep(0.001, 0.0045, ds)) * fade * 0.98 * out_mask)
        return canvas

    if preset == "sakura_blade":
        # 6 true notched heart-shaped cherry blossom petals tumbling gracefully in a gentle breeze!
        seeds = (
            (0.62, 0.22, 0.00, 1.00, True),
            (0.74, 0.44, 0.17, 0.92, False),
            (0.58, 0.68, 0.35, 1.05, True),
            (0.20, 0.74, 0.52, 0.88, False),
            (0.76, 0.28, 0.68, 0.85, True),
            (0.68, 0.78, 0.84, 0.90, False),
        )
        for bx, by, off, sz, pink_hi in seeds:
            u = (phase + off) % 1.0
            px = bx + 0.12 * u + 0.028 * math.sin(u * tau * 2.0 + off * 9.0)
            py = by + 0.13 * u - 0.04
            ang = u * tau * 1.0 + off * tau
            ca, sa = math.cos(ang), math.sin(ang)
            dx, dy = (x - px) / (0.036 * sz), (y - py) / (0.036 * sz)
            rx = dx * ca - dy * sa
            ry = dx * sa + dy * ca
            # Authentic notched 2-lobed sakura blossom petal shape (pinched tip + gentle cleft notch!)
            d_base = np.sqrt((rx * 0.95) ** 2 + ((ry + 0.18 * np.abs(rx)) * 1.35) ** 2)
            # Subtle V-notch at the petal tip (ry > 0.35, small |rx|)
            notch = np.exp(-(((rx / 0.28) ** 2) + (((ry - 0.68) / 0.28) ** 2))) * 0.42
            d_pet = d_base + notch
            fade = math.sin(u * math.pi)
            m_bg = (1.0 - _smoothstep(0.92, 1.38, d_pet)) * fade * out_mask
            m_fg = (1.0 - _smoothstep(0.58, 0.98, d_pet)) * fade * out_mask
            pcol = _col(1.0, 0.58, 0.82) if pink_hi else _col(1.0, 0.82, 0.92)
            canvas = _alpha_over(canvas, _col(0.26, 0.03, 0.14), m_bg * 0.88)
            canvas = _alpha_over(canvas, pcol, m_fg * 0.98)
            canvas = _add_glow(canvas, _col(1.0, 0.95, 0.98), (1.0 - _smoothstep(0.0, 0.48, d_pet)) * fade * 0.72 * out_mask)
        return canvas

    if preset == "arctic_frost":
        flakes = ((0.72, 0.26, 0.0, 0.044), (0.76, 0.56, 0.28, 0.038), (0.22, 0.76, 0.55, 0.036), (0.64, 0.76, 0.80, 0.034))
        for fx, fy, off, sz in flakes:
            u = (phase + off) % 1.0
            px = fx + 0.03 * math.sin(u * tau)
            py = fy + 0.06 * (u - 0.5)
            tw = 0.45 + 0.55 * math.sin(u * math.pi)
            dx, dy = x - px, y - py
            r = np.sqrt(dx * dx + dy * dy) + 1e-6
            ang = np.arctan2(dy, dx) + u * (tau / 6.0)
            arm_d = np.abs(np.sin(ang * 3.0)) * r
            star = (1.0 - _smoothstep(0.003, 0.009, arm_d)) * (1.0 - _smoothstep(sz * 0.5, sz, r)) * tw * out_mask
            bg = (1.0 - _smoothstep(0.008, 0.018, arm_d)) * (1.0 - _smoothstep(sz * 0.6, sz * 1.18, r)) * tw * out_mask
            canvas = _alpha_over(canvas, _col(0.02, 0.10, 0.24), bg * 0.88)
            canvas = _add_glow(canvas, _col(0.70, 0.95, 1.0), star * 0.98)
            canvas = _add_glow(canvas, _col(1.0, 1.0, 1.0), (1.0 - _smoothstep(0.0, 0.012, r)) * tw * out_mask * 0.95)
        return canvas

    if preset == "emerald_matrix":
        cols_x = (0.20, 0.34, 0.58, 0.70, 0.80)
        for idx, cx_col in enumerate(cols_x):
            u = (phase * 2.0 + idx * 0.23) % 1.0
            head_y = 0.22 + u * 0.64
            dx = np.abs(x - cx_col)
            dy = head_y - y
            in_tail = (dy >= 0.0) & (dy < 0.14)
            tail_a = np.where(in_tail, np.clip(1.0 - dy / 0.14, 0.0, 1.0) ** 1.6, 0.0) * (1.0 - _smoothstep(0.006, 0.015, dx)) * out_mask
            seg = (np.sin(y * 115.0) > -0.25).astype(np.float32)
            drop = tail_a * (0.45 + 0.55 * seg)
            head = (1.0 - _smoothstep(0.006, 0.016, np.sqrt(dx * dx + dy * dy))) * out_mask
            canvas = _alpha_over(canvas, _col(0.0, 0.14, 0.04), np.maximum(drop, head) * 0.92)
            canvas = _add_glow(canvas, _col(0.0, 1.0, 0.42), drop * 0.95)
            canvas = _add_glow(canvas, _col(0.88, 1.0, 0.92), head * 0.98)
        return canvas

    if preset == "phantom_violet":
        for k in range(3):
            u = (phase + k / 3.0) % 1.0
            px = wing_x + 0.08 + 0.12 * u + 0.03 * math.sin(u * tau * 2.0 + k)
            py = wing_y - 0.10 + k * 0.16 - 0.10 * u
            fade = math.sin(u * math.pi)
            d = np.sqrt((x - px) ** 2 + (y - py) ** 2)
            wisp = np.exp(-((d / 0.034) ** 2)) * fade * out_mask
            core = np.exp(-((d / 0.014) ** 2)) * fade * out_mask
            canvas = _alpha_over(canvas, _col(0.14, 0.02, 0.25), wisp * 0.82)
            canvas = _add_glow(canvas, _col(0.78, 0.32, 1.0), wisp * 0.95)
            canvas = _add_glow(canvas, _col(1.0, 0.88, 1.0), core * 0.92)
        return canvas

    if preset == "toxic_venom":
        # Aggressive rising radioactive cauldron bubbles that visibly swell & POP into bursting acid mist rings!
        bubs = (
            (0.68, 0.36, 0.00, 0.044),
            (0.78, 0.58, 0.25, 0.038),
            (0.20, 0.74, 0.50, 0.036),
            (0.62, 0.80, 0.75, 0.034),
            (0.76, 0.28, 0.40, 0.030),
        )
        for bx, by, off, max_r in bubs:
            u = (phase * 2.0 + off) % 1.0
            px = bx + 0.020 * math.sin(u * tau)
            py = by - 0.12 * u
            d = np.sqrt((x - px) ** 2 + (y - py) ** 2)
            if u < 0.78:
                # Swelling glossy radioactive cauldron bubble
                p_sw = u / 0.78
                rad = max_r * (0.30 + 0.70 * (p_sw ** 0.75))
                fade = _smoothstep(0.0, 0.15, p_sw)
                ring = (1.0 - _smoothstep(0.004, 0.012, np.abs(d - rad))) * fade * out_mask
                fill = (1.0 - _smoothstep(rad * 0.65, rad, d)) * fade * out_mask
                canvas = _alpha_over(canvas, _col(0.14, 0.0, 0.24), (1.0 - _smoothstep(rad, rad + 0.015, d)) * fade * 0.92 * out_mask)
                canvas = _alpha_over(canvas, _col(0.55, 1.0, 0.0), fill * 0.68)
                canvas = _add_glow(canvas, _col(0.84, 1.0, 0.10), ring * 0.99)
                # Glossy specular highlight dot on upper-left of bubble
                canvas = _add_glow(canvas, _col(1.0, 1.0, 0.85), (1.0 - _smoothstep(0.001, rad * 0.35, np.sqrt((x - (px - rad * 0.32)) ** 2 + (y - (py - rad * 0.32)) ** 2))) * fade * 0.95 * out_mask)
            else:
                # POP! Expanding broken toxic splash-ring mist burst!
                p_pop = (u - 0.78) / 0.22
                pop_r = max_r * (1.0 + 0.65 * p_pop)
                fade = 1.0 - p_pop
                ang_b = np.arctan2(y - py, x - px)
                spokes = (np.sin(ang_b * 6.0) > 0.15).astype(np.float32)
                burst = (1.0 - _smoothstep(0.003, 0.012, np.abs(d - pop_r))) * spokes * fade * out_mask
                canvas = _add_glow(canvas, _col(0.75, 1.0, 0.0), burst * 0.98)
        return canvas

    if preset == "ocean_abyss":
        motes = ((0.68, 0.74, 0.0, 0.024), (0.78, 0.54, 0.25, 0.019), (0.62, 0.38, 0.52, 0.022), (0.22, 0.82, 0.75, 0.020), (0.74, 0.82, 0.40, 0.016))
        for bx, by, off, rad in motes:
            u = (phase + off) % 1.0
            px = bx + 0.022 * math.sin(u * tau * 2.0 + off * 7.0)
            py = by - 0.18 * u
            fade = math.sin(u * math.pi)
            d = np.sqrt((x - px) ** 2 + (y - py) ** 2)
            rim = (1.0 - _smoothstep(0.003, 0.009, np.abs(d - rad))) * fade * out_mask
            canvas = _alpha_over(canvas, _col(0.0, 0.10, 0.24), (1.0 - _smoothstep(rad, rad + 0.011, d)) * fade * 0.82 * out_mask)
            canvas = _add_glow(canvas, _col(0.0, 0.96, 0.88), rim * 0.96)
            canvas = _add_glow(canvas, _col(0.85, 1.0, 1.0), (1.0 - _smoothstep(0.0, 0.008, np.sqrt((x - (px - rad * 0.35)) ** 2 + (y - (py - rad * 0.35)) ** 2))) * fade * out_mask)
        return canvas

    if preset == "obsidian_chrome":
        glint_env = (0.35 + 0.65 * (0.5 + 0.5 * math.sin(phase * tau * 2.0))) ** 2.2
        gx, gy = core_cx + 0.03, core_cy - 0.04
        dx, dy = x - gx, y - gy
        h_beam = np.exp(-((dy / 0.009) ** 2)) * np.exp(-((dx / 0.24) ** 2)) * glint_env * border_fade
        v_beam = np.exp(-((dx / 0.009) ** 2)) * np.exp(-((dy / 0.095) ** 2)) * glint_env * border_fade
        flare = np.clip(h_beam + v_beam, 0.0, 1.0)
        canvas = _add_glow(canvas, _col(0.60, 0.88, 1.0), flare * 0.72)
        canvas = _add_glow(canvas, _col(1.0, 1.0, 1.0), (flare ** 2.0) * 0.98)
        return canvas

    if preset == "magma_forge":
        sparks = ((0.64, 0.66, 0.0), (0.74, 0.50, 0.18), (0.56, 0.80, 0.37), (0.20, 0.76, 0.58), (0.78, 0.34, 0.76), (0.68, 0.72, 0.91))
        for sx, sy, off in sparks:
            u = (phase * 2.0 + off) % 1.0
            px = sx + 0.03 * math.sin(u * tau + off * 10.0)
            py = sy - 0.16 * u
            fade = math.sin(u * math.pi)
            d = np.sqrt((x - px) ** 2 + (y - py) ** 2)
            emb = (1.0 - _smoothstep(0.006, 0.017, d)) * fade * out_mask
            canvas = _alpha_over(canvas, _col(0.25, 0.02, 0.0), (1.0 - _smoothstep(0.014, 0.025, d)) * fade * 0.85 * out_mask)
            canvas = _add_glow(canvas, _col(1.0, 0.42, 0.0), emb * 0.98)
            canvas = _add_glow(canvas, _col(1.0, 0.96, 0.55), (1.0 - _smoothstep(0.002, 0.008, d)) * fade * 0.95 * out_mask)
        return canvas

    if preset == "royal_amethyst":
        cx_cr, cy_cr = wing_x + 0.11, max(0.20, wing_y - 0.16)
        bob = 0.014 * math.sin(phase * tau)
        cy_cr += bob
        base_y = cy_cr + 0.052
        d_cr = _sd_seg(x, y, cx_cr - 0.075, base_y, cx_cr + 0.075, base_y)
        d_cr = np.minimum(d_cr, _sd_seg(x, y, cx_cr - 0.075, base_y, cx_cr - 0.085, cy_cr - 0.005))
        d_cr = np.minimum(d_cr, _sd_seg(x, y, cx_cr + 0.075, base_y, cx_cr + 0.085, cy_cr - 0.005))
        d_cr = np.minimum(d_cr, _sd_seg(x, y, cx_cr - 0.085, cy_cr - 0.005, cx_cr - 0.035, cy_cr + 0.022))
        d_cr = np.minimum(d_cr, _sd_seg(x, y, cx_cr - 0.035, cy_cr + 0.022, cx_cr, cy_cr - 0.032))
        d_cr = np.minimum(d_cr, _sd_seg(x, y, cx_cr, cy_cr - 0.032, cx_cr + 0.035, cy_cr + 0.022))
        d_cr = np.minimum(d_cr, _sd_seg(x, y, cx_cr + 0.035, cy_cr + 0.022, cx_cr + 0.085, cy_cr - 0.005))
        canvas = _alpha_over(canvas, _col(0.14, 0.02, 0.22), (1.0 - _smoothstep(0.012, 0.024, d_cr)) * 0.95 * out_mask)
        canvas = _add_glow(canvas, _col(1.0, 0.84, 0.08), (1.0 - _smoothstep(0.005, 0.013, d_cr)) * 0.98 * out_mask)
        pts = ((cx_cr - 0.085, cy_cr - 0.010, 0.024), (cx_cr, cy_cr - 0.036, 0.032), (cx_cr + 0.085, cy_cr - 0.010, 0.024))
        for jx, jy, sz in pts:
            d_gem = np.abs(x - jx) + np.abs(y - jy)
            canvas = _alpha_over(canvas, _col(0.12, 0.0, 0.22), (1.0 - _smoothstep(sz, sz + 0.014, d_gem)) * 0.94 * out_mask)
            canvas = _alpha_over(canvas, _col(0.78, 0.35, 1.0), (1.0 - _smoothstep(sz * 0.45, sz, d_gem)) * 0.98 * out_mask)
            canvas = _add_glow(canvas, _col(1.0, 0.94, 0.65), (1.0 - _smoothstep(0.002, sz * 0.48, d_gem)) * 0.96 * out_mask)
        return canvas

    if preset == "hyper_coral":
        drops = ((0.68, 0.36, 0.0), (0.76, 0.46, 0.26), (0.64, 0.62, 0.52), (0.74, 0.28, 0.78))
        for dx0, dy0, off in drops:
            u = (phase + off) % 1.0
            px = dx0 + 0.09 * u
            py = dy0 - 0.06 * u + 0.11 * (u ** 2)
            fade = math.sin(u * math.pi)
            d = np.sqrt((x - px) ** 2 + (y - py) ** 2)
            canvas = _alpha_over(canvas, _col(0.02, 0.16, 0.18), (1.0 - _smoothstep(0.012, 0.022, d)) * fade * 0.86 * out_mask)
            canvas = _alpha_over(canvas, _col(0.0, 0.96, 0.84), (1.0 - _smoothstep(0.005, 0.013, d)) * fade * 0.96 * out_mask)
            canvas = _add_glow(canvas, _col(1.0, 0.95, 0.98), (1.0 - _smoothstep(0.0, 0.006, d)) * fade * 0.90 * out_mask)
        return canvas

    if preset == "laser_lemon":
        rng = random.Random(frame_idx * 97 + 13)
        for _ in range(3):
            sx = rng.uniform(0.58, 0.84)
            sy = rng.uniform(0.20, 0.78)
            st = _star4(x - sx, y - sy, r_core=0.014, arm=0.044) * out_mask
            canvas = _alpha_over(canvas, _col(0.10, 0.12, 0.0), st * 0.85)
            canvas = _add_glow(canvas, _col(0.95, 1.0, 0.0), st * 0.98)
            canvas = _add_glow(canvas, _col(1.0, 1.0, 1.0), (st ** 2.2) * 0.95)
        return canvas

    if preset == "rose_gold":
        stars = ((0.70, 0.28, 0.0), (0.76, 0.56, 0.33), (0.24, 0.74, 0.66), (0.60, 0.76, 0.85))
        for sx, sy, off in stars:
            tw = max(0.0, math.sin((phase + off) * tau)) ** 2.0
            if tw > 0.05:
                st = _star4(x - sx, y - sy, r_core=0.015, arm=0.048) * tw * out_mask
                canvas = _alpha_over(canvas, _col(0.18, 0.06, 0.08), st * 0.75)
                canvas = _add_glow(canvas, _col(1.0, 0.82, 0.72), st * 0.98)
                canvas = _add_glow(canvas, _col(1.0, 1.0, 1.0), (st ** 2.0) * 0.95)
        return canvas

    if preset == "void_walker":
        for k in range(5):
            u = (phase + k * 0.20) % 1.0
            ang = k * (tau / 5.0) + u * 2.4
            rad = 0.34 * (1.0 - u) + 0.08
            px = core_cx + 0.10 + math.cos(ang) * rad
            py = core_cy + 0.04 + math.sin(ang) * rad
            fade = math.sin(u * math.pi)
            d = np.sqrt((x - px) ** 2 + (y - py) ** 2)
            mote = (1.0 - _smoothstep(0.006, 0.016, d)) * fade * out_mask
            canvas = _alpha_over(canvas, obs, (1.0 - _smoothstep(0.014, 0.024, d)) * fade * 0.92 * out_mask)
            canvas = _add_glow(canvas, _col(0.0, 0.96, 1.0), mote * 0.98)
        return canvas

    if preset == "cotton_candy":
        puffs = ((0.70, 0.30, 0.0, True), (0.76, 0.56, 0.25, False), (0.24, 0.74, 0.52, True), (0.62, 0.76, 0.78, False))
        for px, py, off, is_pink in puffs:
            tw = 0.35 + 0.65 * max(0.0, math.sin((phase + off) * tau))
            st = _star4(x - px, y - py, r_core=0.017, arm=0.042) * tw * out_mask
            col = _col(1.0, 0.48, 0.82) if is_pink else _col(0.36, 0.88, 1.0)
            canvas = _alpha_over(canvas, _col(0.14, 0.06, 0.22), st * 0.78)
            canvas = _add_glow(canvas, col, st * 0.98)
            canvas = _add_glow(canvas, _col(1.0, 1.0, 1.0), (st ** 2.2) * 0.90)
        return canvas

    if preset == "copper_spark":
        for k in range(5):
            u = (phase * 2.0 + k * 0.21) % 1.0
            ang = 0.35 + k * 0.22
            dist = 0.04 + u * 0.24
            sx = wing_x + math.cos(ang) * dist
            sy = wing_y + 0.06 + math.sin(ang) * dist + 0.08 * (u ** 2)
            ex = sx - math.cos(ang) * 0.048
            ey = sy - math.sin(ang) * 0.048
            fade = (1.0 - u) * _smoothstep(0.0, 0.15, u)
            d_sp = _sd_seg(x, y, sx, sy, ex, ey)
            sp = (1.0 - _smoothstep(0.003, 0.010, d_sp)) * fade * out_mask
            canvas = _alpha_over(canvas, _col(0.22, 0.06, 0.0), (1.0 - _smoothstep(0.008, 0.016, d_sp)) * fade * 0.85 * out_mask)
            canvas = _add_glow(canvas, _col(1.0, 0.58, 0.12), sp * 0.98)
            canvas = _add_glow(canvas, _col(1.0, 0.96, 0.75), (sp ** 2.0) * 0.95)
        return canvas

    if preset == "desert_mirage":
        for k in range(4):
            u = (phase + k * 0.25) % 1.0
            px = 0.56 + u * 0.28
            py = 0.28 + k * 0.14 + 0.025 * math.sin(u * tau * 2.0)
            fade = math.sin(u * math.pi)
            d = np.sqrt((x - px) ** 2 + (y - py) ** 2)
            canvas = _add_glow(canvas, _col(1.0, 0.80, 0.20), (1.0 - _smoothstep(0.004, 0.013, d)) * fade * 0.92 * out_mask)
        return canvas

    return canvas


# =============================================================================
# 2. UNIQUE THEME x OUTSIDE EFFECT SYNERGIES (11 MUTATED OUTSIDE EFFECTS!)
#    Returns (handled: bool, canvas)
# =============================================================================

def render_synergy_outside(
    canvas,
    preset: str,
    outside_effect: str,
    mode: str,
    x,
    y,
    sd_blade,
    verts,
    phase: float,
    theta: float,
    frame_idx: int,
    border_fade,
    c_outline,
    c_pattern,
    c_core,
):
    tau = 2.0 * math.pi
    obs = _col(0.0, 0.0, 0.0)
    out_mask = _smoothstep(0.014, 0.024, sd_blade) * border_fade

    # 1) magma_forge + spark_orbit -> Orbiting Flaming Meteorites with fiery curved trails!
    if preset == "magma_forge" and outside_effect == "spark_orbit":
        ocx, ocy = (0.43, 0.46) if mode in ("arrow", "help") else (0.45, 0.44)
        for k in range(3):
            base_ang = phase * tau + k * (tau / 3.0)
            for step in range(6, 0, -1):
                a_t = base_ang - step * 0.12
                tx = ocx + math.cos(a_t) * 0.34
                ty = ocy + math.sin(a_t) * 0.36
                d_t = np.sqrt((x - tx) ** 2 + (y - ty) ** 2)
                d_t = np.where(sd_blade > 0.018, d_t, 1e9)
                rad = 0.030 * (1.0 - step / 7.5)
                fade = (1.0 - step / 7.0) ** 1.3
                canvas = _alpha_over(canvas, _col(0.24, 0.02, 0.0), (1.0 - _smoothstep(rad, rad + 0.016, d_t)) * fade * 0.85 * border_fade)
                canvas = _add_glow(canvas, _col(1.0, 0.28 + 0.08 * (6 - step), 0.0), (1.0 - _smoothstep(rad * 0.3, rad, d_t)) * fade * 0.95 * border_fade)
            mx = ocx + math.cos(base_ang) * 0.34
            my = ocy + math.sin(base_ang) * 0.36
            d_m = np.sqrt((x - mx) ** 2 + (y - my) ** 2)
            d_m = np.where(sd_blade > 0.018, d_m, 1e9)
            canvas = _alpha_over(canvas, obs, (1.0 - _smoothstep(0.036, 0.052, d_m)) * 0.96 * border_fade)
            canvas = _alpha_over(canvas, _col(1.0, 0.42, 0.0), (1.0 - _smoothstep(0.020, 0.036, d_m)) * 0.99 * border_fade)
            canvas = _add_glow(canvas, _col(1.0, 0.96, 0.60), (1.0 - _smoothstep(0.005, 0.020, d_m)) * 0.98 * border_fade)
        return True, canvas

    # 2) sakura_blade + spark_orbit -> Whirling 6-Petal Sakura Blossom Vortex!
    if preset == "sakura_blade" and outside_effect == "spark_orbit":
        ocx, ocy = (0.43, 0.46) if mode in ("arrow", "help") else (0.45, 0.44)
        for k in range(6):
            ang = phase * tau + k * (tau / 6.0)
            rad = 0.33 + 0.035 * math.sin(phase * tau * 2.0 + k * 2.1)
            sx = ocx + math.cos(ang) * rad
            sy = ocy + math.sin(ang) * (rad * 1.06)
            spin = ang + phase * tau
            ca, sa = math.cos(spin), math.sin(spin)
            dx, dy = x - sx, y - sy
            rx, ry = dx * ca - dy * sa, dx * sa + dy * ca
            d_pet = np.sqrt((rx / 0.038) ** 2 + (ry / 0.020) ** 2)
            d_pet = np.where(sd_blade > 0.018, d_pet, 1e9)
            p_col = _col(1.0, 0.45, 0.76) if (k % 2 == 0) else _col(1.0, 0.78, 0.90)
            canvas = _alpha_over(canvas, _col(0.28, 0.02, 0.14), (1.0 - _smoothstep(1.0, 1.45, d_pet)) * 0.94 * border_fade)
            canvas = _alpha_over(canvas, p_col, (1.0 - _smoothstep(0.45, 1.0, d_pet)) * 0.99 * border_fade)
            canvas = _add_glow(canvas, _col(1.0, 0.96, 0.99), (1.0 - _smoothstep(0.0, 0.48, d_pet)) * 0.85 * border_fade)
        return True, canvas

    # 3) royal_amethyst + spark_orbit -> Orbiting Star-Cut Crown Jewels linked by a Golden Filigree Halo!
    if preset == "royal_amethyst" and outside_effect == "spark_orbit":
        ocx, ocy = (0.43, 0.46) if mode in ("arrow", "help") else (0.45, 0.44)
        r_orb = np.sqrt(((x - ocx) / 0.34) ** 2 + ((y - ocy) / 0.36) ** 2)
        d_halo = np.abs(r_orb - 1.0) * 0.35
        halo = (1.0 - _smoothstep(0.005, 0.014, d_halo)) * out_mask
        canvas = _alpha_over(canvas, _col(0.14, 0.02, 0.22), (1.0 - _smoothstep(0.012, 0.024, d_halo)) * 0.85 * out_mask)
        canvas = _add_glow(canvas, _col(1.0, 0.84, 0.12), halo * 0.90)
        for k in range(4):
            ang = phase * tau + k * (math.pi / 2.0)
            sx = ocx + math.cos(ang) * 0.34
            sy = ocy + math.sin(ang) * 0.36
            st = _star4(x - sx, y - sy, r_core=0.028, arm=0.062) * out_mask
            col = _col(1.0, 0.84, 0.10) if (k % 2 == 0) else _col(0.75, 0.32, 1.0)
            canvas = _alpha_over(canvas, _col(0.12, 0.0, 0.20), (1.0 - _smoothstep(0.036, 0.054, np.abs(x - sx) + np.abs(y - sy))) * 0.94 * out_mask)
            canvas = _alpha_over(canvas, col, st * 0.98)
            canvas = _add_glow(canvas, _col(1.0, 0.98, 0.82), (st ** 2.2) * 0.95)
        return True, canvas

    # 4) void_walker + quantum_loops -> Black Hole Event Horizon Accretion Ring + Lensing Streaks!
    if preset == "void_walker" and outside_effect == "quantum_loops":
        qcx, qcy = (0.48, 0.44) if mode in ("arrow", "help") else (0.50, 0.42)
        dx, dy = x - qcx, y - qcy
        rq = np.sqrt(dx * dx + dy * dy) + 1e-8
        ang = np.arctan2(dy, dx)
        void_band = (1.0 - _smoothstep(0.025, 0.062, np.abs(rq - 0.24))) * out_mask
        canvas = _alpha_over(canvas, obs, void_band * 0.96)
        r1 = 0.28 + 0.024 * np.sin(3.0 * ang - phase * tau * 3.0)
        r2 = 0.195 + 0.018 * np.cos(4.0 * ang + phase * tau * 2.0)
        a1 = (1.0 - _smoothstep(0.006, 0.020, np.abs(rq - r1))) * out_mask
        a2 = (1.0 - _smoothstep(0.005, 0.016, np.abs(rq - r2))) * out_mask
        canvas = _add_glow(canvas, _col(0.55, 0.08, 1.0), a1 * 0.98)
        canvas = _add_glow(canvas, _col(0.0, 0.96, 1.0), a2 * 0.98)
        return True, canvas

    # 5) arctic_frost + electric_arcs -> Frozen Crystalline Dendritic Ice-Fracture Branches!
    if preset == "arctic_frost" and outside_effect == "electric_arcs":
        segs = []
        anchors = (
            (verts[0][0] + 0.03, verts[0][1] + 0.06, verts[8][0] + 0.14, verts[8][1] - 0.12),
            (verts[1][0] - 0.02, verts[1][1] - 0.08, verts[1][0] + 0.12, verts[1][1] + 0.14),
            (verts[5][0] + 0.02, verts[5][1] - 0.02, verts[8][0] + 0.12, verts[8][1] + 0.18),
        )
        for ax, ay, bx, by in anchors:
            mx, my = 0.5 * (ax + bx), 0.5 * (ay + by)
            segs.append((ax, ay, mx, my))
            segs.append((mx, my, bx, by))
            dx, dy = bx - ax, by - ay
            for sgn in (-1.0, 1.0):
                ca, sa = math.cos(sgn * 1.047), math.sin(sgn * 1.047)
                ex = mx + (dx * ca - dy * sa) * 0.36
                ey = my + (dx * sa + dy * ca) * 0.36
                segs.append((mx, my, ex, ey))
        d_ice = np.full_like(x, 1e9, dtype=np.float32)
        for ax, ay, bx, by in segs:
            d_ice = np.minimum(d_ice, _sd_seg(x, y, ax, ay, bx, by))
        d_ice = np.where(sd_blade > 0.015, d_ice, 1e9)
        shimmer = 0.72 + 0.28 * np.sin((x + y) * 16.0 - phase * tau * 2.0)
        canvas = _alpha_over(canvas, _col(0.02, 0.12, 0.28), (1.0 - _smoothstep(0.012, 0.024, d_ice)) * 0.90 * border_fade)
        canvas = _add_glow(canvas, _col(0.25, 0.88, 1.0), (1.0 - _smoothstep(0.005, 0.014, d_ice)) * shimmer * 0.98 * border_fade)
        canvas = _add_glow(canvas, _col(1.0, 1.0, 1.0), (1.0 - _smoothstep(0.002, 0.007, d_ice)) * shimmer * 0.98 * border_fade)
        return True, canvas

    # 6) blue_inferno + soft_glow -> Pulsing Supernova Plasma Shockwave Corona!
    if preset == "blue_inferno" and outside_effect == "soft_glow":
        d_out = np.maximum(sd_blade - 0.010, 0.0)
        ang = np.arctan2(y - 0.42, x - 0.30)
        rays = 0.65 + 0.35 * np.sin(ang * 12.0 - phase * tau * 2.0)
        ring_r = 0.02 + 0.10 * phase
        shock = (1.0 - _smoothstep(0.008, 0.024, np.abs(d_out - ring_r))) * (1.0 - phase) * out_mask
        corona = np.exp(-((d_out / (0.068 * rays)) ** 1.4)) * out_mask
        canvas = _alpha_over(canvas, _col(0.0, 0.42, 1.0), corona * 0.78)
        canvas = _add_glow(canvas, _col(0.0, 0.92, 1.0), corona * 0.68)
        canvas = _add_glow(canvas, _col(0.85, 0.98, 1.0), shock * 0.96)
        return True, canvas

    # 7) toxic_venom + soft_glow -> Churning Radioactive Fallout Haze + Geiger Sparks!
    if preset == "toxic_venom" and outside_effect == "soft_glow":
        d_out = np.maximum(sd_blade - 0.010, 0.0)
        swirl = 0.55 + 0.45 * np.sin(x * 22.0 + theta) * np.cos(y * 22.0 - theta * 2.0)
        haze = np.exp(-((d_out / 0.088) ** 1.45)) * swirl * out_mask
        t_tox = np.clip(0.5 + 0.5 * np.sin((x - y) * 14.0 - theta), 0.0, 1.0)[..., None]
        tox_col = _col(0.66, 1.0, 0.0) * t_tox + _col(0.68, 0.0, 1.0) * (1.0 - t_tox)
        canvas = _alpha_over(canvas, _col(0.06, 0.14, 0.0), haze * 0.72)
        canvas = _add_glow(canvas, tox_col, haze * 0.95)
        rng = random.Random(frame_idx * 53 + 7)
        for _ in range(4):
            gx = rng.uniform(0.14, 0.80)
            gy = rng.uniform(0.14, 0.84)
            d_g = np.sqrt((x - gx) ** 2 + (y - gy) ** 2)
            canvas = _add_glow(canvas, _col(0.95, 1.0, 0.40), (1.0 - _smoothstep(0.004, 0.012, d_g)) * out_mask * 0.95)
        return True, canvas

    # 8) crimson_katana + prism_aura -> 3 High-Speed Anime Katana Afterimage Phantom Blades!
    if preset == "crimson_katana" and outside_effect == "prism_aura":
        from generate_cursors import sd_polygon
        for idx, (ox, oy, alpha_k, col_k) in enumerate((
            (0.045, 0.025, 0.90, _col(1.0, 0.10, 0.25)),
            (0.090, 0.050, 0.65, _col(0.92, 0.96, 1.0)),
            (0.135, 0.075, 0.42, _col(1.0, 0.10, 0.25)),
        )):
            pulse = 0.75 + 0.25 * math.sin(phase * tau * 2.0 - idx * 1.1)
            sd_echo = sd_polygon(x - ox, y - oy, verts)
            edge = (1.0 - _smoothstep(0.005, 0.018, np.abs(sd_echo))) * out_mask * alpha_k * pulse
            canvas = _alpha_over(canvas, obs, edge * 0.70)
            canvas = _add_glow(canvas, col_k, edge * 0.98)
        return True, canvas

    # 9) synthwave_84 + prism_aura -> 80s VHS Horizontal RGB Scanline Glitch Split!
    if preset == "synthwave_84" and outside_effect == "prism_aura":
        from generate_cursors import sd_polygon
        band = np.floor(y * 14.0)
        jit = np.sin(band * 11.7 + frame_idx * 2.3)
        gl_shift = np.where(np.abs(jit) > 0.55, jit * 0.068, 0.028 * np.sign(jit + 1e-6))
        sd_c = sd_polygon(x - gl_shift, y, verts)
        sd_m = sd_polygon(x + gl_shift, y, verts)
        scan = 0.60 + 0.40 * np.sin(y * 160.0)
        e_c = (1.0 - _smoothstep(0.005, 0.018, np.abs(sd_c))) * out_mask * scan
        e_m = (1.0 - _smoothstep(0.005, 0.018, np.abs(sd_m))) * out_mask * scan
        canvas = _alpha_over(canvas, obs, np.maximum(e_c, e_m) * 0.68)
        canvas = _add_glow(canvas, _col(0.0, 0.96, 1.0), e_c * 0.98)
        canvas = _add_glow(canvas, _col(1.0, 0.05, 0.55), e_m * 0.98)
        return True, canvas

    # 10) celestial_nebula + spark_orbit -> Solar System Orrery (miniature planets & moons on starlight orbits!)
    if preset == "celestial_nebula" and outside_effect == "spark_orbit":
        ocx, ocy = (0.44, 0.46) if mode in ("arrow", "help") else (0.46, 0.44)
        r_in = np.sqrt(((x - ocx) / 0.27) ** 2 + ((y - ocy) / 0.29) ** 2)
        r_out = np.sqrt(((x - ocx) / 0.37) ** 2 + ((y - ocy) / 0.39) ** 2)
        d_tr = np.minimum(np.abs(r_in - 1.0) * 0.28, np.abs(r_out - 1.0) * 0.38)
        track = (1.0 - _smoothstep(0.004, 0.011, d_tr)) * out_mask
        canvas = _alpha_over(canvas, _col(0.03, 0.05, 0.16), (1.0 - _smoothstep(0.009, 0.018, d_tr)) * 0.72 * out_mask)
        canvas = _add_glow(canvas, _col(0.55, 0.72, 1.0), track * 0.72)
        bodies = (
            (0.27, 0.29, 2.0, 0.4, 0.026, _col(1.0, 0.42, 0.84), False),
            (0.37, 0.39, 1.0, 2.2, 0.034, _col(0.48, 0.68, 1.0), True),
            (0.37, 0.39, 1.0, 5.1, 0.022, _col(0.95, 0.96, 1.0), False),
        )
        for rx_o, ry_o, spd, off, rad, col_b, ringed in bodies:
            ang = phase * tau * spd + off
            bx = ocx + math.cos(ang) * rx_o
            by = ocy + math.sin(ang) * ry_o
            dx, dy = x - bx, y - by
            d_b = np.sqrt(dx * dx + dy * dy)
            d_b = np.where(sd_blade > 0.016, d_b, 1e9)
            canvas = _alpha_over(canvas, _col(0.03, 0.04, 0.14), (1.0 - _smoothstep(rad, rad + 0.014, d_b)) * 0.95 * border_fade)
            canvas = _alpha_over(canvas, col_b, (1.0 - _smoothstep(rad * 0.55, rad, d_b)) * 0.99 * border_fade)
            canvas = _add_glow(canvas, _col(1.0, 1.0, 1.0), (1.0 - _smoothstep(0.0, rad * 0.45, np.sqrt((dx + rad * 0.3) ** 2 + (dy + rad * 0.3) ** 2))) * 0.92 * out_mask)
            if ringed:
                r_rg = np.abs(np.sqrt((dx / (rad * 1.9)) ** 2 + (dy / (rad * 0.65)) ** 2) - 1.0) * rad
                canvas = _add_glow(canvas, _col(1.0, 0.55, 0.90), (1.0 - _smoothstep(0.003, 0.009, r_rg)) * out_mask * 0.96)
        return True, canvas

    # 11) celestial_nebula + quantum_loops -> Milky Way Spiral Halo (starry pink-blue nebula arms + comets!)
    if preset == "celestial_nebula" and outside_effect == "quantum_loops":
        qcx, qcy = (0.48, 0.44) if mode in ("arrow", "help") else (0.50, 0.42)
        dx, dy = x - qcx, y - qcy
        rq = np.sqrt(dx * dx + dy * dy) + 1e-8
        ang = np.arctan2(dy, dx)
        arm1 = np.abs(rq - (0.27 + 0.040 * np.sin(3.0 * ang - phase * tau * 2.0)))
        arm2 = np.abs(rq - (0.20 + 0.032 * np.cos(3.0 * ang + phase * tau * 2.0)))
        d_arm = np.minimum(arm1, arm2)
        canvas = _alpha_over(canvas, _col(0.03, 0.04, 0.14), (1.0 - _smoothstep(0.024, 0.052, d_arm)) * 0.90 * out_mask)
        canvas = _add_glow(canvas, _col(0.48, 0.68, 1.0), (1.0 - _smoothstep(0.008, 0.030, arm1)) * 0.96 * out_mask)
        canvas = _add_glow(canvas, _col(1.0, 0.38, 0.84), (1.0 - _smoothstep(0.008, 0.028, arm2)) * 0.96 * out_mask)
        for k in range(3):
            p_ang = phase * tau + k * (tau / 3.0)
            pr = 0.27 + 0.040 * math.sin(3.0 * p_ang - phase * tau * 2.0)
            cx_s = qcx + math.cos(p_ang) * pr
            cy_s = qcy + math.sin(p_ang) * pr
            st = _star4(x - cx_s, y - cy_s, r_core=0.016, arm=0.046) * out_mask
            canvas = _add_glow(canvas, _col(1.0, 1.0, 1.0), st * 0.98)
        return True, canvas

    # 12) celestial_nebula + celestial_cosmos -> WRATH OF THE GODS (4.0s / 120-frame SINGLE COLOSSAL CENTERPIECE!):
    #     Act 1 (0.00-0.34): Avatar of Emptiness's JAGGED IRON STAR (tectonic obsidian-iron core -> crimson fissures -> beams & shattering plates!)
    #     Act 2 (0.34-0.62): Nameless Deity's RADIANT DIVINE SUN (boiling solar plasma + divine cross-flares + fireballs -> violently CRUSHED!)
    #     Act 3 (0.62-1.00): Nameless Deity's SUPERMASSIVE BLACK HOLE (shockwave -> colossal event horizon + wide Keplerian gravity pull -> freezes back!)
    if preset == "celestial_nebula" and outside_effect == "celestial_cosmos":
        cx, cy = 0.72, 0.56
        dx, dy = x - cx, y - cy
        r = np.sqrt(dx * dx + dy * dy) + 1e-6
        ang = np.arctan2(dy, dx)
        bca, bsa = math.cos(-0.30), math.sin(-0.30)
        brx = dx * bca - dy * bsa
        bry = dx * bsa + dy * bca

        # Compute clean, smooth weights across all 3 acts (100% seamless at phase 0.0 == 1.0)
        iron_w = 0.0
        iron_scale = 1.0
        crack_t = 0.0
        sun_w = 0.0
        sun_scale = 1.0
        crush_t = 0.0
        bh_w = 0.0
        bh_scale = 1.0
        flash_w = 0.0
        shock_r = -1.0
        shock_w = 0.0
        shock_col = _col(1.0, 0.78, 0.25)

        if phase < 0.30:
            # ACT 1: Colossal Jagged Iron Star compresses & fractures violently!
            iron_w = 1.0
            if phase < 0.04:
                crack_t = (phase / 0.04) * 0.12
            elif phase < 0.20:
                crack_t = 0.12 + 0.88 * (((phase - 0.04) / 0.16) ** 1.25)
            else:
                crack_t = 1.0
            iron_scale = 1.0 - 0.14 * crack_t
        elif phase < 0.36:
            # Transition 1->2: Shattering Iron Star core ignites explosively into Nameless Deity Sun!
            u = (phase - 0.30) / 0.06
            iron_w = max(0.0, 1.0 - u * 1.6)
            crack_t = 1.0
            iron_scale = 0.86 + 0.22 * u
            sun_w = u ** 0.75
            sun_scale = 0.42 + 0.58 * (u ** 0.70)
            flash_w = math.sin(u * math.pi) ** 1.2 * 0.95
            shock_r = 0.07 + 0.24 * (u ** 0.75)
            shock_w = (1.0 - u) * 0.80
            shock_col = _col(1.0, 0.22, 0.35)
        elif phase < 0.54:
            # ACT 2: Full Colossal Nameless Deity Radiant Sun!
            sun_w = 1.0
            sun_scale = 1.0 + 0.035 * math.sin(phase * tau * 6.0)
        elif phase < 0.62:
            # THE ICONIC NAMELESS DEITY CRUSH: Sun violently crushed into blinding singularity pinch!
            u = (phase - 0.54) / 0.08
            crush_t = u
            sun_w = 1.0 - 0.25 * u
            sun_scale = 1.0 - 0.82 * (u ** 1.45)
            flash_w = u ** 1.5
        elif phase < 0.68:
            # Singularity Detonation: Expanding Golden Shockwave + Massive Black Hole tears open!
            u = (phase - 0.62) / 0.06
            bh_w = u ** 0.65
            bh_scale = 0.30 + 0.70 * (u ** 0.60)
            flash_w = (1.0 - u) ** 1.25
            shock_r = 0.06 + 0.30 * (u ** 0.72)
            shock_w = (1.0 - u) ** 0.75
            shock_col = _col(1.0, 0.80, 0.26)
        elif phase < 0.92:
            # ACT 3: Full Supermassive Nameless Deity Black Hole + Screen-Wide Gravity Pull!
            bh_w = 1.0
            bh_scale = 1.0
            if phase < 0.73:
                u2 = (phase - 0.68) / 0.05
                shock_r = 0.36 + 0.08 * u2
                shock_w = (1.0 - u2) * 0.24
                shock_col = _col(1.0, 0.80, 0.26)
        else:
            # Transition 3->1: Heat-Death Entropy Freeze -> cools smoothly back into Jagged Iron Star!
            u = (phase - 0.92) / 0.08
            bh_w = max(0.0, 1.0 - u * 1.45)
            bh_scale = max(0.35, 1.0 - 0.55 * u)
            iron_w = max(0.0, (u - 0.15) / 0.85) ** 0.80
            iron_scale = 0.62 + 0.38 * (u ** 0.70)
            crack_t = max(0.0, (1.0 - u) * 0.65)
            flash_w = math.sin(u * math.pi) ** 1.5 * 0.55

        # =====================================================================
        # RENDER ACT 1: AVATAR OF EMPTINESS — COLOSSAL JAGGED IRON STAR
        # =====================================================================
        if iron_w > 0.01:
            r_base = 0.148 * iron_scale
            # Crisp heavy forged-iron celestial sphere with sharp angular armor bevels (NO blobby silhouette!)
            r_edge = r_base

            # Deep cosmic void contrast backing + eerie blood-crimson entropy rim
            canvas = _alpha_over(canvas, _col(0.02, 0.01, 0.04), (1.0 - _smoothstep(r_edge + 0.008, r_edge + 0.044, r)) * 0.92 * iron_w * out_mask)
            canvas = _add_glow(canvas, _col(0.88, 0.06, 0.22), (1.0 - _smoothstep(r_edge - 0.005, r_edge + 0.036, r)) * (0.35 + 0.65 * crack_t) * iron_w * out_mask)

            # 4 sharp rotating dark-iron orbital shards / dead-star remnants hugging the iron star!
            for d_k in range(4):
                da = d_k * (tau / 4.0) + phase * tau * 2.0 + 0.35
                dr = r_base + 0.048 + 0.010 * math.sin(phase * tau * 4.0 + d_k)
                dkx = cx + math.cos(da) * dr
                dky = cy + math.sin(da) * (dr * 0.78)
                d_deb = np.sqrt((x - dkx) ** 2 + (y - dky) ** 2)
                canvas = _alpha_over(canvas, _col(0.03, 0.01, 0.05), (1.0 - _smoothstep(0.016, 0.026, d_deb)) * 0.90 * iron_w * out_mask)
                canvas = _alpha_over(canvas, _col(0.68, 0.76, 0.88), (1.0 - _smoothstep(0.006, 0.015, d_deb)) * 0.98 * iron_w * out_mask)
                canvas = _add_glow(canvas, _col(1.0, 0.18, 0.34), (1.0 - _smoothstep(0.003, 0.012, d_deb)) * (0.45 + 0.55 * crack_t) * iron_w * out_mask)

            # Piercing crimson-white degeneracy energy beams blasting out of the Iron Star's cracks!
            if 0.14 <= phase <= 0.34:
                u_b = (phase - 0.14) / 0.20
                b_env = math.sin(u_b * math.pi) ** 0.65
                b_len = r_base + 0.04 + 0.16 * (u_b ** 0.70)
                for b_ang in (0.28, 1.32, 2.38, 3.45, 4.52, 5.58):
                    bx1 = cx + math.cos(b_ang) * (r_base * 0.45)
                    by1 = cy + math.sin(b_ang) * (r_base * 0.45)
                    bx2 = cx + math.cos(b_ang) * b_len
                    by2 = cy + math.sin(b_ang) * b_len
                    db = _sd_seg(x, y, bx1, by1, bx2, by2)
                    canvas = _alpha_over(canvas, _col(0.05, 0.0, 0.02), (1.0 - _smoothstep(0.011, 0.024, db)) * b_env * 0.78 * out_mask)
                    canvas = _add_glow(canvas, _col(1.0, 0.10, 0.26), (1.0 - _smoothstep(0.004, 0.016, db)) * b_env * 0.98 * out_mask)
                    canvas = _add_glow(canvas, _col(1.0, 0.96, 0.98), (1.0 - _smoothstep(0.001, 0.007, db)) * b_env * 0.98 * out_mask)

            # Heavy Forged Obsidian-Iron & Cold Titanium Faceted Dead-Star Core!
            iron_mask = (1.0 - _smoothstep(r_edge - 0.010, r_edge + 0.004, r)) * iron_w * out_mask
            # Sharp crystalline metallic facets + dark carved obsidian fault lines (unmistakable forged iron star!)
            f_hex = np.abs(np.cos(ang * 3.0 + r * 14.0)) * np.abs(np.sin(dx * 42.0 - dy * 36.0))
            facet_v = np.clip(0.25 + 0.75 * (f_hex ** 0.55), 0.0, 1.0)
            lit = np.clip(0.62 - (dx * 3.8 + dy * 3.8), 0.0, 1.0)
            iron_rgb = (
                _col(0.08, 0.09, 0.14) * (1.0 - lit[..., None])
                + (_col(0.74, 0.82, 0.94) * facet_v[..., None] + _col(0.22, 0.26, 0.36) * (1.0 - facet_v[..., None])) * lit[..., None]
            )
            # Etched dark crimson-obsidian pre-fracture seams visible even at phase=0!
            seam_paths = (
                ((0.00, 0.00), (0.068, 0.025), (0.140, 0.042)),
                ((0.00, 0.00), (0.025, 0.072), (0.036, 0.145)),
                ((0.00, 0.00), (-0.060, 0.048), (-0.115, 0.105)),
                ((0.00, 0.00), (-0.072, -0.022), (-0.142, -0.038)),
                ((0.00, 0.00), (-0.022, -0.070), (-0.045, -0.140)),
                ((0.00, 0.00), (0.056, -0.052), (0.118, -0.095)),
            )
            core_heat = (1.0 - _smoothstep(0.0, r_base * 0.85, r)) * crack_t
            iron_rgb = iron_rgb * (1.0 - 0.52 * core_heat[..., None]) + _col(0.92, 0.08, 0.24) * (0.52 * core_heat[..., None])
            canvas = _alpha_over(canvas, np.clip(iron_rgb, 0.0, 1.0), iron_mask * 0.99)
            # Razor cold-titanium metallic rim & specular glint
            canvas = _add_glow(canvas, _col(0.92, 0.96, 1.0), (1.0 - _smoothstep(0.002, 0.010, np.abs(r - r_edge))) * iron_w * out_mask * 0.85)
            canvas = _add_glow(canvas, _col(0.98, 0.99, 1.0), (1.0 - _smoothstep(0.0, 0.038, np.sqrt((dx + 0.045) ** 2 + (dy + 0.045) ** 2))) * iron_mask * 0.80)

            # 6 Deep Jagged Tectonic Fissures (smoldering dark-red fault lines at rest -> blazing scarlet-white on compression!)
            sc_c = (0.65 + 0.35 * crack_t) * iron_scale
            for p0, p1, p2 in seam_paths:
                dc1 = _sd_seg(dx, dy, p0[0] * sc_c, p0[1] * sc_c, p1[0] * sc_c, p1[1] * sc_c)
                dc2 = _sd_seg(dx, dy, p1[0] * sc_c, p1[1] * sc_c, p2[0] * sc_c, p2[1] * sc_c)
                d_cr = np.minimum(dc1, dc2)
                # Dark carved trench in iron shell even when crack_t == 0
                canvas = _alpha_over(canvas, _col(0.04, 0.01, 0.03), (1.0 - _smoothstep(0.004, 0.012, d_cr)) * iron_mask * 0.85)
                glow_i = 0.30 + 0.70 * crack_t
                canvas = _add_glow(canvas, _col(1.0, 0.08, 0.24), (1.0 - _smoothstep(0.003, 0.018 * glow_i + 0.004, d_cr)) * iron_mask * glow_i)
                if crack_t > 0.05:
                    canvas = _add_glow(canvas, _col(1.0, 0.94, 0.96), (1.0 - _smoothstep(0.001, 0.008, d_cr)) * iron_mask * crack_t * 0.98)
            if crack_t > 0.05:
                canvas = _add_glow(canvas, _col(1.0, 0.22, 0.36), (1.0 - _smoothstep(0.0, 0.055 * crack_t, r)) * iron_mask * crack_t * 0.95)
                canvas = _add_glow(canvas, _col(1.0, 0.98, 1.0), (1.0 - _smoothstep(0.0, 0.028 * crack_t, r)) * iron_mask * crack_t * 0.98)

            # 7 Chunky Shattering Iron Hull Shards blasting radially outward!
            if 0.18 <= phase <= 0.36:
                u_sh = (phase - 0.18) / 0.18
                sh_env = math.sin(u_sh * math.pi) ** 0.65
                for s_k in range(7):
                    s_ang = s_k * (tau / 7.0) + 0.35
                    s_dist = r_base * 0.85 + 0.175 * (u_sh ** 0.68)
                    sx = cx + math.cos(s_ang) * s_dist
                    sy = cy + math.sin(s_ang) * s_dist
                    d_sh = np.sqrt((x - sx) ** 2 + (y - sy) ** 2)
                    s_rad = 0.024 * (1.0 - 0.30 * u_sh)
                    canvas = _alpha_over(canvas, _col(0.03, 0.01, 0.05), (1.0 - _smoothstep(s_rad + 0.005, s_rad + 0.014, d_sh)) * sh_env * 0.92 * out_mask)
                    canvas = _alpha_over(canvas, _col(0.68, 0.76, 0.88), (1.0 - _smoothstep(s_rad * 0.35, s_rad, d_sh)) * sh_env * 0.98 * out_mask)
                    canvas = _add_glow(canvas, _col(1.0, 0.18, 0.34), (1.0 - _smoothstep(s_rad * 0.45, s_rad + 0.010, d_sh)) * sh_env * 0.90 * out_mask)

        # =====================================================================
        # RENDER ACT 2: NAMELESS DEITY — COLOSSAL RADIANT DIVINE SUN + CRUSH!
        # =====================================================================
        if sun_w > 0.01:
            r_sun = 0.158 * sun_scale
            # Dark warm contrast halo so the blazing Sun pops dramatically on white backgrounds!
            canvas = _alpha_over(canvas, _col(0.10, 0.03, 0.01), (1.0 - _smoothstep(r_sun + 0.018, r_sun + 0.088, r)) * 0.88 * sun_w * out_mask)

            # Regal Nameless Deity 4-point + 8-point Divine Starlight Cross-Flares!
            flare_rot = phase * tau * 1.0
            cf, sf = math.cos(flare_rot), math.sin(flare_rot)
            fx_r = dx * cf - dy * sf
            fy_r = dx * sf + dy * cf
            divine_star = _star4(fx_r, fy_r, r_core=r_sun * 0.85, arm=r_sun + 0.175 * sun_scale) * sun_w * out_mask
            canvas = _add_glow(canvas, _col(1.0, 0.68, 0.14), divine_star * 0.92)
            canvas = _add_glow(canvas, _col(1.0, 0.98, 0.86), _star4(fx_r, fy_r, r_core=r_sun * 0.45, arm=r_sun + 0.11 * sun_scale) * sun_w * out_mask * 0.85)

            # Roaring animated solar corona flames
            corona_w = 0.52 + 0.48 * np.sin(ang * 10.0 + phase * tau * 6.0)
            corona = (1.0 - _smoothstep(r_sun * 0.88, r_sun + 0.090 * sun_scale * (0.65 + 0.35 * corona_w), r)) * sun_w * out_mask
            canvas = _add_glow(canvas, _col(1.0, 0.44, 0.04), corona * 0.98)

            # Turbulent boiling multi-frequency solar plasma sphere
            sun_mask = (1.0 - _smoothstep(r_sun - 0.014, r_sun + 0.006, r)) * sun_w * out_mask
            swirl_s = 0.74 + 0.26 * np.sin(ang * 6.0 - r * 38.0 + phase * tau * 6.0) * np.cos(r * 28.0 + ang * 3.0)
            rad_t = np.clip(1.0 - r / (r_sun + 1e-4), 0.0, 1.0)[..., None]
            sun_rgb = _col(0.95, 0.24, 0.02) * (1.0 - rad_t) + _col(1.0, 0.88, 0.32) * rad_t
            canvas = _alpha_over(canvas, np.clip(sun_rgb * swirl_s[..., None], 0.0, 1.0), sun_mask * 0.99)
            # Incandescent pure white-gold divine heart
            canvas = _add_glow(canvas, _col(1.0, 0.99, 0.90), (1.0 - _smoothstep(0.0, r_sun * 0.66, r)) * sun_w * 0.99 * out_mask)

            # 5 Blazing Solar Fireballs erupting smoothly outward during full Sun phase!
            if 0.34 <= phase <= 0.56:
                for fb in range(5):
                    u_fb = ((phase - 0.34) * 5.0 + fb / 5.0) % 1.0
                    fb_ang = fb * (tau / 5.0) + phase * tau * 2.0 + 0.4
                    fb_r = r_sun + 0.012 + 0.145 * u_fb
                    fbx = cx + math.cos(fb_ang) * fb_r
                    fby = cy + math.sin(fb_ang) * fb_r
                    d_fb = np.sqrt((x - fbx) ** 2 + (y - fby) ** 2)
                    fb_a = (math.sin(u_fb * math.pi) ** 0.70) * sun_w * out_mask
                    canvas = _alpha_over(canvas, _col(0.12, 0.02, 0.0), (1.0 - _smoothstep(0.020, 0.032, d_fb)) * fb_a * 0.88)
                    canvas = _add_glow(canvas, _col(1.0, 0.58, 0.08), (1.0 - _smoothstep(0.006, 0.022, d_fb)) * fb_a * 0.98)
                    canvas = _add_glow(canvas, _col(1.0, 0.99, 0.88), (1.0 - _smoothstep(0.002, 0.011, d_fb)) * fb_a * 0.98)

            # Dramatic Nameless Deity Divine Compression Ring slamming inward during the Crush!
            if crush_t > 0.01:
                r_pinch = 0.30 * (1.0 - crush_t) + 0.03
                d_pinch = np.abs(r - r_pinch)
                canvas = _add_glow(canvas, _col(1.0, 0.86, 0.38), (1.0 - _smoothstep(0.005, 0.022, d_pinch)) * crush_t * 0.98 * out_mask)
                canvas = _add_glow(canvas, _col(1.0, 1.0, 0.96), (1.0 - _smoothstep(0.001, 0.009, d_pinch)) * crush_t * 0.98 * out_mask)

        # =====================================================================
        # RENDER ACT 3: NAMELESS DEITY — SUPERMASSIVE BLACK HOLE + WIDE GRAVITY!
        # =====================================================================
        if bh_w > 0.01:
            r_eh = 0.132 * bh_scale
            # Deep colossal spacetime distortion shadow halo (pops dramatically on dark & white!)
            well_bg = (1.0 - _smoothstep(r_eh + 0.032, r_eh + 0.135, r)) * bh_w * out_mask
            canvas = _alpha_over(canvas, _col(0.02, 0.01, 0.03), well_bg * 0.92)

            # HUGE Gravitationally Lensed Upper & Lower Gargantua Einstein Arches!
            r_lens = np.sqrt((brx * 0.96) ** 2 + (bry * 0.88) ** 2)
            lens_arch = (1.0 - _smoothstep(0.018, 0.056, np.abs(r_lens - (r_eh + 0.044)))) * _smoothstep(0.018, 0.068, np.abs(bry)) * bh_w * out_mask
            lens_hot = (1.0 - _smoothstep(0.005, 0.022, np.abs(r_lens - (r_eh + 0.036)))) * _smoothstep(0.018, 0.068, np.abs(bry)) * bh_w * out_mask

            # COLOSSAL Doppler-Beamed Swirling Accretion Disk (~42px wide at 64x64!)
            r_eq = np.sqrt((brx / (0.335 * bh_scale)) ** 2 + (bry / (0.072 * bh_scale)) ** 2)
            d_eq = np.abs(r_eq - 1.0) * 0.125
            eq_swirl = 0.58 + 0.42 * np.sin(ang * 4.0 - phase * tau * 8.0)
            doppler = np.clip(0.88 - brx * 2.1, 0.45, 1.45)
            eq_back = (1.0 - _smoothstep(0.012, 0.042, d_eq)) * (bry < 0.0) * eq_swirl * doppler * bh_w * out_mask
            eq_front = (1.0 - _smoothstep(0.012, 0.042, d_eq)) * (bry >= 0.0) * eq_swirl * doppler * bh_w * out_mask

            # Draw back accretion disk + colossal lensed Einstein arches
            canvas = _add_glow(canvas, _col(1.0, 0.54, 0.08), lens_arch * 0.96)
            canvas = _add_glow(canvas, _col(1.0, 0.96, 0.80), lens_hot * 0.88)
            canvas = _add_glow(canvas, _col(0.95, 0.22, 0.14), eq_back * 0.94)

            # Pure pitch-black Colossal Event Horizon Singularity (~18px solid black at 64x64!)
            eh_mask = (1.0 - _smoothstep(r_eh - 0.010, r_eh + 0.007, r)) * bh_w * out_mask
            canvas = _alpha_over(canvas, _col(0.0, 0.0, 0.0), eh_mask * 1.0)

            # Blazing razor-sharp Golden-White Einstein Photon Ring hugging the event horizon!
            photon = (1.0 - _smoothstep(0.005, 0.020, np.abs(r - (r_eh + 0.005)))) * bh_w * out_mask
            canvas = _add_glow(canvas, _col(1.0, 0.93, 0.70), photon * 1.0)

            # Front relativistic golden-orange accretion disk sweeping IN FRONT OF the black hole!
            canvas = _add_glow(canvas, _col(1.0, 0.64, 0.14), eq_front * 0.99)
            canvas = _add_glow(canvas, _col(1.0, 0.99, 0.90), (1.0 - _smoothstep(0.004, 0.018, d_eq)) * (bry >= 0.0) * eq_swirl * bh_w * out_mask * 0.95)

            # WIDE-AREA KEPLERIAN GRAVITY CAPTURE: 6 bright cosmic objects / Nameless Deity homing projectiles
            # (divine gold, eerie emerald-cyan, blazing crimson, starlight white) spawning FAR across the canvas
            # and visibly whipping inward faster & faster along silky curved spiral streams!
            body_cols = (
                _col(1.0, 0.80, 0.24),
                _col(0.28, 1.0, 0.72),
                _col(1.0, 0.22, 0.36),
                _col(0.94, 0.97, 1.0),
                _col(1.0, 0.56, 0.12),
                _col(0.32, 0.96, 0.78),
            )
            outside_eh = (r > r_eh * 0.95)
            for k in range(6):
                u_g = (phase * 4.0 + k / 6.0) % 1.0
                fade_g = (math.sin(u_g * math.pi) ** 0.60) * bh_w
                col_g = body_cols[k]
                pts = []
                for p_i in range(7):
                    ut = max(0.0, u_g - p_i * 0.036)
                    # Wide gravitational pull starting far out at r ~ 0.38 spiraling tightly into r_eh!
                    rt = 0.285 * ((1.0 - ut) ** 1.15) + r_eh * 1.03
                    at = k * (tau / 6.0) + 3.8 * (ut ** 1.72) * math.pi
                    pts.append((cx + math.cos(at) * rt, cy + math.sin(at) * (rt * 0.82), ut))

                for s_i in range(5, -1, -1):
                    x0, y0, _ = pts[s_i]
                    x1, y1, _ = pts[s_i + 1]
                    ds = _sd_seg(x, y, x0, y0, x1, y1)
                    ds = np.where(outside_eh, ds, 1e9)
                    t_w = (1.0 - s_i / 6.0)
                    w_tail = 0.017 * t_w + 0.004
                    a_tail = fade_g * (t_w ** 1.25) * 0.94 * out_mask
                    canvas = _alpha_over(canvas, _col(0.03, 0.02, 0.04), (1.0 - _smoothstep(w_tail + 0.005, w_tail + 0.014, ds)) * a_tail * 0.76)
                    canvas = _add_glow(canvas, col_g, (1.0 - _smoothstep(w_tail * 0.25, w_tail, ds)) * a_tail)
                    canvas = _add_glow(canvas, _col(1.0, 1.0, 0.96), (1.0 - _smoothstep(0.001, w_tail * 0.44, ds)) * a_tail * 0.68)

                hx, hy, u0 = pts[0]
                h_rad = 0.025 * (1.0 - 0.28 * u0)
                d_h = np.sqrt((x - hx) ** 2 + (y - hy) ** 2)
                d_h = np.where(outside_eh, d_h, 1e9)
                canvas = _alpha_over(canvas, _col(0.03, 0.02, 0.04), (1.0 - _smoothstep(h_rad + 0.006, h_rad + 0.015, d_h)) * fade_g * 0.94 * out_mask)
                canvas = _alpha_over(canvas, col_g, (1.0 - _smoothstep(h_rad * 0.45, h_rad, d_h)) * fade_g * 0.99 * out_mask)
                canvas = _add_glow(canvas, _col(1.0, 1.0, 0.98), (1.0 - _smoothstep(0.002, h_rad * 0.58, d_h)) * fade_g * 1.0 * out_mask)

        # =====================================================================
        # SHOCKWAVE RING & DIVINE SINGULARITY FLASH
        # =====================================================================
        if shock_w > 0.01 and shock_r > 0.0:
            d_sw = np.abs(r - shock_r)
            canvas = _alpha_over(canvas, _col(0.06, 0.02, 0.01), (1.0 - _smoothstep(0.014, 0.034, d_sw)) * shock_w * 0.70 * out_mask)
            canvas = _add_glow(canvas, shock_col, (1.0 - _smoothstep(0.005, 0.022, d_sw)) * shock_w * 0.98 * out_mask)
            canvas = _add_glow(canvas, _col(1.0, 0.99, 0.94), (1.0 - _smoothstep(0.001, 0.009, d_sw)) * shock_w * 0.98 * out_mask)

        if flash_w > 0.01:
            fl = _star4(dx, dy, r_core=0.070 * (0.6 + 0.4 * flash_w), arm=0.25 * flash_w) * flash_w * out_mask
            canvas = _add_glow(canvas, _col(1.0, 0.92, 0.68), fl * 0.98)
            canvas = _add_glow(canvas, _col(1.0, 1.0, 1.0), (1.0 - _smoothstep(0.0, 0.095, r)) * flash_w * 0.96 * out_mask)

        return True, canvas

    return False, canvas


# =============================================================================
# 3. UNIQUE THEME x INSIDE PATTERN SYNERGIES (7 MUTATED INSIDE PATTERNS!)
#    Returns (mutated: bool, wire, facet, extra_core_boost)
# =============================================================================

def apply_synergy_pattern(
    preset: str,
    pattern: str,
    x,
    y,
    core_cx: float,
    core_cy: float,
    f_phase: float,
    theta: float,
    wire,
    facet,
):
    # 1) emerald_matrix + matrix_code -> Awakened Mainframe
    if preset == "emerald_matrix" and pattern == "matrix_code":
        cid = np.floor(x * 19.0)
        cseed = np.mod(np.sin(cid * 157.3) * 43758.5453, 1.0)
        fx = np.abs(np.mod(x * 19.0, 1.0) - 0.5)
        burst_u = np.mod(y * 4.5 - f_phase * 3.0 + cseed * 9.0, 1.0)
        hyper_head = (1.0 - _smoothstep(0.0, 0.14, burst_u)) * (1.0 - _smoothstep(0.16, 0.34, fx))
        new_wire = np.clip(np.maximum(wire * 1.25, hyper_head * 1.45), 0.0, 1.0)
        new_facet = np.clip(facet * 1.25 + hyper_head * 0.45, 0.0, 1.0)
        return True, new_wire, new_facet, hyper_head * 0.70

    # 2) magma_forge + lava -> Volcanic Caldera
    if preset == "magma_forge" and pattern == "lava":
        r = np.sqrt((x - core_cx) ** 2 + (y - core_cy) ** 2)
        wave = (1.0 - _smoothstep(0.015, 0.065, np.abs(r - (f_phase * 0.42)))) * (1.0 - f_phase * 0.6)
        caldera = np.exp(-((r / 0.13) ** 2))
        new_wire = np.clip(wire * 1.32 + wave * 0.65 + caldera * 0.55, 0.0, 1.0)
        new_facet = np.clip(facet * 1.25 + caldera * 0.65 + wave * 0.35, 0.0, 1.0)
        return True, new_wire, new_facet, np.clip(caldera * 0.55 + (wire ** 2.2) * 0.45, 0.0, 1.0)

    # 3) arctic_frost + voronoi_ice -> Absolute Zero Permafrost
    if preset == "arctic_frost" and pattern == "voronoi_ice":
        glint = _star4(x - core_cx, y - core_cy, r_core=0.04, arm=0.22) * (0.65 + 0.35 * math.sin(theta * 2.0))
        micro = (1.0 - _smoothstep(0.02, 0.08, np.abs(np.sin((x * 26.0 - y * 19.0) + np.cos(y * 23.0))))) * 0.42
        new_wire = np.clip(np.maximum(wire * 1.25, np.maximum(glint * 1.15, micro)), 0.0, 1.0)
        new_facet = np.clip(facet * 1.18 + glint * 0.45, 0.0, 1.0)
        return True, new_wire, new_facet, np.clip(glint * 0.72 + (wire ** 3.0) * 0.35, 0.0, 1.0)

    # 4) void_walker + vortex_spin -> Singularity Collapse
    if preset == "void_walker" and pattern == "vortex_spin":
        r = np.sqrt((x - core_cx) ** 2 + (y - core_cy) ** 2)
        black_core = _smoothstep(0.075, 0.105, r)
        ring1 = 1.0 - _smoothstep(0.005, 0.020, np.abs(r - 0.102))
        ring2 = 1.0 - _smoothstep(0.004, 0.016, np.abs(r - 0.165)) * (0.55 + 0.45 * np.sin(np.arctan2(y - core_cy, x - core_cx) * 3.0 - theta * 2.0))
        new_wire = np.clip(np.maximum(wire * black_core * 1.15, np.maximum(ring1 * 1.35, ring2 * 1.05)), 0.0, 1.0)
        new_facet = np.clip(facet * black_core * 0.85 + ring1 * 0.50, 0.0, 1.0)
        return True, new_wire, new_facet, np.clip(ring1 * 0.82, 0.0, 1.0)

    # 5) blood_moon + galaxy -> Crimson Eclipse Core
    if preset == "blood_moon" and pattern == "galaxy":
        r = np.sqrt((x - core_cx) ** 2 + (y - core_cy) ** 2)
        r_sh = np.sqrt((x - (core_cx - 0.032)) ** 2 + (y - (core_cy - 0.018)) ** 2)
        eclipse_ring = (1.0 - _smoothstep(0.006, 0.024, np.abs(r - 0.115))) * 1.25
        eclipse_cres = (1.0 - _smoothstep(0.105, 0.120, r)) * _smoothstep(0.078, 0.098, r_sh)
        dark_umbra = _smoothstep(0.072, 0.095, r_sh)
        new_wire = np.clip(np.maximum(wire * dark_umbra, np.maximum(eclipse_ring, eclipse_cres * 1.15)), 0.0, 1.0)
        new_facet = np.clip(facet * dark_umbra + eclipse_cres * 0.85, 0.0, 1.0)
        return True, new_wire, new_facet, np.clip(eclipse_ring * 0.65, 0.0, 1.0)

    # 6) obsidian_chrome + carbon -> Damascus Liquid Mercury
    if preset == "obsidian_chrome" and pattern == "carbon":
        ripple = np.sin((x * 16.0 - y * 14.0) + 1.8 * np.sin((x + y) * 14.0 - theta))
        mercury = np.clip(1.0 - np.abs(ripple), 0.0, 1.0) ** 3.2
        specular = np.clip(0.5 + 0.5 * np.sin((x * 10.0 + y * 12.0) - theta * 2.0), 0.0, 1.0) ** 4.0
        new_wire = np.clip(np.maximum(wire * 0.70, mercury * 1.25), 0.0, 1.0)
        new_facet = np.clip(facet * 0.80 + mercury * 0.55 + specular * 0.40, 0.0, 1.0)
        return True, new_wire, new_facet, np.clip(mercury * 0.55 + specular * 0.45, 0.0, 1.0)

    # 7) celestial_nebula + galaxy -> Supernova Constellation
    if preset == "celestial_nebula" and pattern == "galaxy":
        nodes = (
            (core_cx - 0.12, core_cy - 0.16),
            (core_cx + 0.04, core_cy - 0.06),
            (core_cx - 0.08, core_cy + 0.08),
            (core_cx + 0.12, core_cy + 0.04),
            (core_cx + 0.08, core_cy + 0.24),
        )
        edges = ((0, 1), (1, 2), (1, 3), (2, 4), (3, 4))
        d_lines = np.full_like(x, 1e9, dtype=np.float32)
        for a, b in edges:
            d_lines = np.minimum(d_lines, _sd_seg(x, y, nodes[a][0], nodes[a][1], nodes[b][0], nodes[b][1]))
        const_lines = (1.0 - _smoothstep(0.004, 0.013, d_lines)) * (0.68 + 0.32 * np.sin((x + y) * 14.0 - theta * 2.0))
        stars = np.zeros_like(x, dtype=np.float32)
        for idx, (nx, ny) in enumerate(nodes):
            tw = 0.60 + 0.40 * math.sin(theta * 2.0 + idx * 1.4)
            stars = np.maximum(stars, _star4(x - nx, y - ny, r_core=0.022, arm=0.065) * tw)
        new_wire = np.clip(np.maximum(wire * 0.90, np.maximum(const_lines * 1.05, stars * 1.35)), 0.0, 1.0)
        new_facet = np.clip(facet * 1.25 + const_lines * 0.35 + stars * 0.45, 0.0, 1.0)
        return True, new_wire, new_facet, np.clip(stars * 0.85, 0.0, 1.0)

    return False, wire, facet, None
