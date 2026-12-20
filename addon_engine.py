"""Bespoke 3-stage cursor mutation & overlay engine for the 20 Cyber-Prism add-ons.

Stages executed per frame inside ``render_violent_prism_frame``:
1. ``apply_addon_physics`` — alters cursor time flow (rewinding, freezing, ratcheting,
   electrical jitter) and warps spatial coordinates / blade SDF before interior &
   border generation.
2. ``render_addon_under`` — renders non-circular sculpted silhouettes, ghost clones,
   reality tears, magnetic flux loops, wings, or shields underneath the blade.
3. ``apply_addon_body_mod`` — modulates interior blade fill/opacity (void phase-shift,
   cryo chill, umbral eclipse dimming, high-voltage surge, bio-spine pulse).
4. ``render_addon_over`` — renders surface effects directly across & over the blade
   (live surface arcs, rewind temporal glints, frost fractures, cut flashes, tip flares).
"""

from __future__ import annotations

import math
import random
import numpy as np


def _smooth_scalar(edge0: float, edge1: float, val: float) -> float:
    t = max(0.0, min(1.0, (val - edge0) / (edge1 - edge0 + 1e-12)))
    return t * t * (3.0 - 2.0 * t)


def _rotated_box_sd(px, py, cx: float, cy: float, angle: float, hw: float, hh: float):
    """Exact signed distance to an oriented rectangle centered at (cx, cy)."""
    ca, sa = math.cos(angle), math.sin(angle)
    dx, dy = px - cx, py - cy
    lx = dx * ca + dy * sa
    ly = -dx * sa + dy * ca
    qx = np.abs(lx) - hw
    qy = np.abs(ly) - hh
    outside = np.sqrt(np.maximum(qx, 0.0) ** 2 + np.maximum(qy, 0.0) ** 2)
    inside = np.minimum(np.maximum(qx, qy), 0.0)
    return outside + inside


def _vesica_petal_sd(px, py, ox: float, oy: float, angle: float, length: float, width: float):
    """Signed distance approximation to a pointed lotus spear petal anchored at (ox, oy)."""
    ca, sa = math.cos(angle), math.sin(angle)
    dx, dy = px - ox, py - oy
    u = dx * ca + dy * sa
    v = -dx * sa + dy * ca
    t = np.clip(u / max(1e-4, length), 0.0, 1.0)
    half_w = width * np.sin(math.pi * (t ** 0.72)) * (1.0 - 0.18 * t)
    d_body = np.maximum(np.maximum(-u, u - length), np.abs(v) - half_w)
    # Distance to petal outline curve for crisp glowing rim
    d_rim = np.where((u >= -0.01) & (u <= length + 0.01), np.abs(np.abs(v) - half_w), 1e9)
    return d_body, d_rim


def _chrono_time_map(p: float) -> tuple[float, float, float]:
    """Map [0, 1) -> (t_cursor, rewind_amt, stasis_glow), seamless with f(0) == f(1) == 0."""
    if p < 0.54:
        u = p / 0.54
        s = u * 6.0
        idx = int(math.floor(s))
        frac = s - idx
        eased = _smooth_scalar(0.0, 0.38, frac)
        t_cur = ((idx + eased) / 6.0) * 0.88
        return t_cur, 0.0, 0.0
    if p < 0.62:
        stasis = math.sin(math.pi * (p - 0.54) / 0.08)
        return 0.88, 0.0, stasis
    u = (p - 0.62) / 0.38
    t_cur = 0.88 * (1.0 - 0.5 * (1.0 - math.cos(math.pi * u)))
    return t_cur, math.sin(math.pi * u), 0.0


def apply_addon_physics(
    addons: list[str] | tuple[str, ...],
    mode: str,
    x,
    y,
    sd_blade,
    vis_phase: float,
    f_phase: float,
    tau: float,
    geo: dict,
    h: dict,
):
    """Mutate time, coordinates, and blade SDF before interior & border synthesis."""
    addon_id = next((a for a in (addons or []) if a and a != "none"), "none")
    eff_vis = vis_phase
    eff_f = f_phase
    x_pat, y_pat = x, y
    sd_eff = sd_blade
    state: dict = {"addon_id": addon_id}

    if addon_id == "none":
        return eff_vis, eff_f, x_pat, y_pat, sd_eff, state

    sd_segment = h["sd_segment"]
    sd_polygon = h["sd_polygon"]

    if addon_id == "chrono_pendulum":
        cmode = h.get("chrono_mode", "normal")
        if cmode == "rewind":
            t_cur = (1.0 - vis_phase) % 1.0
            eff_vis = t_cur
            eff_f = t_cur if abs(eff_f - vis_phase) < 1e-4 else (t_cur * 2.0) % 1.0
        elif cmode == "overdrive":
            t_cur = (vis_phase * 2.0) % 1.0
            eff_vis = t_cur
            eff_f = (eff_f * 2.0) % 1.0
        elif cmode == "dilate":
            # Full continuous [0, 1) loop with slowed frame-rate pacing (zero loop snap!)
            t_cur = vis_phase
            eff_vis = t_cur
        else:
            s = vis_phase * 8.0
            idx = int(math.floor(s))
            t_tick = (idx + _smooth_scalar(0.0, 0.55, s - idx)) / 8.0
            eff_vis = t_tick % 1.0
            eff_f = eff_vis if abs(eff_f - vis_phase) < 1e-4 else ((eff_vis * 2.0) % 1.0)
            t_cur = eff_vis
        state.update({"chrono_mode": cmode, "t_cur": t_cur})

    elif addon_id == "frost_crystal":
        # Freeze time completely between p in [0.30, 0.60], advancing faster outside
        if vis_phase < 0.30:
            t_fr = vis_phase / 0.70
        elif vis_phase <= 0.60:
            t_fr = 0.30 / 0.70
        else:
            t_fr = (vis_phase - 0.30) / 0.70
        freeze_amt = (
            _smooth_scalar(0.22, 0.32, vis_phase) * (1.0 - _smooth_scalar(0.58, 0.68, vis_phase))
        )
        eff_vis = t_fr % 1.0
        eff_f = eff_vis

        # Physically grow razor ice barbs outward from cursor corners!
        sm = h["smoothstep"]
        barb_scale = 0.72 + 0.28 * freeze_amt
        d_b1 = sd_segment(x, y, 0.32, 0.26, 0.32 + 0.19 * barb_scale, 0.20) - 0.014 * (1.0 - sm(0.32, 0.54, x))
        d_b2 = sd_segment(x, y, 0.54, 0.46, 0.54 + 0.20 * barb_scale, 0.40) - 0.014 * (1.0 - sm(0.54, 0.76, x))
        d_b3 = sd_segment(x, y, 0.46, 0.74, 0.46 + 0.16 * barb_scale, 0.85) - 0.012 * (1.0 - sm(0.46, 0.64, x))
        d_icicles = np.minimum(d_b1, np.minimum(d_b2, d_b3))
        sd_eff = np.minimum(sd_blade, d_icicles + 0.008)
        state.update({"freeze_amt": freeze_amt, "d_icicles": d_icicles})

    elif addon_id == "graviton_vortex":
        # Gravitational lensing singularity right beside the blade flank!
        bh_x, bh_y = 0.69, 0.34
        dx = x - bh_x
        dy = y - bh_y
        r = np.sqrt(dx * dx + dy * dy) + 1e-4
        swirl = 0.22 / (r + 0.09)
        cs = np.cos(swirl)
        sn = np.sin(swirl)
        pull = 1.0 - 0.14 * np.exp(-((r / 0.28) ** 2))
        x_pat = bh_x + (dx * cs - dy * sn) * pull
        y_pat = bh_y + (dx * sn + dy * cs) * pull
        state.update({"bh_x": bh_x, "bh_y": bh_y, "bh_r": r, "bh_dx": dx, "bh_dy": dy})

    elif addon_id == "lightning_tesla":
        # High-frequency electric phase jitter & surging charge
        tick_k = int(round(vis_phase * 12.0)) % 12
        rng_t = random.Random(9001 + tick_k)
        jitter = (rng_t.random() - 0.5) * 0.12
        eff_f = (eff_f + jitter) % 1.0
        surge = 0.35 + 0.65 * (0.5 + 0.5 * math.sin(vis_phase * tau * 4.0))
        state.update({"tick_k": tick_k, "surge": surge})

    elif addon_id == "shrine_torii":
        # Dimensional sever fault shear through cursor waist during slice window [0.35, 0.72]
        cut_pulse = _smooth_scalar(0.32, 0.44, vis_phase) * (1.0 - _smooth_scalar(0.64, 0.78, vis_phase))
        if cut_pulse > 0.02:
            # Diagonal slash plane crossing cursor near (0.24, 0.34)
            u_plane = (x - 0.24) * 0.52 + (y - 0.34) * 0.85
            is_upper = u_plane < -0.004
            sh = 0.024 * cut_pulse
            sx_off = np.where(is_upper, -0.85 * sh, 0.85 * sh)
            sy_off = np.where(is_upper, 0.52 * sh, -0.52 * sh)
            x_pat = x + sx_off
            y_pat = y + sy_off
            sd_eff = sd_polygon(x_pat, y_pat, geo["verts"])
            # Open thin glowing slash gap right along u_plane == 0
            gap = (1.0 - h["smoothstep"](0.0, 0.012 * cut_pulse, np.abs(u_plane))) * 0.020
            sd_eff = sd_eff + gap
        else:
            u_plane = (x - 0.24) * 0.52 + (y - 0.34) * 0.85
        state.update({"cut_pulse": cut_pulse, "u_plane": u_plane})

    elif addon_id == "quantum_gears":
        # 12-tooth crisp mechanical ratchet stepping on cursor internals
        s = vis_phase * 12.0
        idx = int(math.floor(s))
        f = s - idx
        ratchet = (idx + _smooth_scalar(0.0, 0.46, f)) / 12.0
        eff_vis = ratchet % 1.0
        eff_f = eff_vis
        state["ratchet"] = eff_vis

    elif addon_id == "void_sigil":
        # Cursor phase-shifts semi-translucent when abyssal void opens
        phase_dim = 0.5 + 0.5 * math.sin(vis_phase * tau * 2.0 - 0.4)
        alpha_mult = 1.0 - 0.36 * phase_dim
        state.update({"phase_dim": phase_dim, "alpha_mult": alpha_mult})

    elif addon_id == "musical_eq":
        # Bass-drop beat pump that physically swells cursor blade smoothly on strong hits
        b_local = (vis_phase * 2.0) % 1.0
        beat = (1.0 - math.exp(-b_local / 0.04)) * math.exp(-b_local / 0.22) * 1.45
        sd_eff = sd_blade - 0.008 * beat
        state["beat"] = beat

    elif addon_id == "dna_helix":
        # Bio-luminescent synaptic signal racing from heel up to tip along blade
        proj = 1.0 - np.clip((x + y - 0.12) / 1.15, 0.0, 1.0)
        wave = np.exp(-((np.mod(proj - vis_phase * 2.0 + 0.5, 1.0) - 0.5) / 0.14) ** 2)
        state["dna_pulse"] = wave

    elif addon_id == "eclipse_corona":
        # Deep umbral eclipse dimming on blade interior so perimeter & diamond flare blaze
        state["eclipse_umbral"] = 0.58

    elif addon_id == "orbital_satellites":
        # Laser strike charge pulse when lead drone crosses zenith
        fire = max(0.0, math.sin(vis_phase * tau))
        state["tip_charge"] = fire ** 2

    return eff_vis, eff_f, x_pat, y_pat, sd_eff, state


def apply_addon_body_mod(body_rgb, body_alpha, state: dict, c_outline, c_pattern, c_core):
    """Apply blade-surface color/alpha mutations tied to addon physics."""
    addon_id = state.get("addon_id", "none")
    if addon_id == "frost_crystal":
        fr = float(state.get("freeze_amt", 0.0))
        ice_rgb = np.clip(c_core * 0.65 + np.array([0.45, 0.85, 1.00], dtype=np.float32) * 0.35, 0.0, 1.0)
        body_rgb = body_rgb * (1.0 - 0.38 * fr) + ice_rgb * (0.38 * fr)
    elif addon_id == "lightning_tesla":
        surge = float(state.get("surge", 0.0))
        body_rgb = np.clip(body_rgb + c_core * (0.14 * surge), 0.0, 1.0)
    elif addon_id == "void_sigil":
        body_alpha = body_alpha * float(state.get("alpha_mult", 1.0))
    elif addon_id == "dna_helix":
        dp = state.get("dna_pulse")
        if dp is not None:
            body_rgb = np.clip(body_rgb + (c_outline * 0.55 + c_core * 0.45) * dp[..., None] * 0.45, 0.0, 1.0)
    elif addon_id == "eclipse_corona":
        body_rgb = body_rgb * float(state.get("eclipse_umbral", 1.0))
    elif addon_id == "chrono_pendulum":
        cmode = state.get("chrono_mode", "normal")
        if cmode == "rewind":
            c_g = np.array([1.00, 0.82, 0.30], dtype=np.float32)
            body_rgb = np.clip(body_rgb * 0.86 + c_g * 0.14, 0.0, 1.0)
        elif cmode == "overdrive":
            body_rgb = np.clip(body_rgb + c_core * 0.10, 0.0, 1.0)
        elif cmode == "dilate":
            c_d = np.array([0.52, 0.82, 1.00], dtype=np.float32)
            body_rgb = body_rgb * 0.82 + c_d * 0.18
            body_alpha = body_alpha * 0.90
    return body_rgb, body_alpha


def render_addon_under(
    canvas,
    addon_id: str,
    mode: str,
    x,
    y,
    sd_blade,
    verts,
    phase: float,
    tau: float,
    border_fade,
    c_outline,
    c_pattern,
    c_core,
    geo: dict,
    obsidian,
    state: dict,
    h: dict,
):
    """Render distinctive non-circular under-blade silhouettes, warps, and attachments."""
    smoothstep = h["smoothstep"]
    sd_segment = h["sd_segment"]
    sd_polygon = h["sd_polygon"]
    alpha_over = h["alpha_over"]
    additive_glow = h["additive_glow"]
    midpoint_lightning = h["midpoint_lightning"]

    out_mask = (sd_blade > 0.012)

    if addon_id == "quantum_gears":
        # Exposed cutaway clockwork anchored into cursor notch & heel + pumping piston linkage!
        rat = state.get("ratchet", phase)
        g1 = (0.48, 0.43)
        g2 = (0.28, 0.67)
        for (gcx, gcy), gr, teeth, rot, gcol in [
            (g1, 0.145, 8, rat * tau * 2.0, c_outline),
            (g2, 0.105, 6, -rat * tau * (8.0 / 3.0) + 0.3, c_pattern),
        ]:
            dx_g, dy_g = x - gcx, y - gcy
            rg = np.sqrt(dx_g * dx_g + dy_g * dy_g) + 1e-8
            ag = np.arctan2(dy_g, dx_g) + rot
            tooth = 0.020 * np.tanh(4.5 * np.cos(teeth * ag))
            d_outer = np.abs(rg - (gr + tooth))
            d_inner = np.abs(rg - (gr * 0.46))
            spokes = np.abs(np.sin((teeth * 0.5) * ag)) * rg
            d_spokes = np.where((rg < gr * 0.88) & (rg > gr * 0.22), spokes, 1e9)
            d_gear = np.where(out_mask, np.minimum(np.minimum(d_outer, d_inner), d_spokes), 1e9)
            canvas = alpha_over(canvas, obsidian, (1.0 - smoothstep(0.008, 0.017, d_gear)) * 0.92 * border_fade)
            canvas = additive_glow(canvas, gcol * 0.8 + c_core * 0.2, (1.0 - smoothstep(0.003, 0.010, d_gear)) * 0.96 * border_fade)
        # Animated crank piston connecting gear1 rim -> gear2 center/heel
        crank_a = rat * tau * 2.0
        px1, py1 = g1[0] + math.cos(crank_a) * 0.08, g1[1] + math.sin(crank_a) * 0.08
        d_rod = np.where(out_mask, sd_segment(x, y, px1, py1, g2[0], g2[1]), 1e9)
        canvas = alpha_over(canvas, obsidian, (1.0 - smoothstep(0.009, 0.018, d_rod)) * 0.92 * border_fade)
        canvas = additive_glow(canvas, c_core, (1.0 - smoothstep(0.003, 0.009, d_rod)) * 0.95 * border_fade)

    elif addon_id == "quantum_tesseract":
        # Peels out twin 4D chromatic cursor-ghost silhouettes linked by hypercube struts!
        w_osc = math.sin(phase * tau)
        off1 = 0.085 * (0.45 + 0.55 * abs(w_osc))
        sd_g1 = sd_polygon(x - off1 * 0.95, y - off1 * 0.22, verts)
        sd_g2 = sd_polygon(x - off1 * 0.30, y - off1 * 1.05, verts)
        for sd_g, col_g in [(sd_g1, c_outline), (sd_g2, c_pattern * 0.7 + c_core * 0.3)]:
            fill_g = (1.0 - smoothstep(-0.004, 0.005, sd_g)) * out_mask
            edge_g = (1.0 - smoothstep(0.003, 0.011, np.abs(sd_g))) * out_mask
            canvas = alpha_over(canvas, col_g * 0.25, fill_g * 0.42 * border_fade)
            canvas = alpha_over(canvas, obsidian, edge_g * 0.75 * border_fade)
            canvas = additive_glow(canvas, col_g, edge_g * 0.92 * border_fade)
        # 4D isometric vertex tethers from wingtip & heel to ghost vertices
        for vx, vy in [verts[0], verts[5], verts[8]]:
            d_t = np.where(out_mask, sd_segment(x, y, vx, vy, vx + off1 * 0.95, vy + off1 * 0.22), 1e9)
            canvas = additive_glow(canvas, c_core, (1.0 - smoothstep(0.002, 0.007, d_t)) * 0.75 * border_fade)

    elif addon_id == "astral_astrolabe":
        # Asymmetric open celestial sextant caliper arc + star-sight beam from cursor tip!
        px0, py0 = 0.14, 0.16
        dx_a, dy_a = x - px0, y - py0
        ra = np.sqrt(dx_a * dx_a + dy_a * dy_a) + 1e-8
        aa = np.arctan2(dy_a, dx_a)
        arc_mask = (aa > -0.35) & (aa < 1.55) & out_mask
        d_arc1 = np.where(arc_mask, np.abs(ra - 0.56), 1e9)
        d_arc2 = np.where(arc_mask, np.abs(ra - 0.47), 1e9)
        ticks = np.abs(np.sin(18.0 * (aa + phase * 0.4 * tau)))
        tick_band = arc_mask & (ra > 0.48) & (ra < 0.56) & (ticks < 0.24)
        # Articulated sighting beam sweeping across the sextant arc from near tip
        sight_a = 0.55 + 0.45 * math.sin(phase * tau)
        sx, sy = px0 + math.cos(sight_a) * 0.58, py0 + math.sin(sight_a) * 0.58
        d_sight = np.where(out_mask, sd_segment(x, y, 0.07, 0.07, sx, sy), 1e9)
        d_all = np.minimum(d_arc1, np.minimum(d_arc2, d_sight))
        canvas = alpha_over(canvas, obsidian, (1.0 - smoothstep(0.008, 0.017, d_all)) * 0.90 * border_fade)
        canvas = additive_glow(canvas, c_outline, (1.0 - smoothstep(0.003, 0.009, d_arc1)) * 0.95 * border_fade)
        canvas = additive_glow(canvas, c_pattern, (1.0 - smoothstep(0.003, 0.008, d_arc2)) * 0.88 * border_fade)
        canvas = additive_glow(canvas, c_core, tick_band.astype(np.float32) * 0.72 * border_fade)
        canvas = additive_glow(canvas, c_core, (1.0 - smoothstep(0.003, 0.008, d_sight)) * 0.92 * border_fade)

    elif addon_id == "void_sigil":
        # Dark spinning void rift behind hip + taut glowing runic chains tethered to cursor vertices!
        rcx, rcy = 0.64, 0.52
        dx_v, dy_v = x - rcx, y - rcy
        rv = np.sqrt(dx_v * dx_v + dy_v * dy_v) + 1e-8
        av = np.arctan2(dy_v, dx_v)
        sw = 0.145 + 0.025 * np.sin(5.0 * av - phase * tau * 2.0)
        d_rift = np.where(out_mask, np.abs(rv - sw), 1e9)
        core_black = (1.0 - smoothstep(0.0, 0.125, rv)) * out_mask
        canvas = alpha_over(canvas, obsidian, np.clip(core_black * 0.88, 0.0, 0.92) * border_fade)
        canvas = alpha_over(canvas, obsidian, (1.0 - smoothstep(0.008, 0.016, d_rift)) * 0.92 * border_fade)
        canvas = additive_glow(canvas, c_outline, (1.0 - smoothstep(0.003, 0.010, d_rift)) * 0.96 * border_fade)
        # 3 taut chains gripping cursor vertices (spine, wing, heel)
        for k, (vx, vy) in enumerate([(0.34, 0.30), (0.60, 0.45), (0.48, 0.78)]):
            d_ch = np.where(out_mask, sd_segment(x, y, rcx, rcy, vx, vy), 1e9)
            link_pulse = 0.55 + 0.45 * np.sin(((x - rcx) ** 2 + (y - rcy) ** 2) ** 0.5 * 55.0 - phase * tau * 3.0 + k)
            canvas = alpha_over(canvas, obsidian, (1.0 - smoothstep(0.007, 0.014, d_ch)) * 0.90 * border_fade)
            canvas = additive_glow(canvas, c_pattern * 0.6 + c_core * 0.4, (1.0 - smoothstep(0.002, 0.007, d_ch)) * link_pulse * border_fade)

    elif addon_id == "plasma_wings":
        # Sculpted sweeping curved holographic Valkyrie pinions with inner glowing vanes
        ox, oy = 0.36, 0.32
        flap = 0.14 * math.sin(phase * tau)
        for idx, (ang_base, span, bend, col_w) in enumerate([
            (-0.62 + flap, 0.50, 0.13, c_outline),
            (-0.22 + flap * 0.85, 0.46, 0.11, c_pattern),
            (0.18 + flap * 0.70, 0.41, 0.09, c_outline * 0.6 + c_core * 0.4),
            (0.58 + flap * 0.55, 0.34, 0.07, c_pattern * 0.6 + c_core * 0.4),
        ]):
            ca, sa = math.cos(ang_base), math.sin(ang_base)
            dx_w, dy_w = x - ox, y - oy
            u = dx_w * ca + dy_w * sa
            v = -dx_w * sa + dy_w * ca
            t = np.clip(u / span, 0.0, 1.0)
            curve_v = bend * (t ** 1.45)
            half_w = 0.036 * np.sin(math.pi * (t ** 0.55))
            in_b = (u > 0.02) & (u < span) & out_mask
            d_wing = np.where(in_b, np.abs(v - curve_v) - half_w, 1e9)
            d_edge = np.where(in_b, np.abs(np.abs(v - curve_v) - half_w), 1e9)
            d_spine = np.where(in_b, np.abs(v - curve_v), 1e9)
            canvas = alpha_over(canvas, obsidian, (1.0 - smoothstep(0.006, 0.015, d_wing)) * 0.90 * border_fade)
            canvas = additive_glow(canvas, col_w, (1.0 - smoothstep(0.002, 0.009, d_edge)) * 0.98 * border_fade)
            canvas = additive_glow(canvas, c_core, (1.0 - smoothstep(0.002, 0.007, d_spine)) * 0.78 * border_fade)

    elif addon_id == "shrine_torii":
        # Floating enchanted paper Ofuda talismans + violent cursed slash arcs!
        for k, (bx, by, tilt_0, spd) in enumerate([
            (0.68, 0.24, 0.22, 1.0),
            (0.77, 0.50, -0.18, -1.0),
            (0.63, 0.74, 0.14, 1.0),
        ]):
            bob_y = by + 0.028 * math.sin(phase * tau * 2.0 + k * 2.1)
            ang = tilt_0 + 0.14 * math.sin(phase * tau + k * 1.4)
            d_ofuda = np.where(out_mask, _rotated_box_sd(x, y, bx, bob_y, ang, 0.032, 0.068), 1e9)
            canvas = alpha_over(canvas, obsidian, (1.0 - smoothstep(0.006, 0.014, d_ofuda)) * 0.94 * border_fade)
            canvas = additive_glow(canvas, c_outline, (1.0 - smoothstep(0.002, 0.008, np.abs(d_ofuda))) * 0.95 * border_fade)
            # glowing red glyph stripe inside talisman
            canvas = additive_glow(canvas, c_core, (d_ofuda < -0.010).astype(np.float32) * 0.72 * border_fade)

    elif addon_id == "graviton_vortex":
        # Black singularity core with Einstein photon ring, tilted accretion disc, polar jets & siphon stream!
        bh_x, bh_y = state.get("bh_x", 0.69), state.get("bh_y", 0.34)
        r = state.get("bh_r")
        dx = state.get("bh_dx")
        dy = state.get("bh_dy")
        ang = np.arctan2(dy, dx)
        # Tilted accretion ellipse + spiral plasma siphoned off blade
        ct, st = math.cos(0.42), math.sin(0.42)
        ex = dx * ct + dy * st
        ey = (-dx * st + dy * ct) * 2.6
        re_acc = np.sqrt(ex * ex + ey * ey) + 1e-6
        doppler = 0.65 + 0.35 * np.sin(ang + phase * tau * 2.0)
        accretion = np.exp(-(((re_acc - 0.15) / 0.036) ** 2)) * doppler * (r > 0.068) * out_mask
        # Curved matter siphon stream pulled straight from blade flank into event horizon!
        mx_s, my_s = 0.56, 0.35 + 0.03 * math.sin(phase * tau * 2.0)
        d_siphon = np.where(
            (r > 0.070) & out_mask,
            np.minimum(sd_segment(x, y, 0.46, 0.43, mx_s, my_s), sd_segment(x, y, mx_s, my_s, bh_x, bh_y)),
            1e9,
        )
        # Polar relativistic jet
        d_jet = np.where(out_mask, sd_segment(x, y, bh_x + 0.08, bh_y - 0.19, bh_x - 0.08, bh_y + 0.19), 1e9)
        d_photon = np.where(out_mask, np.abs(r - 0.072), 1e9)
        black_hole = (1.0 - smoothstep(0.058, 0.072, r)) * out_mask
        canvas = alpha_over(canvas, obsidian, np.clip(black_hole * 0.98, 0.0, 0.98) * border_fade)
        canvas = alpha_over(canvas, obsidian, (1.0 - smoothstep(0.006, 0.014, d_siphon)) * 0.85 * border_fade)
        canvas = additive_glow(canvas, c_pattern, accretion * 0.92 * border_fade)
        canvas = additive_glow(canvas, c_outline, (1.0 - smoothstep(0.002, 0.009, d_siphon)) * 0.88 * border_fade)
        canvas = additive_glow(canvas, c_outline, (1.0 - smoothstep(0.003, 0.009, d_photon)) * 0.98 * border_fade)
        canvas = additive_glow(canvas, c_core, (1.0 - smoothstep(0.002, 0.009, d_jet)) * 0.68 * border_fade)

    elif addon_id == "chrono_pendulum":
        # Intricately detailed horological tourbillon clock & pendulum kept visible across ALL states
        # so time behavior (normal / rewind / overdrive / slow-mo dilate) reads effortlessly!
        cmode = state.get("chrono_mode", "normal")
        t_cur = state.get("t_cur", phase)
        c_gold = np.clip(c_core * 0.40 + np.array([1.00, 0.82, 0.28], dtype=np.float32) * 0.60, 0.0, 1.0)
        c_brass = np.clip(c_outline * 0.55 + np.array([0.95, 0.74, 0.26], dtype=np.float32) * 0.45, 0.0, 1.0)
        c_ice = np.clip(c_core * 0.45 + np.array([0.48, 0.84, 1.00], dtype=np.float32) * 0.55, 0.0, 1.0)

        ring_col = c_gold if cmode in ("rewind", "overdrive") else (c_ice if cmode == "dilate" else c_brass)
        accent_col = c_core if cmode != "dilate" else c_ice

        # Subtle state silhouette cues (never obscuring the clock!)
        if cmode == "rewind":
            sd_echo = sd_polygon(x - 0.052, y - 0.036, verts)
            echo_edge = (1.0 - smoothstep(0.003, 0.011, np.abs(sd_echo))) * out_mask
            canvas = additive_glow(canvas, c_gold, echo_edge * 0.62 * border_fade)

        cx_h, cy_h = 0.64, 0.54
        dx_c, dy_c = x - cx_h, y - cy_h
        rc = np.sqrt(dx_c * dx_c + dy_c * dy_c) + 1e-8
        ac = np.arctan2(dy_c, dx_c)

        # 1. Sapphire dark watch dial backplate so internal gears, ticks & hands read with crisp contrast
        dial_bg = (1.0 - smoothstep(0.195, 0.215, rc)) * out_mask
        canvas = alpha_over(canvas, obsidian, dial_bg * 0.86 * border_fade)

        # 2. Outer 24-tooth scalloped knurled bezel + smooth recessed inner chapter ring
        r_bezel = 0.208 + 0.006 * np.cos(24.0 * ac)
        d_bezel = np.where(out_mask, np.abs(rc - r_bezel), 1e9)
        d_chap = np.where(out_mask, np.abs(rc - 0.162), 1e9)

        # 3. 12 radial hour indices + 4 cardinal diamond markers (12/3/6/9)
        tick12 = np.abs(np.sin(6.0 * ac))
        in_tick_band = (rc >= 0.162) & (rc <= 0.198) & out_mask
        d_ticks = np.where(in_tick_band, tick12 * rc, 1e9)
        card4 = np.abs(np.sin(2.0 * ac))
        d_card = np.where((rc >= 0.150) & (rc <= 0.198) & out_mask, card4 * rc, 1e9)

        # 4. Exposed internal 6-tooth tourbillon balance cog + 3-way balance bridge spinning inside dial!
        rot_cog = -t_cur * tau * 2.0
        cog_tooth = 0.011 * np.tanh(4.0 * np.cos(6.0 * (ac + rot_cog)))
        d_cog = np.where(out_mask & (rc < 0.130), np.abs(rc - (0.088 + cog_tooth)), 1e9)
        spokes = np.abs(np.sin(1.5 * (ac + rot_cog))) * rc
        d_bridge = np.where(out_mask & (rc > 0.025) & (rc < 0.088), spokes, 1e9)

        # 5. Twin tapered hands: shorter bold Hour/Minute hand (1x) + sweeping Second hand (2x) + jewel pin!
        ang_min = t_cur * tau - math.pi * 0.5
        ang_sec = t_cur * tau * 2.0 - math.pi * 0.5
        hx_m, hy_m = cx_h + math.cos(ang_min) * 0.112, cy_h + math.sin(ang_min) * 0.112
        hx_s, hy_s = cx_h + math.cos(ang_sec) * 0.155, cy_h + math.sin(ang_sec) * 0.155
        d_hmin = np.where(out_mask, sd_segment(x, y, cx_h, cy_h, hx_m, hy_m), 1e9)
        d_hsec = np.where(out_mask, sd_segment(x, y, cx_h, cy_h, hx_s, hy_s), 1e9)
        d_jewel = np.where(out_mask, rc - 0.020, 1e9)

        # 6. Ornate twin-rod lyre pendulum below bezel with concentric weighted bob
        sw = 0.40 * math.sin(t_cur * tau * 2.0)
        piv_x, piv_y = cx_h, cy_h + 0.195
        bob_x, bob_y = piv_x + math.sin(sw) * 0.125, piv_y + math.cos(sw) * 0.125
        # Twin V rods converging from +/-0.026 around 6-o'clock bezel to bob center
        d_rod1 = np.where(out_mask, sd_segment(x, y, piv_x - 0.022, piv_y, bob_x, bob_y), 1e9)
        d_rod2 = np.where(out_mask, sd_segment(x, y, piv_x + 0.022, piv_y, bob_x, bob_y), 1e9)
        d_rods = np.minimum(d_rod1, d_rod2)
        rb = np.sqrt((x - bob_x) ** 2 + (y - bob_y) ** 2) + 1e-8
        d_bob_ring = np.where(out_mask, np.abs(rb - 0.028), 1e9)
        bob_fill = (1.0 - smoothstep(0.014, 0.026, rb)) * out_mask

        # Crisp dark ink contours for intricate parts on bright backgrounds
        d_ink = np.minimum(
            np.minimum(d_bezel, d_chap),
            np.minimum(np.minimum(d_hmin, d_hsec), np.minimum(d_rods, d_bob_ring)),
        )
        canvas = alpha_over(canvas, obsidian, (1.0 - smoothstep(0.006, 0.014, d_ink)) * 0.92 * border_fade)
        canvas = alpha_over(canvas, obsidian, bob_fill * 0.90 * border_fade)

        # Metallic gold/silver/ice illuminated filigree
        canvas = additive_glow(canvas, ring_col, (1.0 - smoothstep(0.002, 0.008, d_bezel)) * 0.98 * border_fade)
        canvas = additive_glow(canvas, c_pattern * 0.7 + ring_col * 0.3, (1.0 - smoothstep(0.002, 0.007, d_chap)) * 0.85 * border_fade)
        canvas = additive_glow(canvas, ring_col, (1.0 - smoothstep(0.002, 0.007, d_ticks)) * 0.72 * border_fade)
        canvas = additive_glow(canvas, accent_col, (1.0 - smoothstep(0.003, 0.009, d_card)) * 0.92 * border_fade)
        canvas = additive_glow(canvas, c_pattern, (1.0 - smoothstep(0.002, 0.007, np.minimum(d_cog, d_bridge))) * 0.82 * border_fade)
        canvas = additive_glow(canvas, ring_col, (1.0 - smoothstep(0.002, 0.007, d_rods)) * 0.85 * border_fade)
        canvas = additive_glow(canvas, ring_col, (1.0 - smoothstep(0.002, 0.007, d_bob_ring)) * 0.96 * border_fade)
        canvas = additive_glow(canvas, accent_col, bob_fill * 0.45 * border_fade)
        # Hands & glowing jewel arbor pin cleanly on top
        canvas = additive_glow(canvas, ring_col * 0.5 + c_core * 0.5, (1.0 - smoothstep(0.003, 0.009, d_hmin)) * 0.96 * border_fade)
        canvas = additive_glow(canvas, c_core, (1.0 - smoothstep(0.002, 0.006, d_hsec)) * 0.98 * border_fade)
        canvas = additive_glow(canvas, c_core, (1.0 - smoothstep(-0.002, 0.006, d_jewel)) * 0.98 * border_fade)

        # 7. Clean subtle crown glyph right above 12 o'clock (0.64, 0.25) so state is 100% legible!
        gy = 0.245
        if cmode == "rewind":
            for cx_c in (0.60, 0.67):
                d_g = np.where(out_mask, np.minimum(sd_segment(x, y, cx_c - 0.032, gy, cx_c + 0.014, gy - 0.028), sd_segment(x, y, cx_c - 0.032, gy, cx_c + 0.014, gy + 0.028)), 1e9)
                canvas = alpha_over(canvas, obsidian, (1.0 - smoothstep(0.005, 0.012, d_g)) * 0.90 * border_fade)
                canvas = additive_glow(canvas, c_gold, (1.0 - smoothstep(0.002, 0.007, d_g)) * 0.98 * border_fade)
        elif cmode == "overdrive":
            for cx_c in (0.60, 0.67):
                d_g = np.where(out_mask, np.minimum(sd_segment(x, y, cx_c + 0.032, gy, cx_c - 0.014, gy - 0.028), sd_segment(x, y, cx_c + 0.032, gy, cx_c - 0.014, gy + 0.028)), 1e9)
                canvas = alpha_over(canvas, obsidian, (1.0 - smoothstep(0.005, 0.012, d_g)) * 0.90 * border_fade)
                canvas = additive_glow(canvas, c_gold, (1.0 - smoothstep(0.002, 0.007, d_g)) * 0.98 * border_fade)
        elif cmode == "dilate":
            d_g = np.where(out_mask, np.minimum(sd_segment(x, y, 0.62, gy - 0.030, 0.62, gy + 0.030), sd_segment(x, y, 0.66, gy - 0.030, 0.66, gy + 0.030)), 1e9)
            d_halo = np.where(out_mask, np.abs(rc - 0.246), 1e9)
            canvas = alpha_over(canvas, obsidian, (1.0 - smoothstep(0.005, 0.012, np.minimum(d_g, d_halo))) * 0.85 * border_fade)
            canvas = additive_glow(canvas, c_ice, (1.0 - smoothstep(0.002, 0.007, np.minimum(d_g, d_halo))) * 0.92 * border_fade)
        else:
            # Fine winding crown stem at 12 o'clock
            d_crown = np.where(out_mask, _rotated_box_sd(x, y, cx_h, cy_h - 0.228, 0.0, 0.024, 0.012), 1e9)
            canvas = alpha_over(canvas, obsidian, (1.0 - smoothstep(0.004, 0.010, d_crown)) * 0.92 * border_fade)
            canvas = additive_glow(canvas, c_brass, (1.0 - smoothstep(0.001, 0.006, d_crown)) * 0.95 * border_fade)

    elif addon_id == "dna_helix":
        # Intertwined bio-conduit helix along the cursor flank firing rungs toward blade
        u = (x - 0.44) * 0.62 + (y - 0.22) * 0.78
        v = -(x - 0.44) * 0.78 + (y - 0.22) * 0.62
        in_len = (u > -0.02) & (u < 0.56) & out_mask
        w1 = 0.072 * np.sin(u * 25.0 - phase * tau * 2.0)
        w2 = -w1
        d_s1 = np.where(in_len, np.abs(v - w1), 1e9)
        d_s2 = np.where(in_len, np.abs(v - w2), 1e9)
        rungs = np.abs(np.sin(u * 25.0 - phase * tau * 2.0))
        d_rung = np.where(in_len & (np.abs(v) <= np.abs(w1) + 0.008), rungs * 0.035, 1e9)
        d_all = np.minimum(np.minimum(d_s1, d_s2), d_rung)
        canvas = alpha_over(canvas, obsidian, (1.0 - smoothstep(0.009, 0.018, d_all)) * 0.92 * border_fade)
        canvas = additive_glow(canvas, c_outline, (1.0 - smoothstep(0.003, 0.010, d_s1)) * 0.96 * border_fade)
        canvas = additive_glow(canvas, c_pattern, (1.0 - smoothstep(0.003, 0.010, d_s2)) * 0.94 * border_fade)
        canvas = additive_glow(canvas, c_core, (1.0 - smoothstep(0.003, 0.009, d_rung)) * 0.85 * border_fade)

    elif addon_id == "orbital_satellites":
        # Two sharp diamond escort drones on clear flanking orbits with contrails + tip charge laser!
        ocx, ocy = 0.56, 0.44
        lead_pos = None
        for idx, (tilt_deg, rx_r, ry_r, spd, d_col) in enumerate([
            (24.0, 0.30, 0.17, 1.0, c_outline),
            (-48.0, 0.28, 0.16, -1.0, c_pattern),
        ]):
            ct, st = math.cos(math.radians(tilt_deg)), math.sin(math.radians(tilt_deg))
            sat_a = phase * tau * spd + idx * 0.85
            dx_o, dy_o = x - ocx, y - ocy
            px_r = dx_o * ct + dy_o * st
            py_r = -dx_o * st + dy_o * ct
            re = np.sqrt((px_r / rx_r) ** 2 + (py_r / ry_r) ** 2) + 1e-8
            ang_orb = np.arctan2(py_r / ry_r, px_r / rx_r)
            trail_arc = (sat_a - ang_orb) if spd > 0 else (ang_orb - sat_a)
            trail_arc = trail_arc % tau
            d_wake = np.where((trail_arc < 1.85) & out_mask, np.abs(re - 1.0) * ry_r, 1e9)
            wake_fade = np.exp(-trail_arc * 1.6)
            canvas = alpha_over(canvas, obsidian, (1.0 - smoothstep(0.007, 0.015, d_wake)) * 0.88 * wake_fade * border_fade)
            canvas = additive_glow(canvas, d_col, (1.0 - smoothstep(0.002, 0.009, d_wake)) * 0.94 * wake_fade * border_fade)

            sx_l, sy_l = math.cos(sat_a) * rx_r, math.sin(sat_a) * ry_r
            sx = ocx + sx_l * ct - sy_l * st
            sy = ocy + sx_l * st + sy_l * ct
            if idx == 0:
                lead_pos = (sx, sy)
            tx_l, ty_l = -math.sin(sat_a) * spd, math.cos(sat_a) * spd
            ang_d = math.atan2(tx_l * st + ty_l * ct, tx_l * ct - ty_l * st)
            d_drone = np.where(out_mask, _rotated_box_sd(x, y, sx, sy, ang_d + math.pi * 0.25, 0.036, 0.036), 1e9)
            canvas = alpha_over(canvas, obsidian, (1.0 - smoothstep(0.007, 0.016, d_drone)) * 0.95 * border_fade)
            canvas = additive_glow(canvas, d_col, (1.0 - smoothstep(0.002, 0.010, np.abs(d_drone))) * 0.98 * border_fade)
            canvas = additive_glow(canvas, c_core, (d_drone < 0.006).astype(np.float32) * 0.92 * border_fade)
        # Charge laser beam from lead drone into cursor tip when elevated!
        charge = float(state.get("tip_charge", 0.0))
        if lead_pos is not None and charge > 0.10:
            d_beam = np.where(out_mask, sd_segment(x, y, lead_pos[0], lead_pos[1], 0.06, 0.06), 1e9)
            canvas = alpha_over(canvas, obsidian, (1.0 - smoothstep(0.005, 0.012, d_beam)) * charge * 0.78 * border_fade)
            canvas = additive_glow(canvas, c_core, (1.0 - smoothstep(0.002, 0.008, d_beam)) * charge * 0.95 * border_fade)

    elif addon_id == "aurora_ribbon":
        # Crisp flowing S-curve silk ribbons anchored cleanly off right wing & lower tail (no murky blur!)
        for (ax, ay), ang_base, amp, col_r in [
            ((0.46, 0.43), 0.12, 0.060, c_outline),
            ((0.40, 0.75), 0.42, 0.052, c_pattern),
        ]:
            ca, sa = math.cos(ang_base), math.sin(ang_base)
            dx_r, dy_r = x - ax, y - ay
            u = dx_r * ca + dy_r * sa
            v = -dx_r * sa + dy_r * ca
            wave = amp * np.clip(u / 0.36, 0.0, 1.0) * np.sin(u * 18.0 - phase * tau * 2.0)
            striations = 0.65 + 0.35 * np.sin(u * 36.0 - phase * tau * 4.0)
            in_u = (u >= -0.01) & (u < 0.38) & out_mask
            fade_tail = np.clip(1.0 - np.maximum(u, 0.0) / 0.38, 0.0, 1.0) ** 0.75
            d_rib = np.where(in_u, np.abs(v - wave), 1e9)
            canvas = alpha_over(canvas, obsidian, (1.0 - smoothstep(0.009, 0.020, d_rib)) * 0.88 * fade_tail * border_fade)
            canvas = additive_glow(canvas, col_r, (1.0 - smoothstep(0.003, 0.012, d_rib)) * 0.96 * fade_tail * striations * border_fade)
            canvas = additive_glow(canvas, c_core, (1.0 - smoothstep(0.001, 0.006, d_rib)) * 0.78 * fade_tail * border_fade)

    elif addon_id == "lightning_tesla":
        # Thick razor-clean jagged forked lightning bolts firing from tip, wingtip, and heel!
        tick_k = int(state.get("tick_k", 0))
        rng_l = random.Random(4242 + tick_k)
        anchors = [
            ((0.08, 0.08), (0.36, 0.06)),
            ((0.58, 0.45), (0.89, 0.38)),
            ((0.48, 0.78), (0.78, 0.85)),
        ]
        for (ax, ay), (bx, by) in anchors:
            for s0x, s0y, s1x, s1y, inten in midpoint_lightning(ax, ay, bx, by, rng_l, depth=3, disp=0.055):
                d_bolt = np.where(out_mask, sd_segment(x, y, s0x, s0y, s1x, s1y), 1e9)
                canvas = alpha_over(canvas, obsidian, (1.0 - smoothstep(0.009, 0.019, d_bolt)) * 0.92 * inten * border_fade)
                canvas = additive_glow(canvas, c_outline, (1.0 - smoothstep(0.004, 0.012, d_bolt)) * 0.98 * inten * border_fade)
                canvas = additive_glow(canvas, c_core, (1.0 - smoothstep(0.002, 0.006, d_bolt)) * 0.95 * inten * border_fade)

    elif addon_id == "lotus_mandala":
        # Asymmetric 5-petal sacred origami fan emerging from the cursor's back-right shoulder
        ox, oy = 0.34, 0.34
        open_p = 0.5 + 0.5 * math.sin(phase * tau)
        for idx, base_deg in enumerate([-46.0, -18.0, 10.0, 38.0, 66.0]):
            spread = (idx - 2) * 0.14 * open_p
            ang = math.radians(base_deg) + spread
            plen = 0.36 + (0.07 if idx % 2 == 1 else 0.02) * open_p
            pw = 0.055 + 0.015 * open_p
            d_body, d_rim = _vesica_petal_sd(x, y, ox, oy, ang, plen, pw)
            d_body = np.where(out_mask, d_body, 1e9)
            d_rim = np.where(out_mask, d_rim, 1e9)
            p_col = c_outline if idx % 2 == 0 else c_pattern
            canvas = alpha_over(canvas, obsidian, (1.0 - smoothstep(0.004, 0.013, d_body)) * 0.86 * border_fade)
            canvas = additive_glow(canvas, p_col, (1.0 - smoothstep(0.002, 0.009, d_rim)) * 0.95 * border_fade)
            canvas = additive_glow(canvas, c_core, (d_body < -0.006).astype(np.float32) * 0.25 * border_fade)

    elif addon_id == "radar_sweep":
        # Tactical side sonar sector gauge with smooth sinusoidal oscillating beam
        rcx, rcy = 0.54, 0.44
        dx_r, dy_r = x - rcx, y - rcy
        rr = np.sqrt(dx_r * dx_r + dy_r * dy_r) + 1e-8
        ar = np.arctan2(dy_r, dx_r)
        sec_mask = (ar > -0.75) & (ar < 1.15) & out_mask
        d_arcs = np.where(sec_mask, np.minimum(np.abs(rr - 0.28), np.abs(rr - 0.18)), 1e9)
        sw = 0.20 + 0.90 * math.sin(phase * tau)
        d_ang = np.abs(ar - sw)
        beam_glow = np.exp(-((d_ang / 0.22) ** 2)) * sec_mask * (rr < 0.285)
        bx, by = rcx + math.cos(sw) * 0.28, rcy + math.sin(sw) * 0.28
        d_beam = np.where(out_mask, sd_segment(x, y, rcx, rcy, bx, by), 1e9)
        canvas = alpha_over(canvas, obsidian, (1.0 - smoothstep(0.007, 0.015, np.minimum(d_arcs, d_beam))) * 0.90 * border_fade)
        canvas = additive_glow(canvas, c_pattern, beam_glow * 0.55 * border_fade)
        canvas = additive_glow(canvas, c_outline, (1.0 - smoothstep(0.003, 0.008, d_arcs)) * 0.92 * border_fade)
        canvas = additive_glow(canvas, c_core, (1.0 - smoothstep(0.002, 0.007, d_beam)) * 0.96 * border_fade)

    elif addon_id == "frost_crystal":
        # Cryo icicles encrusting the blade (rendered directly into blade geometry) + orbiting snowflake crystal
        d_icicles = state.get("d_icicles")
        fr = float(state.get("freeze_amt", 0.0))
        if d_icicles is not None:
            ice_band = (1.0 - smoothstep(-0.002, 0.008, d_icicles)) * out_mask
            canvas = alpha_over(canvas, obsidian, (1.0 - smoothstep(0.008, 0.018, d_icicles)) * 0.90 * border_fade)
            canvas = additive_glow(canvas, c_core * 0.65 + c_outline * 0.35, ice_band * (0.72 + 0.28 * fr) * border_fade)
        # Small rotating 6-arm snow crystal tucked near upper-right notch
        fcx, fcy = 0.66, 0.26
        dx_f, dy_f = x - fcx, y - fcy
        rf = np.sqrt(dx_f * dx_f + dy_f * dy_f) + 1e-8
        af = np.arctan2(dy_f, dx_f) + phase * tau
        fold = np.abs((af % (tau / 6.0)) - (tau / 12.0))
        d_star = np.where((rf < 0.14) & out_mask, rf * np.sin(fold), 1e9)
        canvas = alpha_over(canvas, obsidian, (1.0 - smoothstep(0.006, 0.013, d_star)) * 0.88 * border_fade)
        canvas = additive_glow(canvas, c_core, (1.0 - smoothstep(0.002, 0.007, d_star)) * 0.92 * border_fade)

    elif addon_id == "phoenix_plume":
        # Crisp sculpted wavy flame plumes billowing upward off right & rear blade edges + rising embers!
        c_fire = np.clip(c_outline * 0.65 + np.array([1.00, 0.48, 0.08], dtype=np.float32) * 0.35, 0.0, 1.0)
        for idx, (ox, oy, ang_deg, length, wid, ph_off) in enumerate([
            (0.32, 0.25, -42.0, 0.36, 0.050, 0.0),
            (0.50, 0.42, -26.0, 0.35, 0.046, 1.4),
            (0.46, 0.66, -12.0, 0.32, 0.042, 2.8),
        ]):
            ang = math.radians(ang_deg) + 0.14 * math.sin(phase * tau * 2.0 + ph_off)
            ca, sa = math.cos(ang), math.sin(ang)
            dx_p, dy_p = x - ox, y - oy
            u = dx_p * ca + dy_p * sa
            v = -dx_p * sa + dy_p * ca
            t = np.clip(u / length, 0.0, 1.0)
            wave_v = 0.032 * t * np.sin(t * 9.0 - phase * tau * 4.0 + ph_off)
            hw = wid * np.sin(math.pi * (t ** 0.55)) * (1.0 - 0.15 * t)
            in_f = (u >= -0.01) & (u <= length) & out_mask
            d_fl = np.where(in_f, np.abs(v - wave_v) - hw, 1e9)
            d_rim = np.where(in_f, np.abs(np.abs(v - wave_v) - hw), 1e9)
            col_pl = c_fire if idx < 2 else c_pattern
            canvas = alpha_over(canvas, obsidian, (1.0 - smoothstep(0.005, 0.015, d_fl)) * 0.90 * border_fade)
            canvas = additive_glow(canvas, col_pl, (1.0 - smoothstep(0.002, 0.010, d_rim)) * 0.98 * border_fade)
            canvas = additive_glow(canvas, c_core, (d_fl < -0.005).astype(np.float32) * 0.45 * border_fade)
        # Rising smoothly fading ember sparks
        for k in range(4):
            em_t = (phase * 2.0 + k * 0.25) % 1.0
            em_fade = math.sin(math.pi * em_t)
            ex = 0.46 + k * 0.09 + 0.025 * math.sin(em_t * math.pi * 2.0 + k)
            ey = 0.64 - em_t * 0.42 - k * 0.04
            d_em = np.where(out_mask, np.sqrt((x - ex) ** 2 + (y - ey) ** 2), 1e9)
            canvas = alpha_over(canvas, obsidian, np.exp(-((d_em / 0.024) ** 2)) * 0.78 * em_fade * border_fade)
            canvas = additive_glow(canvas, c_core, np.exp(-((d_em / 0.016) ** 2)) * 0.96 * em_fade * border_fade)

    elif addon_id == "hex_shield":
        # Forward concave hexagonal Aegis deflector barrier shielding front/right blade flank
        scx, scy = 0.16, 0.16
        dx_h, dy_h = x - scx, y - scy
        rh = np.sqrt(dx_h * dx_h + dy_h * dy_h) + 1e-8
        ah = np.arctan2(dy_h, dx_h)
        in_sec = (ah > -0.25) & (ah < 1.25) & (rh > 0.44) & (rh < 0.62) & out_mask
        hex_grid = np.abs(np.sin(x * 38.0 + np.sin(y * 28.0))) * np.abs(np.cos(y * 38.0))
        hex_lines = np.where(in_sec, 1.0 - smoothstep(0.06, 0.26, hex_grid), 0.0)
        d_rim = np.where((ah > -0.25) & (ah < 1.25) & out_mask, np.minimum(np.abs(rh - 0.61), np.abs(rh - 0.45)), 1e9)
        wave_t = (phase * 2.0) % 1.0
        wave_fade = math.sin(math.pi * wave_t)
        impact_wave = np.exp(-(((rh - (0.44 + wave_t * 0.19)) / 0.045) ** 2)) * in_sec * wave_fade
        canvas = alpha_over(canvas, obsidian, np.clip(np.maximum(hex_lines, 1.0 - smoothstep(0.006, 0.014, d_rim)) * 0.85, 0.0, 0.90) * border_fade)
        canvas = additive_glow(canvas, c_pattern, hex_lines * 0.72 * border_fade)
        canvas = additive_glow(canvas, c_outline, (1.0 - smoothstep(0.003, 0.008, d_rim)) * 0.92 * border_fade)
        canvas = additive_glow(canvas, c_core, impact_wave * 0.85 * border_fade)

    elif addon_id == "musical_eq":
        # Slanted 6-bar equalizer staircase hugging the right edge of the blade
        beat = float(state.get("beat", 0.0))
        bar_ang = -0.35
        for k in range(6):
            bx = 0.56 + 0.015 * k
            by = 0.24 + 0.088 * k
            lvl = 0.045 + 0.075 * abs(math.sin(phase * tau * 2.0 + k * 0.95) * math.cos(phase * tau - k * 0.6)) + 0.035 * beat
            d_bar = np.where(out_mask, _rotated_box_sd(x, y, bx + lvl * 0.45, by, bar_ang, lvl * 0.55, 0.020), 1e9)
            bcol = c_outline if k % 2 == 0 else c_pattern
            canvas = alpha_over(canvas, obsidian, (1.0 - smoothstep(0.005, 0.012, d_bar)) * 0.90 * border_fade)
            canvas = additive_glow(canvas, bcol, (1.0 - smoothstep(0.002, 0.008, d_bar)) * 0.95 * border_fade)

    elif addon_id == "atom_nucleus":
        # Wide symmetric magnetic dipole butterfly flux loops bulging cleanly outside blade + racing quarks!
        ax0, ay0 = 0.20, 0.14
        bx0, by0 = 0.50, 0.76
        mx, my = 0.5 * (ax0 + bx0), 0.5 * (ay0 + by0)
        ux, uy = bx0 - ax0, by0 - ay0
        L = math.hypot(ux, uy)
        ca, sa = ux / L, uy / L
        dx_d, dy_d = x - mx, y - my
        lu = dx_d * ca + dy_d * sa
        lv = -dx_d * sa + dy_d * ca
        halfL = L * 0.5
        t_axis = np.clip(lu / halfL, -1.0, 1.0)
        for arch_amp, col_f, spd in [(0.38, c_outline, 1.0), (0.24, c_pattern, -1.0), (-0.30, c_outline * 0.6 + c_core * 0.4, 2.0)]:
            arch_v = arch_amp * (1.0 - t_axis * t_axis)
            in_b = (np.abs(lu) <= halfL + 0.02) & out_mask
            d_loop = np.where(in_b, np.abs(lv - arch_v), 1e9)
            canvas = alpha_over(canvas, obsidian, (1.0 - smoothstep(0.008, 0.016, d_loop)) * 0.90 * border_fade)
            canvas = additive_glow(canvas, col_f, (1.0 - smoothstep(0.003, 0.009, d_loop)) * 0.95 * border_fade)
            # Orbiting quark racing cleanly along the flux loop!
            qt = math.sin(phase * tau * spd)
            qu = qt * halfL
            qv = arch_amp * (1.0 - qt * qt)
            qx = mx + qu * ca - qv * sa
            qy = my + qu * sa + qv * ca
            d_q = np.where(out_mask, np.sqrt((x - qx) ** 2 + (y - qy) ** 2), 1e9)
            canvas = alpha_over(canvas, obsidian, np.exp(-((d_q / 0.028) ** 2)) * 0.85 * border_fade)
            canvas = additive_glow(canvas, c_core, np.exp(-((d_q / 0.020) ** 2)) * 0.98 * border_fade)

    elif addon_id == "eclipse_corona":
        # Tight crisp total-eclipse corona silhouette + magnetic solar prominence loops off blade edge
        d_halo = np.where(out_mask, np.abs(sd_blade - 0.022), 1e9)
        canvas = alpha_over(canvas, obsidian, (1.0 - smoothstep(0.010, 0.026, d_halo)) * 0.92 * border_fade)
        # Twin coronal magnetic prominence arches along right & lower flank
        for (px, py, rad, ang_off, col_p) in [
            (0.46, 0.36, 0.19, 0.0, c_outline),
            (0.38, 0.62, 0.17, 1.5, c_pattern),
        ]:
            dx_p, dy_p = x - px, y - py
            rp = np.sqrt(dx_p * dx_p + dy_p * dy_p) + 1e-8
            ap = np.arctan2(dy_p, dx_p)
            wob = 0.022 * np.sin(3.0 * ap + phase * tau * 2.0 + ang_off)
            d_arch = np.where(out_mask, np.abs(rp - (rad + wob)), 1e9)
            canvas = alpha_over(canvas, obsidian, (1.0 - smoothstep(0.008, 0.017, d_arch)) * 0.90 * border_fade)
            canvas = additive_glow(canvas, col_p, (1.0 - smoothstep(0.003, 0.010, d_arch)) * 0.98 * border_fade)

    return canvas


def render_addon_over(
    canvas,
    addon_id: str,
    mode: str,
    x,
    y,
    sd_blade,
    verts,
    phase: float,
    tau: float,
    border_fade,
    c_outline,
    c_pattern,
    c_core,
    geo: dict,
    state: dict,
    h: dict,
):
    """Render blade-surface overlays directly across/over the cursor after border & shine."""
    smoothstep = h["smoothstep"]
    sd_segment = h["sd_segment"]
    additive_glow = h["additive_glow"]
    midpoint_lightning = h["midpoint_lightning"]

    in_blade = (sd_blade < 0.010)

    if addon_id == "lightning_tesla":
        # Live internal arc crackling down the cursor blade spine + tip discharge spark!
        tick_k = int(state.get("tick_k", 0))
        rng_i = random.Random(7171 + tick_k)
        for s0x, s0y, s1x, s1y, inten in midpoint_lightning(0.07, 0.07, 0.42, 0.72, rng_i, depth=3, disp=0.032):
            d_bolt = sd_segment(x, y, s0x, s0y, s1x, s1y)
            canvas = additive_glow(canvas, c_core, (1.0 - smoothstep(0.001, 0.006, d_bolt)) * in_blade * 0.95 * inten)
        d_tip = geo["d_tip"]
        canvas = additive_glow(canvas, c_core, np.exp(-((d_tip / 0.030) ** 2)) * 0.85 * float(state.get("surge", 0.5)))

    elif addon_id == "frost_crystal":
        # Frosted crystalline specular veins across the cursor body during cryo freeze!
        fr = float(state.get("freeze_amt", 0.0))
        cracks = np.abs(np.sin((x * 22.0 + y * 14.0) + np.cos(x * 16.0 - y * 24.0)))
        frost_veins = (1.0 - smoothstep(0.0, 0.14, cracks)) * in_blade * (0.28 + 0.55 * fr)
        ice_col = np.clip(c_core * 0.7 + np.array([0.55, 0.90, 1.0], dtype=np.float32) * 0.3, 0.0, 1.0)
        canvas = additive_glow(canvas, ice_col, frost_veins)

    elif addon_id == "chrono_pendulum":
        # Subtle readable scan cues across blade matching each anomaly without visual clutter
        cmode = state.get("chrono_mode", "normal")
        c_gold = np.clip(c_core * 0.45 + np.array([1.00, 0.84, 0.28], dtype=np.float32) * 0.55, 0.0, 1.0)
        if cmode == "rewind":
            scan_pos = 0.88 * (1.0 - phase)
            d_scan = np.abs((x + y) * 0.5 - scan_pos)
            canvas = additive_glow(canvas, c_gold, np.exp(-((d_scan / 0.028) ** 2)) * in_blade * 0.58)
        elif cmode == "overdrive":
            scan_pos = ((phase * 2.0) % 1.0) * 0.92
            d_scan = np.abs((x + y) * 0.5 - scan_pos)
            canvas = additive_glow(canvas, c_gold, np.exp(-((d_scan / 0.024) ** 2)) * in_blade * 0.62)
        elif cmode == "dilate":
            c_ice = np.array([0.52, 0.84, 1.00], dtype=np.float32)
            canvas = additive_glow(canvas, c_ice, in_blade * 0.14)

    elif addon_id == "shrine_torii":
        # White-hot slash flash right across the fault shear line!
        cp = float(state.get("cut_pulse", 0.0))
        up = state.get("u_plane")
        if cp > 0.04 and up is not None:
            slash_line = (1.0 - smoothstep(0.0, 0.012, np.abs(up))) * (x < 0.56) * (y < 0.62)
            canvas = additive_glow(canvas, c_core, slash_line * cp * 0.98)

    elif addon_id == "orbital_satellites":
        # Tip energy flare when charge laser hits cursor tip
        ch = float(state.get("tip_charge", 0.0))
        if ch > 0.12:
            canvas = additive_glow(canvas, c_core, np.exp(-((geo["d_tip"] / 0.034) ** 2)) * ch * 0.96)

    elif addon_id == "radar_sweep":
        # Crisp military HUD lock-on corner brackets framing the cursor tip (0.06, 0.06)
        tx, ty = 0.075, 0.075
        pulse = 0.012 * math.sin(phase * tau * 2.0)
        br = 0.095 + pulse
        bl = 0.038
        segs = [
            (tx - br, ty - br, tx - br + bl, ty - br),
            (tx - br, ty - br, tx - br, ty - br + bl),
            (tx + br, ty - br, tx + br - bl, ty - br),
            (tx + br, ty - br, tx + br, ty - br + bl),
            (tx - br, ty + br, tx - br + bl, ty + br),
            (tx - br, ty + br, tx - br, ty + br - bl),
            (tx + br, ty + br, tx + br - bl, ty + br),
            (tx + br, ty + br, tx + br, ty + br - bl),
        ]
        for ax, ay, bx, by in segs:
            d_b = sd_segment(x, y, ax, ay, bx, by)
            canvas = additive_glow(canvas, c_core, (1.0 - smoothstep(0.002, 0.007, d_b)) * 0.88 * border_fade)

    elif addon_id == "musical_eq":
        # Crisp glowing oscilloscope waveform racing right down the cursor blade spine!
        u = (x - 0.10) * 0.45 + (y - 0.10) * 0.89
        v = -(x - 0.10) * 0.89 + (y - 0.10) * 0.45
        wave = 0.024 * np.sin(u * 42.0 - phase * tau * 4.0) * (1.0 + 0.6 * float(state.get("beat", 0.0)))
        d_osc = np.where((u > 0.02) & (u < 0.62) & in_blade, np.abs(v - wave), 1e9)
        canvas = additive_glow(canvas, c_core, (1.0 - smoothstep(0.002, 0.007, d_osc)) * 0.90)

    elif addon_id == "eclipse_corona":
        # Blinding diffraction diamond-ring starburst flare anchored near tip!
        fx, fy = 0.12 + 0.03 * math.cos(phase * tau), 0.12 + 0.03 * math.sin(phase * tau)
        dx_f, dy_f = x - fx, y - fy
        rf = np.sqrt(dx_f * dx_f + dy_f * dy_f) + 1e-6
        core_glow = np.exp(-((rf / 0.028) ** 2))
        spike_h = np.exp(-((np.abs(dy_f) / 0.006) ** 2)) * np.exp(-((np.abs(dx_f) / 0.13) ** 2))
        spike_v = np.exp(-((np.abs(dx_f) / 0.006) ** 2)) * np.exp(-((np.abs(dy_f) / 0.13) ** 2))
        flare = np.clip(core_glow + 0.85 * np.maximum(spike_h, spike_v), 0.0, 1.0) * border_fade
        canvas = additive_glow(canvas, c_core, flare * 0.98)

    return canvas
