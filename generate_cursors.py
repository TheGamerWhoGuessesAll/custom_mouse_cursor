from concurrent.futures import ThreadPoolExecutor
import io
import math
import os
import random
import struct
import sys
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from cursor_config import load_config, hex_to_rgb_tuple, is_standalone_shape_cfg
from tesseract_4d_math import (
    EDGES_4D,
    FACES_4D,
    INF_CHAMBER_QUADS,
    INF_EDGES_4D,
    OUTER_FACES_3D,
    project_tesseract_busy,
    project_tesseract_free_fast,
    project_tesseract_locked,
)
from experimental_mirror_cube import render_experimental_mirror_cursor
from experimental_mirror_v2 import render_experimental_v2_cursor
from experimental_mirror_v3 import render_experimental_v3_cursor
from replica_hypercube import render_replica_animated_cursor
from theme_effects import (
    apply_synergy_pattern,
    render_synergy_outside,
    render_theme_signature,
)
from addon_engine import (
    apply_addon_body_mod,
    apply_addon_physics,
    render_addon_over,
    render_addon_under,
)

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
_GEO_CACHE: dict[tuple, dict] = {}


def hex_to_np(hex_str: str) -> np.ndarray:
    r, g, b = hex_to_rgb_tuple(hex_str)
    return np.array([r / 255.0, g / 255.0, b / 255.0], dtype=np.float32)


def get_pointer_hotspot(cfg: dict | None = None) -> tuple[int, int]:
    if isinstance(cfg, dict):
        bstyle = cfg.get("border_style")
        if bstyle == "experimental_photo":
            return (2, 8)
        if bstyle == "replica_mirror":
            return (14, 14)
        if bstyle in ("hypercube_4d", "experimental_mirror", "experimental_mirror_v2", "experimental_mirror_v3"):
            return (16, 16)
        if bstyle == "event_horizon":
            return (15, 15)
    return (4, 4)


def smoothstep(edge0, edge1, x):
    t = np.clip((x - edge0) / (edge1 - edge0 + 1e-12), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def sd_segment(px, py, ax, ay, bx, by):
    pax = px - ax
    pay = py - ay
    bax = bx - ax
    bay = by - ay
    denom = bax * bax + bay * bay + 1e-12
    h = np.clip((pax * bax + pay * bay) / denom, 0.0, 1.0)
    dx = pax - bax * h
    dy = pay - bay * h
    return np.sqrt(dx * dx + dy * dy)


def _sd_seg_param(px, py, ax, ay, bx, by):
    """Return perpendicular segment SDF distance and normalized [0, 1] parameter along segment."""
    pax = px - ax
    pay = py - ay
    bax = bx - ax
    bay = by - ay
    denom = bax * bax + bay * bay + 1e-12
    h = np.clip((pax * bax + pay * bay) / denom, 0.0, 1.0)
    dx = pax - bax * h
    dy = pay - bay * h
    return np.sqrt(dx * dx + dy * dy), h


def sd_polygon(px, py, verts):
    n = len(verts)
    d2 = np.full_like(px, 1e9, dtype=np.float32)
    s = np.ones_like(px, dtype=np.float32)

    for i in range(n):
        j = (i - 1) % n
        vx, vy = verts[i]
        wx, wy = verts[j]
        ex, ey = wx - vx, wy - vy
        px_v = px - vx
        py_v = py - vy
        denom = ex * ex + ey * ey + 1e-12
        t = np.clip((px_v * ex + py_v * ey) / denom, 0.0, 1.0)
        bx = px_v - ex * t
        by = py_v - ey * t
        d2 = np.minimum(d2, bx * bx + by * by)

        c1 = py >= vy
        c2 = py < wy
        c3 = ex * py_v > ey * px_v
        cond = (c1 & c2 & c3) | ((~c1) & (~c2) & (~c3))
        s = np.where(cond, -s, s)

    return s * np.sqrt(d2)


def polygon_perimeter_u(px, py, verts):
    """Return normalized continuous arc-length u in [0, 1) along polygon perimeter for nearest edge point."""
    n = len(verts)
    seg_lens = []
    cum_lens = [0.0]
    for i in range(n):
        ax, ay = verts[i]
        bx, by = verts[(i + 1) % n]
        L = math.hypot(bx - ax, by - ay)
        seg_lens.append(L)
        cum_lens.append(cum_lens[-1] + L)
    total = cum_lens[-1] + 1e-8

    best_d2 = np.full_like(px, 1e9, dtype=np.float32)
    best_s = np.zeros_like(px, dtype=np.float32)
    for i in range(n):
        ax, ay = verts[i]
        bx, by = verts[(i + 1) % n]
        ex, ey = bx - ax, by - ay
        px_a = px - ax
        py_a = py - ay
        denom = ex * ex + ey * ey + 1e-12
        t = np.clip((px_a * ex + py_a * ey) / denom, 0.0, 1.0)
        dx = px_a - ex * t
        dy = py_a - ey * t
        d2 = dx * dx + dy * dy
        mask = d2 < best_d2
        best_d2 = np.where(mask, d2, best_d2)
        best_s = np.where(mask, cum_lens[i] + t * seg_lens[i], best_s)

    return np.mod(best_s / total, 1.0).astype(np.float32)


def alpha_over(dst, src_rgb, src_a):
    src_a = np.clip(src_a, 0.0, 1.0)[..., None]
    out_a = src_a + dst[..., 3:4] * (1.0 - src_a)
    out_rgb = src_rgb * src_a + dst[..., :3] * (1.0 - src_a)
    return np.concatenate([out_rgb, out_a], axis=-1)


def additive_glow(dst, glow_rgb, glow_a):
    glow_a = np.clip(glow_a, 0.0, 1.0)[..., None]
    out_rgb = np.clip(dst[..., :3] + glow_rgb * glow_a, 0.0, 1.0)
    out_a = np.clip(dst[..., 3:4] + glow_a * 0.94, 0.0, 1.0)
    return np.concatenate([out_rgb, out_a], axis=-1)


def midpoint_lightning(ax, ay, bx, by, rng, depth=3, disp=0.055):
    """Recursive midpoint-displacement lightning segments + forked offshoots."""
    pts = [(ax, ay), (bx, by)]
    cur_disp = disp
    for _ in range(depth):
        new_pts = [pts[0]]
        for i in range(len(pts) - 1):
            x0, y0 = pts[i]
            x1, y1 = pts[i + 1]
            mx, my = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
            dx, dy = x1 - x0, y1 - y0
            length = math.hypot(dx, dy) + 1e-8
            nx, ny = -dy / length, dx / length
            offset = rng.uniform(-cur_disp, cur_disp)
            new_pts.append((mx + nx * offset, my + ny * offset))
            new_pts.append((x1, y1))
        pts = new_pts
        cur_disp *= 0.52

    segs = [(pts[i][0], pts[i][1], pts[i + 1][0], pts[i + 1][1], 1.0) for i in range(len(pts) - 1)]
    for idx in (len(pts) // 3, (2 * len(pts)) // 3):
        if 0 < idx < len(pts) - 1:
            sx, sy = pts[idx]
            ang = rng.uniform(-1.2, 1.2)
            dx = (bx - ax) * rng.uniform(0.18, 0.30)
            dy = (by - ay) * rng.uniform(0.18, 0.30)
            ca, sa = math.cos(ang), math.sin(ang)
            ex = sx + (dx * ca - dy * sa)
            ey = sy + (dx * sa + dy * ca)
            segs.append((sx, sy, ex, ey, 0.7))
    return segs


def eval_lightning_segs(px, py, segs):
    d_min = np.full_like(px, 1e9, dtype=np.float32)
    w_out = np.zeros_like(px, dtype=np.float32)
    for x0, y0, x1, y1, w in segs:
        d = sd_segment(px, py, x0, y0, x1, y1)
        mask = d < d_min
        d_min = np.where(mask, d, d_min)
        w_out = np.where(mask, w, w_out)
    return d_min, w_out


def crystalline_fractal_zoom(px, py, cx, cy, phase, theta):
    dx = px - cx
    dy = py - cy
    wire_accum = np.zeros_like(px, dtype=np.float32)
    facet_accum = np.zeros_like(px, dtype=np.float32)

    for k in range(2):
        u = (phase + k / 2.0) % 1.0
        w = math.sin(u * math.pi) ** 1.2
        scale = 1.6 * (2.5 ** (1.0 - u))

        ang = theta * 0.25 + k * 0.6
        ca, sa = math.cos(ang), math.sin(ang)
        zx = (dx * ca - dy * sa) * scale
        zy = (dx * sa + dy * ca) * scale

        min_edge = np.full_like(px, 1e9, dtype=np.float32)
        for it in range(2):
            zx = np.abs(np.mod(zx + 1.0, 2.0) - 1.0)
            zy = np.abs(np.mod(zy + 1.0, 2.0) - 1.0)
            d_box = np.minimum(1.0 - zx, 1.0 - zy)
            d_diag = np.abs(zx - zy) * 0.707
            d_line = np.minimum(d_box, d_diag)
            min_edge = np.minimum(min_edge, d_line * (1.0 + it * 0.2))
            zx, zy = (zx - zy) * 1.414, (zx + zy) * 1.414

        wire = 1.0 - smoothstep(0.016, 0.055, min_edge)
        wire_accum += wire * w
        facet_accum += (1.0 - smoothstep(0.05, 0.18, min_edge)) * w

    return np.clip(wire_accum * 0.95, 0.0, 1.0), np.clip(facet_accum * 0.38, 0.0, 1.0)


def compute_interior_pattern(x, y, cx, cy, f_phase, theta, pattern: str, sd_shape=None, verts=None):
    """
    AAA multi-layer procedural blade shaders returning (wire, facet) in [0, 1].
    Every pattern uses multi-scale depth, razor-thin highlights, and rich facet shading
    comparable in detail and motion to crystalline_fractal_zoom.
    """
    if pattern == "quantum":
        # OG Quantum Blade: forged 3D beveled blade + twin braided quantum filaments + tip singularity
        if verts is not None and len(verts) >= 6:
            tx, ty = verts[0]
            ex = 0.5 * (verts[4][0] + verts[5][0])
            ey = 0.5 * (verts[4][1] + verts[5][1])
        else:
            tx, ty, ex, ey = cx - 0.18, cy - 0.30, cx + 0.16, cy + 0.36
        vx, vy = ex - tx, ey - ty
        vlen = math.hypot(vx, vy) + 1e-6
        ux, uy = vx / vlen, vy / vlen
        nx, ny = -uy, ux
        along = (x - tx) * ux + (y - ty) * uy
        perp = (x - tx) * nx + (y - ty) * ny

        # Razor central katana ridge + twin braided quantum harmonic waves
        d_spine = sd_segment(x, y, tx, ty, ex, ey)
        spine = (1.0 - smoothstep(0.005, 0.022, d_spine)) * (0.78 + 0.22 * np.sin(along * 18.0 - theta * 2.0))
        w1 = np.abs(perp - 0.032 * np.sin(along * 26.0 - theta * 2.0))
        w2 = np.abs(perp + 0.032 * np.sin(along * 26.0 - theta * 2.0))
        braid = (1.0 - smoothstep(0.004, 0.015, np.minimum(w1, w2))) * smoothstep(0.02, 0.18, along) * 0.72
        d_tip = np.sqrt((x - tx) ** 2 + (y - ty) ** 2)
        tip_core = np.exp(-((d_tip / 0.070) ** 2)) * (0.85 + 0.15 * math.sin(theta * 2.0))
        tip_ring = (1.0 - smoothstep(0.005, 0.016, np.abs(d_tip - (0.06 + 0.14 * f_phase)))) * (1.0 - f_phase) * 0.75
        wire = np.clip(np.maximum(np.maximum(spine * 1.1, braid), np.maximum(tip_core * 1.25, tip_ring)), 0.0, 1.0)
        # Forged asymmetric 3D bevel (bright left slope, deep cosmic right slope)
        bevel_side = smoothstep(-0.02, 0.04, perp) * 0.38 + (1.0 - smoothstep(-0.02, 0.04, perp)) * 0.12
        edge_sheen = (1.0 - smoothstep(0.0, 0.20, -sd_shape)) * 0.35 if sd_shape is not None else 0.2
        facet = np.clip(bevel_side + edge_sheen + tip_core * 0.45, 0.0, 1.0)
        return wire, facet

    if pattern == "circuit":
        # 2-layer cyberpunk PCB: dim deep bus layer + razor-sharp foreground routed traces + racing data packets
        # Layer 1: deep subtle background micro-bus
        bg_g = np.minimum(np.abs(np.mod(x * 18.0, 1.0) - 0.5), np.abs(np.mod(y * 18.0, 1.0) - 0.5))
        bg_trace = (1.0 - smoothstep(0.04, 0.11, bg_g)) * 0.28

        # Layer 2: sharp routed 0/45/90-degree foreground traces + IC vias + racing pulses
        sc = 11.0
        ux, uy = x * sc, y * sc
        cid_x, cid_y = np.floor(ux), np.floor(uy)
        fx, fy = ux - cid_x - 0.5, uy - cid_y - 0.5
        sel = np.mod(cid_x * 3.0 + cid_y * 7.0, 4.0)
        d_tr = np.where(
            sel < 0.5, np.abs(fy),
            np.where(sel < 1.5, np.abs(fx),
                     np.where(sel < 2.5, np.abs(fx - fy) * 0.707, np.abs(fx + fy) * 0.707))
        )
        fg_trace = 1.0 - smoothstep(0.032, 0.085, d_tr)
        r_via = np.sqrt(fx * fx + fy * fy)
        via_ring = (1.0 - smoothstep(0.03, 0.08, np.abs(r_via - 0.16))) * ((np.mod(cid_x + cid_y, 2.0) < 0.5).astype(np.float32))
        via_dot = (1.0 - smoothstep(0.05, 0.11, r_via)) * ((np.mod(cid_x * 2.0 + cid_y, 3.0) < 0.5).astype(np.float32))
        packet = np.clip(np.sin((x * 1.4 + y) * 16.0 - theta * 2.0), 0.0, 1.0) ** 3.0
        wire = np.clip(fg_trace * (0.48 + 0.78 * packet) + via_ring * 0.85 + via_dot * 1.15, 0.0, 1.0)
        facet = np.clip(bg_trace + fg_trace * 0.28 + packet * 0.22, 0.0, 1.0)
        return wire, facet

    if pattern == "plasma":
        # 2-pass domain-warped electric plasma filaments inside luminous nebula clouds
        dx, dy = x - cx, y - cy
        wx = dx + 0.08 * np.sin(dy * 15.0 + theta) + 0.04 * np.cos(dx * 21.0 - theta * 2.0)
        wy = dy + 0.08 * np.cos(dx * 15.0 - theta) + 0.04 * np.sin(dy * 21.0 + theta * 2.0)
        f1 = np.sin(wx * 16.0 - wy * 12.0 + theta) + 0.7 * np.cos(wx * 12.0 + wy * 19.0 - theta * 2.0)
        f2 = np.sin(wx * 28.0 + wy * 22.0 - theta * 2.0)
        ridge1 = np.clip(1.0 - np.abs(np.sin(f1 * 1.45)), 0.0, 1.0) ** 4.2
        ridge2 = np.clip(1.0 - np.abs(np.sin(f2 * 1.25)), 0.0, 1.0) ** 5.0 * 0.55
        cloud = np.clip(0.5 + 0.5 * np.sin(f1 * 1.1), 0.0, 1.0)
        wire = np.clip(np.maximum(ridge1 * 1.15, ridge2), 0.0, 1.0)
        facet = np.clip(cloud * 0.52 + ridge1 * 0.35, 0.0, 1.0)
        return wire, facet

    if pattern == "hex":
        # 2-layer parallax holographic hex shield with independently pulsing energy cells
        wire_acc = np.zeros_like(x, dtype=np.float32)
        facet_acc = np.zeros_like(x, dtype=np.float32)
        hx_w, hy_w = 1.0, 1.7320508
        for layer, (sc, weight, spd) in enumerate(((8.5, 1.0, 1.0), (16.5, 0.38, -1.0))):
            qx = (x - cx) * sc
            qy = (y - cy) * sc
            ix1, iy1 = np.floor(qx / hx_w), np.floor(qy / hy_w)
            dx1 = np.mod(qx, hx_w) - 0.5 * hx_w
            dy1 = np.mod(qy, hy_w) - 0.5 * hy_w
            ix2, iy2 = np.floor((qx + 0.5 * hx_w) / hx_w), np.floor((qy + 0.5 * hy_w) / hy_w)
            dx2 = np.mod(qx + 0.5 * hx_w, hx_w) - 0.5 * hx_w
            dy2 = np.mod(qy + 0.5 * hy_w, hy_w) - 0.5 * hy_w
            r1 = np.sqrt(dx1 * dx1 + dy1 * dy1)
            r2 = np.sqrt(dx2 * dx2 + dy2 * dy2)
            use1 = r1 < r2
            d_hex = np.where(
                use1,
                np.minimum(0.5 * (r2 - r1), 0.5 - np.abs(dx1)),
                np.minimum(0.5 * (r1 - r2), 0.5 - np.abs(dx2)),
            )
            cid = np.where(use1, ix1 * 13.7 + iy1 * 29.3, ix2 * 17.1 + iy2 * 31.7 + 5.0)
            cell_glow = (0.5 + 0.5 * np.sin(cid + theta * spd * 2.0)) ** 2.4
            wave = 0.65 + 0.35 * np.sin(np.hypot(x - cx, y - cy) * 16.0 - theta * 2.0)
            edge = (1.0 - smoothstep(0.032, 0.095, d_hex)) * wave
            wire_acc += edge * weight
            facet_acc += (cell_glow * 0.55 + edge * 0.25) * weight
        return np.clip(wire_acc * 1.05, 0.0, 1.0), np.clip(facet_acc * 0.72, 0.0, 1.0)

    if pattern == "galaxy":
        # Deep-space parallax cosmic rift: domain-warped nebula + micro-stars + 4-point diffraction star flares
        dx, dy = x - cx, y - cy
        r = np.sqrt(dx * dx + dy * dy) + 1e-5
        ang = np.arctan2(dy, dx)
        swirl = np.sin(ang * 2.0 + r * 15.0 - theta) * 0.5 + np.cos(ang * 3.0 - r * 11.0 + theta) * 0.5
        nebula = np.clip((0.5 + 0.5 * swirl) ** 1.6 * np.exp(-((r / 0.36) ** 1.6)), 0.0, 1.0)
        core_glow = np.exp(-((r / 0.09) ** 2))

        # Foreground 4-point diffraction-spike stars
        sc1 = 11.5
        gx1, gy1 = np.floor(x * sc1), np.floor(y * sc1)
        fx1, fy1 = np.mod(x * sc1, 1.0) - 0.5, np.mod(y * sc1, 1.0) - 0.5
        h1 = np.mod(np.sin(gx1 * 127.1 + gy1 * 311.7) * 43758.5453, 1.0)
        h2 = np.mod(np.sin(gx1 * 269.5 + gy1 * 183.3) * 43758.5453, 1.0)
        sx, sy = fx1 - (h1 - 0.5) * 0.55, fy1 - (h2 - 0.5) * 0.55
        d_dot = np.sqrt(sx * sx + sy * sy)
        d_cross = np.minimum(np.abs(sx) + np.abs(sy) * 0.22, np.abs(sy) + np.abs(sx) * 0.22)
        tw = 0.45 + 0.55 * np.sin(theta * 2.0 + h1 * 19.0)
        on1 = (h2 > 0.36).astype(np.float32)
        flare = np.maximum(1.0 - smoothstep(0.03, 0.14, d_dot), (1.0 - smoothstep(0.02, 0.10, d_cross)) * 0.85) * tw * on1

        # Deep background dust micro-stars
        sc2 = 24.0
        gx2, gy2 = np.floor(x * sc2), np.floor(y * sc2)
        fx2, fy2 = np.mod(x * sc2, 1.0) - 0.5, np.mod(y * sc2, 1.0) - 0.5
        h3 = np.mod(np.sin(gx2 * 91.3 + gy2 * 197.7) * 43758.5453, 1.0)
        dust = (1.0 - smoothstep(0.05, 0.20, np.sqrt(fx2 * fx2 + fy2 * fy2))) * (h3 > 0.65).astype(np.float32) * 0.55

        wire = np.clip(np.maximum(np.maximum(flare * 1.25, dust), core_glow * 0.95), 0.0, 1.0)
        facet = np.clip(nebula * 0.85 + core_glow * 0.55, 0.0, 1.0)
        return wire, facet

    if pattern == "matrix_code":
        # 2-depth parallax digital code rain with segmented glowing glyphs & bright droplet heads
        wire_acc = np.zeros_like(x, dtype=np.float32)
        facet_acc = np.zeros_like(x, dtype=np.float32)
        for cols, rows, spd, weight in ((13.0, 26.0, 2.0, 1.0), (22.0, 40.0, 1.0, 0.40)):
            cid = np.floor(x * cols)
            rid = np.floor(y * rows)
            fx = np.abs(np.mod(x * cols, 1.0) - 0.5)
            fy = np.abs(np.mod(y * rows, 1.0) - 0.5)
            cseed = np.mod(np.sin(cid * 91.7 + cols) * 43758.5453, 1.0)
            gseed = np.mod(np.sin(cid * 127.1 + rid * 311.7) * 43758.5453, 1.0)
            drop_u = np.mod(y * 3.2 - f_phase * spd + cseed * 7.0, 1.0)
            # Crisp glyph cell mask (vertical bar + random horizontal notch per glyph)
            glyph_box = (1.0 - smoothstep(0.22, 0.34, fx)) * (1.0 - smoothstep(0.26, 0.38, fy))
            glyph_cut = ((gseed > 0.22) | (fx > 0.10)).astype(np.float32)
            tail = np.clip((1.0 - drop_u) ** 1.9, 0.0, 1.0)
            head = (1.0 - smoothstep(0.0, 0.11, drop_u)) * 1.35
            wire_acc += glyph_box * glyph_cut * np.maximum(tail * 0.92, head) * weight
            facet_acc += (1.0 - smoothstep(0.25, 0.45, fx)) * tail * 0.42 * weight
        return np.clip(wire_acc, 0.0, 1.0), np.clip(facet_acc, 0.0, 1.0)

    if pattern == "lava":
        # 2-octave fractured obsidian plates with glowing primary magma veins + hairline secondary cracks
        wire_acc = np.zeros_like(x, dtype=np.float32)
        facet_acc = np.zeros_like(x, dtype=np.float32)
        for sc, w_edge, wt in ((6.2, 0.12, 1.0), (13.0, 0.09, 0.48)):
            qx, qy = x * sc, y * sc
            ix, iy = np.floor(qx), np.floor(qy)
            fx, fy = qx - ix, qy - iy
            d1 = np.full_like(x, 1e9, dtype=np.float32)
            d2 = np.full_like(x, 1e9, dtype=np.float32)
            for ox in (-1, 0, 1):
                for oy in (-1, 0, 1):
                    nx, ny = ix + ox, iy + oy
                    rx = np.mod(np.sin(nx * 127.1 + ny * 311.7) * 43758.5453, 1.0)
                    ry = np.mod(np.sin(nx * 269.5 + ny * 183.3) * 43758.5453, 1.0)
                    px = ox + 0.5 + 0.34 * np.sin(theta * 0.5 + rx * 6.283)
                    py = oy + 0.5 + 0.34 * np.cos(theta * 0.5 + ry * 6.283)
                    dist = np.sqrt((fx - px) ** 2 + (fy - py) ** 2)
                    m1 = dist < d1
                    d2 = np.where(m1, d1, np.minimum(d2, dist))
                    d1 = np.where(m1, dist, d1)
            crack = d2 - d1
            heat = 0.70 + 0.30 * np.sin((x * 1.3 + y) * 12.0 - theta * 2.0)
            wire_acc = np.maximum(wire_acc, (1.0 - smoothstep(0.015, w_edge, crack)) * heat * wt * 1.15)
            facet_acc += (1.0 - smoothstep(0.04, w_edge * 2.8, crack)) * heat * wt * 0.48
        return np.clip(wire_acc, 0.0, 1.0), np.clip(facet_acc, 0.0, 1.0)

    if pattern == "radar_rings":
        # 3D Infinite-Zoom Stargate Warp Tunnel + rotating segmented HUD arcs + sweeping scanner beam
        dx, dy = x - cx, y - cy
        r = np.sqrt(dx * dx + dy * dy) + 1e-5
        ang = np.arctan2(dy, dx)
        wire_acc = np.zeros_like(x, dtype=np.float32)
        facet_acc = np.zeros_like(x, dtype=np.float32)
        # Infinite logarithmic depth rings zooming outward
        log_r = np.log(r + 0.045) * 2.4 - f_phase * 2.0
        ring_f = np.mod(log_r, 1.0)
        d_ring = np.minimum(ring_f, 1.0 - ring_f)
        seg_mask = (np.cos(ang * 4.0 + np.floor(log_r) * 1.2 + theta) > -0.35).astype(np.float32)
        wire_acc += (1.0 - smoothstep(0.03, 0.11, d_ring)) * (0.45 + 0.55 * seg_mask)
        # 6 perspective radial tunnel rails converging to core
        spoke = np.abs(np.sin(ang * 3.0 - theta * 0.5)) * r
        wire_acc = np.maximum(wire_acc, (1.0 - smoothstep(0.004, 0.013, spoke)) * 0.65)
        # Rotating radar sweep cone
        sweep_a = np.mod(ang - theta, 2.0 * math.pi)
        sweep = np.exp(-((sweep_a / 0.75) ** 2))
        facet_acc = np.clip(sweep * 0.68 + np.exp(-((r / 0.12) ** 2)) * 0.65, 0.0, 1.0)
        wire_acc = np.maximum(wire_acc, (1.0 - smoothstep(0.004, 0.014, np.abs(sweep_a) * r)) * 0.95)
        return np.clip(wire_acc, 0.0, 1.0), facet_acc

    if pattern == "chevron_flow":
        # Aerodynamic Mach-Speed Warp Rails: tapered leading-edge chevrons + fading thrust wake + spine
        dx, dy = x - cx, y - cy
        u = dx * 0.707 + dy * 0.707
        v = np.abs(-dx * 0.707 + dy * 0.707)
        # Sawtooth wave gives crisp bright leading edge + smooth fading motion-blur wake behind each chevron!
        ch_u = np.mod((u - v * 1.05) * 8.5 - f_phase * 2.0, 1.0)
        lead = 1.0 - smoothstep(0.02, 0.14, ch_u)
        wake = np.clip((1.0 - ch_u) ** 2.4, 0.0, 1.0) * 0.55
        # Razor twin micro-rails along the center axis
        rail = (1.0 - smoothstep(0.005, 0.016, np.abs(v - 0.055))) * 0.75
        wire = np.clip(np.maximum(lead * 1.15, rail), 0.0, 1.0)
        facet = np.clip(wake + lead * 0.35, 0.0, 1.0)
        return wire, facet

    if pattern == "carbon":
        # Forged Carbon Twill + Damascus energy veins + 3D directional clear-coat reflection
        sc = 22.0
        u = (x + y) * sc
        v = (x - y) * sc
        fu, fv = np.mod(u, 1.0), np.mod(v, 1.0)
        # Real 2x2 twill carbon weave shift
        twill = np.mod(np.floor(u) + np.floor(v), 4.0) < 2.0
        weave = np.where(twill, np.sin(fu * math.pi) * (0.35 + 0.65 * fv), np.sin(fv * math.pi) * (0.35 + 0.65 * fu))
        # Subtle glowing forged-Damascus contour veins gliding over the carbon weave
        dam = np.sin((x * 18.0 + y * 11.0) + 1.4 * np.sin((x - y) * 14.0 - theta))
        vein = np.clip(1.0 - np.abs(dam), 0.0, 1.0) ** 5.0
        sheen = np.exp(-((((x - y) - math.sin(theta) * 0.35) / 0.16) ** 2))
        wire = np.clip(np.maximum(vein * 0.95, (weave ** 2.4) * (0.38 + 0.62 * sheen)), 0.0, 1.0)
        facet = np.clip(weave * 0.42 + sheen * 0.35, 0.0, 1.0)
        return wire, facet

    if pattern == "vortex_spin":
        # Accretion Disk Black Hole: dark event horizon + blazing photon ring + multi-arm relativistic filaments
        dx, dy = x - cx, y - cy
        r = np.sqrt(dx * dx + dy * dy) + 1e-5
        ang = np.arctan2(dy, dx)
        # Event horizon shadow center + razor-sharp photon ring
        horizon = smoothstep(0.055, 0.085, r)
        photon_ring = 1.0 - smoothstep(0.006, 0.022, np.abs(r - 0.082))
        # 2-scale twisted logarithmic spiral arms
        s1 = np.clip(0.5 + 0.5 * np.sin(ang * 3.0 + np.log(r + 0.03) * 10.5 - theta * 2.0), 0.0, 1.0) ** 3.6
        s2 = np.clip(0.5 + 0.5 * np.sin(ang * 6.0 + np.log(r + 0.03) * 16.0 - theta * 3.0), 0.0, 1.0) ** 5.0 * 0.65
        arms = np.maximum(s1, s2) * horizon * (1.0 - smoothstep(0.22, 0.48, r) * 0.35)
        wire = np.clip(np.maximum(photon_ring * 1.25, arms * 1.15), 0.0, 1.0)
        facet = np.clip(arms * 0.62 + photon_ring * 0.50, 0.0, 1.0)
        return wire, facet

    if pattern == "holo_scan":
        # Holographic 3D Perspective Grid + fine CRT micro-scanlines + razor laser sweep + glitch flicker
        # Perspective grid receding toward top tip
        pz = np.clip(y + 0.28, 0.15, 1.5)
        gx = np.abs(np.mod(((x - cx) / pz) * 5.2, 1.0) - 0.5)
        gy = np.abs(np.mod((1.4 / pz) - f_phase * 2.0, 1.0) - 0.5)
        grid = 1.0 - smoothstep(0.03, 0.095, np.minimum(gx, gy))
        # Fine micro-scanlines
        scan = 0.65 + 0.35 * np.sin(y * 145.0)
        beam_y = (f_phase * 1.25 - 0.12) % 1.0
        beam = np.exp(-(((y - beam_y) / 0.038) ** 2))
        wire = np.clip(np.maximum(grid * 0.88 * scan, beam * 1.15), 0.0, 1.0)
        facet = np.clip(beam * 0.55 + grid * 0.25 + 0.15 * scan, 0.0, 1.0)
        return wire, facet

    if pattern == "diamond_quilt":
        # 3D Cut Royal Gemstone: directional light/shadow diamond facets + razor bevel ridges + vertex sparkles
        sc = 8.5
        qx = (x + y) * sc
        qy = (x - y) * sc
        ix, iy = np.floor(qx), np.floor(qy)
        fx, fy = qx - ix - 0.5, qy - iy - 0.5
        d_edge = np.minimum(0.5 - np.abs(fx), 0.5 - np.abs(fy))
        d_diag = np.abs(np.abs(fx) - np.abs(fy)) * 0.707
        # 4 sub-triangular cut faces inside each diamond catch light from different angles!
        sub_face = np.where(np.abs(fx) > np.abs(fy), np.where(fx > 0, 0.85, 0.22), np.where(fy > 0, 0.58, 0.12))
        cell_hash = np.mod(np.sin(ix * 71.3 + iy * 139.7) * 43758.5453, 1.0)
        shimmer = 0.55 + 0.45 * np.sin(cell_hash * 12.0 + theta * 2.0)
        ridge = np.maximum(1.0 - smoothstep(0.025, 0.085, d_edge), (1.0 - smoothstep(0.02, 0.07, d_diag)) * 0.45)
        d_vert = np.sqrt((0.5 - np.abs(fx)) ** 2 + (0.5 - np.abs(fy)) ** 2)
        spark = (1.0 - smoothstep(0.04, 0.14, d_vert)) * (0.5 + 0.5 * np.sin(theta * 2.0 + ix * 3.0 - iy * 5.0)) ** 2.0
        wire = np.clip(np.maximum(ridge * 0.92, spark * 1.25), 0.0, 1.0)
        facet = np.clip(sub_face * shimmer * 0.82, 0.0, 1.0)
        return wire, facet

    if pattern == "voronoi_ice":
        # Glacial Crystal Prism: angular Voronoi shards with per-shard directional light-angle flashes + frosted cracks
        sc = 6.2
        qx, qy = (x - cx) * sc, (y - cy) * sc
        ix, iy = np.floor(qx), np.floor(qy)
        fx, fy = qx - ix, qy - iy
        d1 = np.full_like(x, 1e9, dtype=np.float32)
        d2 = np.full_like(x, 1e9, dtype=np.float32)
        best_rx = np.zeros_like(x, dtype=np.float32)
        best_ry = np.zeros_like(x, dtype=np.float32)
        best_dx = np.zeros_like(x, dtype=np.float32)
        best_dy = np.zeros_like(x, dtype=np.float32)
        for ox in (-1, 0, 1):
            for oy in (-1, 0, 1):
                nx, ny = ix + ox, iy + oy
                rx = np.mod(np.sin(nx * 127.1 + ny * 311.7) * 43758.5453, 1.0)
                ry = np.mod(np.sin(nx * 269.5 + ny * 183.3) * 43758.5453, 1.0)
                px = ox + 0.14 + 0.72 * rx
                py = oy + 0.14 + 0.72 * ry
                ddx, ddy = fx - px, fy - py
                dist = np.sqrt(ddx * ddx + ddy * ddy)
                m1 = dist < d1
                d2 = np.where(m1, d1, np.minimum(d2, dist))
                d1 = np.where(m1, dist, d1)
                best_rx = np.where(m1, rx, best_rx)
                best_ry = np.where(m1, ry, best_ry)
                best_dx = np.where(m1, ddx, best_dx)
                best_dy = np.where(m1, ddy, best_dy)
        # Razor frosted fracture lines + bevel highlight along each crystal face
        crack = 1.0 - smoothstep(0.015, 0.068, d2 - d1)
        # Per-shard tilted normal dot moving light vector -> realistic sparkling crystal reflections!
        tilt = best_dx * np.cos(best_rx * 6.283 + theta) + best_dy * np.sin(best_ry * 6.283 + theta)
        shard_spec = np.clip(0.5 + 0.5 * np.sin(best_rx * 15.0 + theta * 2.0 + tilt * 3.5), 0.0, 1.0) ** 2.0
        wire = np.clip(np.maximum(crack * 1.15, (shard_spec ** 3.0) * 0.72), 0.0, 1.0)
        facet = np.clip(shard_spec * 0.85 + crack * 0.35, 0.0, 1.0)
        return wire, facet

    if pattern == "solid":
        # Sleek anodized obsidian blade with subtle 3D center bevel sheen
        if verts is not None and len(verts) >= 6:
            tx, ty = verts[0]
            ex = 0.5 * (verts[4][0] + verts[5][0])
            ey = 0.5 * (verts[4][1] + verts[5][1])
            nx, ny = -(ey - ty), (ex - tx)
            nlen = math.hypot(nx, ny) + 1e-6
            side = ((x - tx) * nx + (y - ty) * ny) / nlen
            bevel = smoothstep(-0.02, 0.03, side) * 0.28 + 0.12
        else:
            bevel = np.full_like(x, 0.18, dtype=np.float32)
        wire = np.zeros_like(x, dtype=np.float32)
        if sd_shape is not None:
            facet = np.clip(bevel + 0.25 * (1.0 - smoothstep(0.0, 0.22, -sd_shape)), 0.0, 1.0)
        else:
            facet = np.clip(bevel, 0.0, 1.0)
        return wire, facet

    return crystalline_fractal_zoom(x, y, cx, cy, f_phase, theta)


def sample_palette(palette: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Smoothly sample a cyclic N-color RGB palette (N >= 2, shape (N, 3)) at t in R."""
    n = palette.shape[0]
    u = np.mod(t, 1.0) * n
    idx0 = np.floor(u).astype(np.int32) % n
    idx1 = (idx0 + 1) % n
    frac = (u - np.floor(u))[..., None]
    # Smooth cosine/cubic blend so each color zone stays vivid and distinct instead of muddy
    s = frac * frac * (3.0 - 2.0 * frac)
    return palette[idx0] * (1.0 - s) + palette[idx1] * s


def compose_interior_rgb(
    c_body,
    c_pattern,
    c_core,
    wire,
    facet,
    pattern: str,
    c_accent=None,
    grad_map=None,
    palette: np.ndarray | None = None,
    color_field: np.ndarray | None = None,
    phase: float = 0.0,
):
    if c_accent is None:
        c_accent = c_pattern
    if grad_map is None:
        g = 0.25
    else:
        g = grad_map[..., None]

    # Multi-color interior shader (2, 3, or 4 distinct colors inside the pattern!)
    if palette is not None and len(palette) >= 2:
        n_col = len(palette)
        cf = color_field if color_field is not None else (grad_map if grad_map is not None else np.zeros_like(wire))
        # Separate hue trajectories for crisp wire lines vs shaded facet fills so all 2-4 colors pop distinctly!
        t_wire = cf * (0.85 + 0.15 * n_col) + (1.0 - wire) * 0.22 + phase
        t_facet = cf * (0.75 + 0.12 * n_col) + (1.0 / n_col) + facet * 0.25 - phase
        c_wire_multi = sample_palette(palette, t_wire)
        c_facet_multi = sample_palette(palette, t_facet)

        if pattern == "solid":
            return np.clip(
                c_body * 0.72 + c_facet_multi * (0.55 * facet[..., None]) + c_wire_multi * (0.32 * facet[..., None]),
                0.0,
                1.0,
            )
        w = np.clip(wire * 1.14, 0.0, 1.0)[..., None]
        f = np.clip(facet, 0.0, 1.0)[..., None]
        rgb = (
            c_body * (1.0 - np.clip(w * 0.88 + f * 0.32, 0.0, 0.94))
            + c_facet_multi * (f * 0.62)
            + c_wire_multi * (w * 1.08 + f * 0.16)
            + c_core * (0.32 * (w ** 3.3))
        )
        return np.clip(rgb, 0.0, 1.0)

    # Classic shader (100% untouched for Cyber Prism & Celestial Nebula!)
    if pattern == "solid":
        return np.clip(
            c_body * 0.78 + c_pattern * (0.38 * facet[..., None] * (1.0 - g * 0.5)) + c_accent * (0.42 * facet[..., None] * (0.35 + g * 0.65)),
            0.0,
            1.0,
        )
    w = np.clip(wire * 1.12, 0.0, 1.0)[..., None]
    f = np.clip(facet, 0.0, 1.0)[..., None]
    # Rich iridescent 3-tone shading: deep obsidian crevices + vivid jewel-tone accent facets + chromatic shifting pattern filaments + white-hot peaks
    c_wire_irid = c_pattern * (1.0 - g * 0.34) + c_accent * (g * 0.34)
    rgb = (
        c_body * (1.0 - w * 0.88)
        + c_accent * (f * (0.42 + 0.22 * g))
        + c_wire_irid * (w * 1.04 + f * 0.18)
        + c_core * (0.34 * (w ** 3.2))
    )
    return np.clip(rgb, 0.0, 1.0)


def _sample_buf_bilinear(buf: np.ndarray, x: np.ndarray, y: np.ndarray, shift_x, shift_y) -> np.ndarray:
    """Fast vectorized bilinear warp of an HxWx4 RGBA buffer shifted by (shift_x, shift_y) in normalized coords."""
    h_px, w_px = buf.shape[0], buf.shape[1]
    src_fx = np.clip((x - shift_x) * (w_px - 1), 0.0, w_px - 1.001)
    src_fy = np.clip((y - shift_y) * (h_px - 1), 0.0, h_px - 1.001)
    ix0 = src_fx.astype(np.int32)
    iy0 = src_fy.astype(np.int32)
    ix1 = np.minimum(ix0 + 1, w_px - 1)
    iy1 = np.minimum(iy0 + 1, h_px - 1)
    fx = (src_fx - ix0)[..., None]
    fy = (src_fy - iy0)[..., None]
    return (
        buf[iy0, ix0] * (1.0 - fx) * (1.0 - fy)
        + buf[iy0, ix1] * fx * (1.0 - fy)
        + buf[iy1, ix0] * (1.0 - fx) * fy
        + buf[iy1, ix1] * fx * fy
    )


def _sample_poly_point(verts, u: float) -> tuple[float, float, float, float]:
    """Sample point (px, py) and outward unit normal (nx, ny) at normalized perimeter u in [0, 1)."""
    n = len(verts)
    lens = [math.hypot(verts[(i + 1) % n][0] - verts[i][0], verts[(i + 1) % n][1] - verts[i][1]) for i in range(n)]
    total = sum(lens) + 1e-8
    target = (u % 1.0) * total
    acc = 0.0
    for i, L in enumerate(lens):
        if acc + L >= target or i == n - 1:
            t = (target - acc) / (L + 1e-8)
            ax, ay = verts[i]
            bx, by = verts[(i + 1) % n]
            px = ax + (bx - ax) * t
            py = ay + (by - ay) * t
            ex, ey = (bx - ax) / (L + 1e-8), (by - ay) / (L + 1e-8)
            # Clockwise polygon -> outward normal is (ey, -ex) or (-ey, ex); flip outward away from centroid (0.28, 0.44)
            nx, ny = -ey, ex
            if (px - 0.28) * nx + (py - 0.44) * ny < 0.0:
                nx, ny = -nx, -ny
            return px, py, nx, ny
        acc += L
    return verts[0][0], verts[0][1], 0.0, -1.0


def render_styled_border(
    canvas,
    x,
    y,
    sd_blade,
    perim_u,
    d_tip,
    body_rgb,
    body_alpha,
    c_border_outer,
    c_border_neon,
    c_b1,
    c_b2,
    c_core,
    c_outline,
    irid_grad,
    border_style: str,
    phase: float,
    theta: float,
    frame_idx: int,
    border_fade,
    verts=None,
):
    """Render blade halo + interior + custom animated perimeter border style."""
    tau = 2.0 * math.pi
    obsidian = np.array([0.00, 0.00, 0.00], dtype=np.float32)
    # Keep the sharp clicking tip clean and unmistakable while letting edges burst with flair
    tip_guard = smoothstep(0.055, 0.145, d_tip) * border_fade

    if border_style == "classic":
        # Exact original Cyber Prism / Celestial Nebula classic border
        halo_alpha = (1.0 - smoothstep(0.014, 0.028, sd_blade)) * 0.99
        canvas = alpha_over(canvas, c_border_outer, halo_alpha)
        canvas = alpha_over(canvas, body_rgb, body_alpha * 0.99)
        edge_glow = 1.0 - smoothstep(0.006, 0.015, np.abs(sd_blade))
        c_rim_irid = np.clip(
            c_border_neon * (1.0 - irid_grad[..., None] * 0.28)
            + (c_outline * 0.72 + c_core * 0.28) * (irid_grad[..., None] * 0.28),
            0.0,
            1.0,
        )
        canvas = additive_glow(canvas, c_rim_irid, edge_glow * 0.99)
        return canvas

    if border_style == "prism_refract":
        # CYBER PRISM 2.0 (4.0s @ 30 FPS = 120f): Holographic obsidian-crystal rim with live chromatic light dispersion,
        # 4 orbiting diamond prism micro-shards, and a periodic physical Chromatic Prism Split + diamond flare lock-in!
        cyan = np.array([0.00, 0.92, 1.00], dtype=np.float32)
        violet = np.array([0.52, 0.36, 1.00], dtype=np.float32)
        magenta = np.array([1.00, 0.30, 0.85], dtype=np.float32)
        white_p = np.array([1.00, 1.00, 1.00], dtype=np.float32)

        t_sec = phase * 4.0
        t_sp = t_sec - 1.60
        charge_w = 0.0
        split_w = 0.0
        flare_w = 0.0
        if 0.0 <= t_sp < 0.22:
            charge_w = math.sin((t_sp / 0.22) * math.pi) ** 0.70
        elif 0.22 <= t_sp < 0.56:
            u = (t_sp - 0.22) / 0.34
            split_w = 1.0 - (1.0 - u) ** 2.6
        elif 0.56 <= t_sp < 0.88:
            u = (t_sp - 0.56) / 0.32
            split_w = 1.0 + 0.08 * math.sin(u * math.pi)
        elif 0.88 <= t_sp < 1.12:
            u = (t_sp - 0.88) / 0.24
            split_w = (1.0 - u) ** 2.2
        elif 1.12 <= t_sp < 1.42:
            u = (t_sp - 1.12) / 0.30
            flare_w = math.sin(u * math.pi) ** 0.72

        # Build complete holographic crystal blade RGBA buffer (clean obsidian outline + live chromatic prism rim)
        disp_u = 0.5 + 0.5 * np.sin(perim_u * tau * 3.0 - phase * tau * 4.0)
        disp_v = 0.5 + 0.5 * np.cos(perim_u * tau * 5.0 + phase * tau * 4.0)
        rim_col = np.clip(
            cyan * ((1.0 - disp_u)[..., None] * 0.85 + 0.15)
            + violet * (disp_u[..., None] * 0.78)
            + magenta * ((disp_v ** 2.4)[..., None] * 0.42)
            + white_p * ((disp_u * disp_v) ** 2.6)[..., None] * 0.75,
            0.0,
            1.0,
        )
        blade_buf = np.zeros_like(canvas)
        halo_a = (1.0 - smoothstep(0.015, 0.030, sd_blade)) * 0.99
        blade_buf = alpha_over(blade_buf, obsidian, halo_a)
        # Subtle inner crystal brightening during charge & lock-in
        fill_boost = np.clip(body_rgb + cyan * (0.28 * charge_w) + white_p * (0.22 * flare_w + 0.14 * split_w), 0.0, 1.0)
        blade_buf = alpha_over(blade_buf, fill_boost, body_alpha * 0.99)
        edge_glow = (1.0 - smoothstep(0.005, 0.016, np.abs(sd_blade))) * (0.95 + 0.25 * max(charge_w, split_w))
        blade_buf = additive_glow(blade_buf, rim_col, np.clip(edge_glow, 0.0, 1.0))
        # Crisp white specular razor bevel on the very rim
        razor_rim = (1.0 - smoothstep(0.001, 0.006, np.abs(sd_blade))) * (0.55 + 0.45 * disp_v)
        blade_buf = additive_glow(blade_buf, white_p, razor_rim * 0.92)

        if split_w > 0.005:
            # VIVID PHYSICAL CHROMATIC PRISM SPLIT: Electric cyan echo refracts up-left (~7px), Neon violet-magenta down-right (~8px)!
            dx_c, dy_c = -0.105 * split_w, -0.042 * split_w
            dx_v, dy_v = +0.112 * split_w, +0.056 * split_w
            buf_c = _sample_buf_bilinear(blade_buf, x, y, dx_c, dy_c)
            buf_v = _sample_buf_bilinear(blade_buf, x, y, dx_v, dy_v)

            lum_c = (0.299 * buf_c[..., 0] + 0.587 * buf_c[..., 1] + 0.114 * buf_c[..., 2])[..., None]
            lum_v = (0.299 * buf_v[..., 0] + 0.587 * buf_v[..., 1] + 0.114 * buf_v[..., 2])[..., None]
            ghost_c_rgb = np.clip(cyan * (0.72 + 0.85 * lum_c) + white_p * (lum_c ** 1.5) * 0.60, 0.0, 1.0)
            ghost_v_rgb = np.clip(violet * (0.55 + 0.70 * lum_v) + magenta * (0.45 + 0.65 * lum_v) + white_p * (lum_v ** 1.7) * 0.45, 0.0, 1.0)
            ga_c = buf_c[..., 3] * (0.88 * min(1.0, split_w)) * border_fade
            ga_v = buf_v[..., 3] * (0.88 * min(1.0, split_w)) * border_fade

            canvas = alpha_over(canvas, obsidian, ga_c * 0.72)
            canvas = alpha_over(canvas, obsidian, ga_v * 0.72)
            canvas = alpha_over(canvas, ghost_c_rgb, ga_c * 0.95)
            canvas = alpha_over(canvas, ghost_v_rgb, ga_v * 0.95)
            canvas = additive_glow(canvas, cyan, ga_c * 0.42)
            canvas = additive_glow(canvas, magenta, ga_v * 0.42)

            # 5 razor-sharp prismatic dispersion light-beams firing across the split echoes!
            for b_idx, (b_ox, b_oy) in enumerate(((0.18, 0.22), (0.28, 0.36), (0.36, 0.50), (0.44, 0.64), (0.22, 0.52))):
                d_bm = sd_segment(x, y, b_ox + dx_c * 1.15, b_oy + dy_c * 1.15, b_ox + dx_v * 1.15, b_oy + dy_v * 1.15)
                bm_a = (1.0 - smoothstep(0.002, 0.013, d_bm)) * min(1.0, split_w) * 0.95 * border_fade
                b_col = cyan if (b_idx % 2 == 0) else magenta
                canvas = additive_glow(canvas, b_col, bm_a * 0.90)
                canvas = additive_glow(canvas, white_p, (1.0 - smoothstep(0.001, 0.006, d_bm)) * min(1.0, split_w) * 0.98 * border_fade)

            # Locked real crystal blade sits dead-center on top (hotspot (4, 4) stays 100% locked!)
            canvas = alpha_over(canvas, blade_buf[..., :3], blade_buf[..., 3])
        else:
            canvas = alpha_over(canvas, blade_buf[..., :3], blade_buf[..., 3])

        # 4 bright orbiting holographic diamond prism shards gliding around the crystal blade!
        if verts is not None:
            for k in range(4):
                u_s = (phase * 2.0 + k * 0.25) % 1.0
                bx, by, bnx, bny = _sample_poly_point(verts, (u_s + 0.12) % 1.0)
                dist_o = 0.064 + 0.032 * split_w + 0.012 * math.sin(phase * tau * 4.0 + k * 1.6)
                sx, sy = bx + bnx * dist_o, by + bny * dist_o
                dx_s, dy_s = x - sx, y - sy
                d_dia = np.abs(dx_s) * 1.12 + np.abs(dy_s) * 0.88
                d_dia = np.where(sd_blade > 0.014, d_dia, 1e9)
                sh_col = cyan if (k % 2 == 0) else (magenta * 0.55 + violet * 0.45)
                sh_sz = 0.032 + 0.007 * split_w
                canvas = alpha_over(canvas, obsidian, (1.0 - smoothstep(sh_sz, sh_sz + 0.014, d_dia)) * 0.95 * border_fade)
                canvas = alpha_over(canvas, sh_col, (1.0 - smoothstep(sh_sz * 0.42, sh_sz, d_dia)) * 0.99 * border_fade)
                canvas = additive_glow(canvas, white_p, (1.0 - smoothstep(0.001, sh_sz * 0.52, d_dia)) * 1.0 * border_fade)

        # Blazing 4-point holographic diamond flare + expanding chromatic prism shock-diamond on lock-in!
        if flare_w > 0.01:
            fcx, fcy = 0.30, 0.44
            ddx, ddy = x - fcx, y - fcy
            dc_f = np.sqrt(ddx * ddx + ddy * ddy)
            cross_f = np.minimum(np.abs(ddy) + np.abs(ddx) * 0.14, np.abs(ddx) + np.abs(ddy) * 0.14)
            star_f = (1.0 - smoothstep(0.002, 0.018, cross_f)) * (1.0 - smoothstep(0.08, 0.32, dc_f)) * flare_w * border_fade
            canvas = alpha_over(canvas, obsidian, (1.0 - smoothstep(0.007, 0.025, cross_f)) * (1.0 - smoothstep(0.10, 0.34, dc_f)) * flare_w * 0.85 * border_fade)
            canvas = additive_glow(canvas, cyan, star_f * 1.0)
            canvas = additive_glow(canvas, white_p, (1.0 - smoothstep(0.001, 0.010, cross_f)) * (1.0 - smoothstep(0.06, 0.26, dc_f)) * flare_w * 1.0 * border_fade)
            u_r = (t_sp - 1.12) / 0.30
            r_dia = 0.08 + 0.32 * (u_r ** 0.62)
            d_ring = np.abs((np.abs(ddx) + np.abs(ddy)) - r_dia)
            canvas = alpha_over(canvas, obsidian, (1.0 - smoothstep(0.006, 0.018, d_ring)) * flare_w * 0.72 * border_fade)
            canvas = additive_glow(canvas, cyan * 0.55 + magenta * 0.45, (1.0 - smoothstep(0.003, 0.014, d_ring)) * flare_w * 0.98 * border_fade)
            canvas = additive_glow(canvas, white_p, (1.0 - smoothstep(0.001, 0.006, d_ring)) * flare_w * 0.95 * border_fade)

        return canvas

    if border_style == "flames":
        # Living Roaring Wildfire: upward-curling flame tongues + 3-stage blackbody heat + 8 rising curled embers!
        u_curl = perim_u * 10.0 - phase * 3.0 + 0.42 * np.sin(np.maximum(sd_blade, 0.0) * 68.0 - phase * tau * 4.0)
        w1 = np.sin(u_curl * tau + y * 11.0)
        w2 = np.sin(u_curl * tau * 1.8 - x * 13.0 + phase * tau * 3.0)
        w3 = np.cos(perim_u * tau * 24.0 - phase * tau * 5.0)
        lick = np.clip(0.50 + 0.40 * w1 + 0.24 * w2 + 0.14 * w3, 0.0, 1.0) ** 1.45
        flame_h = (0.015 + 0.058 * lick) * tip_guard
        sd_flame = sd_blade - flame_h
        # Scorched dark contrast backing
        canvas = alpha_over(canvas, np.clip(c_border_outer * 0.62, 0.0, 1.0), (1.0 - smoothstep(0.006, 0.025, sd_flame)) * 0.96 * border_fade)
        # 3-stage fire color ramp: outer flame c_b1 -> hot mid c_b2 -> white-hot inner combustion core
        flame_mask = (1.0 - smoothstep(-0.002, 0.010, sd_flame)) * (sd_blade > -0.006) * border_fade
        heat = np.clip(1.0 - sd_blade / (flame_h + 0.012), 0.0, 1.0)
        heat_n = heat[..., None]
        flame_col = np.where(
            heat_n < 0.55,
            c_b1 * (1.0 - heat_n / 0.55) + c_b2 * (heat_n / 0.55),
            c_b2 * (1.0 - (heat_n - 0.55) / 0.45) + c_core * ((heat_n - 0.55) / 0.45),
        )
        canvas = alpha_over(canvas, np.clip(flame_col, 0.0, 1.0), flame_mask * 0.98)
        canvas = additive_glow(canvas, c_b2, flame_mask * (heat ** 1.4) * 0.72)
        # Blade interior + blazing white-hot inner fire rim
        canvas = alpha_over(canvas, body_rgb, body_alpha * 0.99)
        rim = 1.0 - smoothstep(0.005, 0.014, np.abs(sd_blade))
        canvas = additive_glow(canvas, np.clip(c_b2 * 0.40 + c_core * 0.60, 0.0, 1.0), rim * 0.99)
        # 8 real detached fiery embers & curled fire-wisps rising smoothly upward off the blade's edges!
        if verts is not None:
            for k in range(8):
                u_e = (phase * 2.0 + k * 0.125) % 1.0
                fade_e = math.sin(u_e * math.pi) ** 0.9
                base_u = (0.14 + k * 0.105) % 1.0
                bx, by, bnx, bny = _sample_poly_point(verts, base_u)
                ex = bx + bnx * (0.025 + 0.055 * u_e) + 0.018 * math.sin(u_e * tau * 2.0 + k)
                ey = by + bny * (0.020 + 0.030 * u_e) - 0.11 * u_e
                rad = 0.014 * (1.0 - 0.45 * u_e)
                d_e = np.sqrt((x - ex) ** 2 + (y - ey) ** 2)
                d_e = np.where(sd_blade > 0.008, d_e, 1e9)
                canvas = alpha_over(canvas, obsidian, (1.0 - smoothstep(rad + 0.005, rad + 0.013, d_e)) * fade_e * 0.88 * border_fade)
                canvas = alpha_over(canvas, c_b1, (1.0 - smoothstep(rad * 0.45, rad, d_e)) * fade_e * 0.98 * border_fade)
                canvas = additive_glow(canvas, np.clip(c_b2 * 0.4 + c_core * 0.6, 0.0, 1.0), (1.0 - smoothstep(0.001, rad * 0.55, d_e)) * fade_e * 0.98 * border_fade)
        return canvas

    if border_style == "dismantle":
        # ULTRA-VIOLENT 10.0s DOMAIN EXPANSION (200f @ 20 FPS — safely under Windows win32k .ani frame limit = 0% lag!):
        #   - 40 RELENTLESS Malevolent Shrine Dismantle cuts (faster 0.83s frenzy cycle + deeper edge gouging)
        #   - ULTRA-VIOLENT WORLD-CUTTING SLASH (every 10.0s, t = 0.15s -> 2.65s):
        #       double-hairline reality tear -> manga monochrome impact-frame strobe -> 14px violent chasm +
        #       3-strand space-rip slash + 6-ray starburst + 12 sizzling chasm shards + spatial void lightning -> slam shut!
        #   - DRAMATIC ULTRA-VIOLENT 22-CLEAVE SEQUENCE (t = 4.10s -> 7.80s, cooldown paused during animation):
        #       0.50s dismantle die-down -> 0.50s dead-silent empty lull -> 22 accelerating feral Cleaves with per-hit
        #       blade recoil jolts -> cataclysmic monochrome+crimson detonation with blade shake & 12 explosive shards!
        crimson = np.array([1.00, 0.03, 0.16], dtype=np.float32)
        blood_dark = np.array([0.42, 0.00, 0.06], dtype=np.float32)
        white_hot = np.array([1.00, 0.96, 0.98], dtype=np.float32)

        t_sec = phase * 10.0

        # --- ACT 1: ULTRA-VIOLENT WORLD-CUTTING SLASH (EVERY 10.0 SECONDS: t = 0.10s -> 2.50s) ---
        # Starts cleanly after t=0.00s and finishes cleanly at t=2.500s (exact multiple of 0.8333s base Dismantle cycle!)
        t_wcs = t_sec - 0.10
        pre_cut_w = 0.0
        if 0.0 <= t_wcs < 0.30:
            pre_cut_w = math.sin((t_wcs / 0.30) * math.pi) ** 0.42

        split_t = 0.0
        slash_w = 0.0
        wcs_impact_strobe = 0.0
        noise_dim = 1.0
        seal_flash = 0.0
        if 0.0 <= t_wcs < 0.30:
            noise_dim = 1.0 - 0.52 * (t_wcs / 0.30)
        elif 0.30 <= t_wcs < 0.60:
            # CATACLYSMIC BISECTION IMPACT — violent recoil overshoot to 1.28x!
            u = (t_wcs - 0.30) / 0.30
            split_t = 1.28 * (1.0 - (1.0 - u) ** 3.2)
            slash_w = u ** 0.25
            wcs_impact_strobe = math.sin(min(1.0, u / 0.65) * math.pi) if u < 0.65 else 0.0
            noise_dim = 0.18
        elif 0.60 <= t_wcs < 0.95:
            u = (t_wcs - 0.60) / 0.35
            split_t = 1.28 - 0.14 * u + 0.04 * math.sin(u * math.pi * 6.0) * (1.0 - u)
            slash_w = (1.0 - u) ** 1.15
            noise_dim = 0.18 + 0.56 * u
        elif 0.95 <= t_wcs < 1.80:
            u = (t_wcs - 0.95) / 0.85
            split_t = 1.14 - 0.08 * (u ** 1.4) + 0.015 * math.sin(u * math.pi * 10.0)
            noise_dim = 0.74
        elif 1.80 <= t_wcs < 2.15:
            u = (t_wcs - 1.80) / 0.35
            split_t = 1.06 * ((1.0 - u) ** 2.6)
            noise_dim = 0.74 + 0.26 * u
        elif 2.15 <= t_wcs < 2.40:
            u = (t_wcs - 2.15) / 0.25
            seal_flash = math.sin(u * math.pi) ** 0.65

        # --- ACT 2: DRAMATIC ULTRA-VIOLENT 22-CLEAVE SEQUENCE (t = 4.167s -> 7.500s) ---
        #   0.00-0.50s (4.167-4.667s): 40 Dismantles thin down to 5 over 0.50s!
        #   0.50-1.00s (4.667-5.167s): 0.50s ominous low-intensity lull with EXACTLY 5 active Dismantle slashes!
        #   1.00-2.25s (5.167-6.417s): 22 feral Cleaves rip one-by-one WITH 10 active Dismantle slashes!
        #   2.20-3.00s (6.367-7.167s): CATACLYSMIC 4-Shard 22-Cleave detonation + 18 explosive shards!
        #   3.00-3.33s (7.167-7.500s): Seared molten scars cool as all 40 Dismantles roar cleanly back to 100%!
        t_clv = t_sec - (25.0 / 6.0)
        dismantle_fade = 1.0
        dismantle_stride = 1  # 1=40 cuts, 2=20 cuts, 4=10 cuts, 8=5 cuts
        clv_t = -1.0
        clv_det_w = 0.0
        clv_scar_w = 0.0
        clv_impact_strobe = 0.0
        ominous_silence = 0.0
        if 0.0 <= t_clv < 0.50:
            u = t_clv / 0.50
            dismantle_fade = 1.0 - 0.22 * u
            dismantle_stride = 1 if u < 0.28 else (2 if u < 0.58 else (4 if u < 0.84 else 5))
        elif 0.50 <= t_clv < 1.00:
            # 0.50s tense ominous lull right before Cleaves — 8 cuts/cycle => ~5 Dismantle slashes fire across the 0.50s lull!
            dismantle_stride = 5
            dismantle_fade = 0.80
            ominous_silence = math.sin(((t_clv - 0.50) / 0.50) * math.pi)
        elif 1.00 <= t_clv < 2.25:
            # Keep EXACTLY 10 sharp Dismantle slashes (40 / 4 = 10) ripping during the 22-Cleave buildup!
            dismantle_stride = 4
            dismantle_fade = 0.88
            clv_t = (t_clv - 1.00) / 1.25
        if 2.20 <= t_clv < 3.00:
            u = (t_clv - 2.20) / 0.80
            dismantle_stride = 1
            dismantle_fade = 0.25 * u
            # Snappy anime flash-detonation peak at u=0.22, then snaps away so you clearly SEE the 4 shattered wedges!
            if u < 0.22:
                clv_det_w = (u / 0.22) ** 0.38
            else:
                clv_det_w = max(0.0, 1.0 - (u - 0.22) / 0.72) ** 1.45
            clv_scar_w = min(1.0, u * 2.4)
            if 0.05 <= u <= 0.34:
                clv_impact_strobe = math.sin(((u - 0.05) / 0.29) * math.pi)
            noise_dim = min(noise_dim, 1.0 - 0.85 * max(clv_det_w, 0.75 if u < 0.75 else 0.0))
        elif 3.00 <= t_clv < (10.0 / 3.0):
            u = (t_clv - 3.00) / (1.0 / 3.0)
            dismantle_fade = 0.25 + 0.75 * (u ** 0.85)
            clv_scar_w = (1.0 - u) ** 1.35

        # 0) Violent Jagged Sukuna Cursed Energy Aura (exact 12-cycle integer frequency so seq-chunk base loop is 100% seamless!)
        aura_amp = 0.30 + 0.70 * max(dismantle_fade, clv_det_w * 1.25, slash_w * 1.25, 0.55 if clv_t >= 0.0 else 0.0)
        cursed_wave = (
            0.55
            + 0.34 * np.sin(perim_u * tau * 11.0 - phase * tau * 12.0)
            + 0.28 * np.cos(perim_u * tau * 19.0 + phase * tau * 24.0)
        )
        cursed_reach = 0.016 + (0.038 * aura_amp) * np.clip(cursed_wave, 0.0, 1.0)
        cursed_outer = (1.0 - smoothstep(0.002, cursed_reach, sd_blade)) * smoothstep(-0.004, 0.006, sd_blade) * border_fade * min(1.0, aura_amp)
        cursed_inner = (1.0 - smoothstep(0.001, cursed_reach * 0.58, sd_blade)) * smoothstep(-0.003, 0.005, sd_blade) * border_fade * min(1.0, aura_amp)

        # 1) 40 RELENTLESS HIGH-VELOCITY Malevolent Shrine Dismantle cuts tearing nonstop across the blade!
        cuts = (
            (0.24, 0.05, 0.70, 0.44, 0.000, 1.38),
            (0.68, 0.10, 0.20, 0.52, 0.025, 1.30),
            (0.02, 0.22, 0.26, 0.02, 0.050, 1.18),
            (0.03, 0.16, 0.14, 0.76, 0.075, 1.28),
            (0.14, 0.05, 0.68, 0.36, 0.100, 1.22),
            (0.20, 0.20, 0.72, 0.52, 0.125, 1.34),
            (0.06, 0.42, 0.66, 0.68, 0.150, 1.20),
            (0.02, 0.48, 0.26, 0.86, 0.175, 1.26),
            (0.26, 0.44, 0.64, 0.92, 0.200, 1.40),
            (0.68, 0.50, 0.18, 0.86, 0.225, 1.34),
            (0.16, 0.90, 0.64, 0.68, 0.250, 1.24),
            (0.02, 0.76, 0.40, 0.46, 0.275, 1.22),
            (0.08, 0.03, 0.66, 0.34, 0.300, 1.36),
            (0.04, 0.38, 0.30, 0.04, 0.325, 1.22),
            (0.02, 0.66, 0.28, 0.32, 0.350, 1.20),
            (0.58, 0.14, 0.38, 0.70, 0.375, 1.30),
            (0.70, 0.34, 0.18, 0.60, 0.400, 1.38),
            (0.24, 0.30, 0.70, 0.76, 0.425, 1.30),
            (0.03, 0.62, 0.38, 0.90, 0.450, 1.22),
            (0.24, 0.90, 0.66, 0.58, 0.475, 1.30),
            (0.04, 0.06, 0.12, 0.76, 0.500, 1.32),
            (0.60, 0.20, 0.44, 0.88, 0.525, 1.26),
            (0.05, 0.52, 0.70, 0.46, 0.550, 1.36),
            (0.12, 0.80, 0.60, 0.90, 0.575, 1.22),
            (0.10, 0.12, 0.56, 0.74, 0.600, 1.32),
            (0.54, 0.06, 0.14, 0.66, 0.625, 1.28),
            (0.03, 0.30, 0.58, 0.22, 0.650, 1.20),
            (0.30, 0.16, 0.74, 0.60, 0.675, 1.34),
            (0.72, 0.26, 0.12, 0.44, 0.700, 1.30),
            (0.18, 0.56, 0.66, 0.84, 0.725, 1.26),
            (0.48, 0.08, 0.30, 0.84, 0.750, 1.32),
            (0.04, 0.72, 0.54, 0.32, 0.775, 1.24),
            (0.16, 0.04, 0.48, 0.88, 0.800, 1.36),
            (0.72, 0.42, 0.08, 0.28, 0.825, 1.32),
            (0.04, 0.56, 0.68, 0.78, 0.850, 1.28),
            (0.62, 0.06, 0.26, 0.82, 0.875, 1.34),
            (0.06, 0.18, 0.72, 0.56, 0.900, 1.30),
            (0.36, 0.04, 0.16, 0.86, 0.925, 1.26),
            (0.68, 0.64, 0.06, 0.36, 0.950, 1.34),
            (0.18, 0.86, 0.70, 0.18, 0.975, 1.38),
        )

        edge_bite = np.zeros_like(sd_blade, dtype=np.float32)
        blade_scar = np.zeros_like(sd_blade, dtype=np.float32)
        active_slashes = []
        impact_sparks = []
        if dismantle_fade > 0.01:
            for c_idx, (ax, ay, bx, by, off, w_sc) in enumerate(cuts):
                if dismantle_stride > 1:
                    if (c_idx % dismantle_stride) != 0:
                        continue
                else:
                    if dismantle_fade < 0.75 and (c_idx % 2) != 0:
                        continue
                    if dismantle_fade < 0.40 and (c_idx % 4) != 0:
                        continue
                # Faster 12-cycle/10s (0.83s wave) frenzy — exact integer multiple for 100% seamless loop!
                u = (phase * 12.0 + off) % 1.0
                if u >= 0.40:
                    continue
                d_full = sd_segment(x, y, ax, ay, bx, by)
                scar_env = (math.sin(min(1.0, u / 0.40) * math.pi) ** 1.3) * dismantle_fade
                blade_scar = np.maximum(blade_scar, (1.0 - smoothstep(0.002, 0.013, d_full)) * scar_env)
                if u >= 0.32:
                    continue
                p = u / 0.32
                t0 = max(0.0, (p - 0.34) / 0.66) ** 1.22
                t1 = min(1.0, p / 0.25) ** 0.66
                if t1 <= t0 + 0.02:
                    continue
                sx = ax + (bx - ax) * t0
                sy = ay + (by - ay) * t0
                ex = ax + (bx - ax) * t1
                ey = ay + (by - ay) * t1

                vx, vy = ex - sx, ey - sy
                slen = math.hypot(vx, vy) + 1e-6
                ux_s, uy_s = vx / slen, vy / slen
                nx_s, ny_s = -uy_s, ux_s
                proj = (x - sx) * ux_s + (y - sy) * uy_s
                t_loc = np.clip(proj / slen, 0.0, 1.0)
                perp = (x - sx) * nx_s + (y - sy) * ny_s
                end_d = np.maximum(0.0, np.maximum(-proj, proj - slen))
                d_cut = np.sqrt(perp * perp + end_d * end_d)

                taper = np.clip(np.clip(np.sin(t_loc * math.pi), 0.0, 1.0) ** 0.62, 0.04, 1.0)
                env = (math.sin(p * math.pi) ** 0.50) * border_fade * dismantle_fade
                active_slashes.append((d_cut, taper, env, w_sc))
                # Deeper jagged edge-bites chewing viciously into the blade steel!
                edge_bite = np.maximum(edge_bite, (1.0 - smoothstep(0.005, 0.019, d_cut)) * env * (sd_blade > -0.042))
                if 0.05 <= p <= 0.38:
                    sp_env = (math.sin(((p - 0.05) / 0.33) * math.pi) ** 0.70) * dismantle_fade
                    impact_sparks.append((ex, ey, sp_env * w_sc))

        # Build the complete borderless blade RGBA buffer
        blade_fill_rgb = body_rgb.copy()
        in_blade = (sd_blade < 0.004)
        if np.any(blade_scar > 0.01):
            sc_m = (blade_scar * in_blade)[..., None]
            blade_fill_rgb = np.clip(blade_fill_rgb + crimson * (sc_m * 0.90) + white_hot * ((sc_m ** 1.8) * 0.68), 0.0, 1.0)
        if ominous_silence > 0.01:
            # Deep menacing pitch-crimson darkening during the 0.5s dead-silent lull before the Cleave carnage!
            blade_fill_rgb = np.clip(blade_fill_rgb * (1.0 - 0.54 * ominous_silence), 0.0, 1.0)

        # Double Manga Impact-Frame Strobe on peak WCS bisection & peak Cleave detonation!
        if wcs_impact_strobe > 0.02:
            lum_b = 0.299 * blade_fill_rgb[..., 0] + 0.587 * blade_fill_rgb[..., 1] + 0.114 * blade_fill_rgb[..., 2]
            manga_bw = np.where(lum_b[..., None] > 0.34, white_hot, np.array([0.04, 0.00, 0.02], dtype=np.float32))
            blade_fill_rgb = np.clip(blade_fill_rgb * (1.0 - 0.88 * wcs_impact_strobe) + manga_bw * (0.88 * wcs_impact_strobe), 0.0, 1.0)
        elif clv_det_w > 0.05:
            u_det_s = max(0.0, min(1.0, (t_clv - 2.20) / 0.80))
            lum_b = 0.299 * blade_fill_rgb[..., 0] + 0.587 * blade_fill_rgb[..., 1] + 0.114 * blade_fill_rgb[..., 2]
            if 0.02 <= u_det_s < 0.24:
                # Strobe 1: Stark inverted manga black-and-white impact frame!
                st1 = math.sin(((u_det_s - 0.02) / 0.22) * math.pi) ** 0.55
                manga_bw = np.where(lum_b[..., None] > 0.30, white_hot, np.array([0.02, 0.00, 0.01], dtype=np.float32))
                blade_fill_rgb = np.clip(blade_fill_rgb * (1.0 - 0.94 * st1) + manga_bw * (0.94 * st1), 0.0, 1.0)
            elif 0.24 <= u_det_s < 0.48:
                # Strobe 2: Scorched blood-crimson & obsidian shock-frame!
                st2 = math.sin(((u_det_s - 0.24) / 0.24) * math.pi) ** 0.65
                manga_red = np.where(lum_b[..., None] > 0.28, crimson, np.array([0.03, 0.00, 0.01], dtype=np.float32))
                blade_fill_rgb = np.clip(blade_fill_rgb * (1.0 - 0.84 * st2) + manga_red * (0.84 * st2), 0.0, 1.0)

        blade_buf = np.zeros_like(canvas)
        blade_buf = alpha_over(blade_buf, obsidian, cursed_outer * 0.92)
        blade_buf = additive_glow(blade_buf, crimson * 0.88 + blood_dark * 0.12, cursed_inner * 0.82)
        # Double-contrast katana silhouette (Crimson Katana): solid obsidian outer edge + moody Sukuna-toned bevel rim & body
        edge_ink = (1.0 - smoothstep(0.008, 0.021, sd_blade)) * (1.0 - edge_bite * 0.55) * 0.96
        blade_buf = alpha_over(blade_buf, obsidian, edge_ink)
        blade_vis_rgb = np.clip(blade_fill_rgb * 1.08 + c_outline * 0.14, 0.0, 1.0)
        blade_buf = alpha_over(blade_buf, blade_vis_rgb, body_alpha * (1.0 - edge_bite * 0.68) * 0.99)
        rim_dism = (1.0 - smoothstep(0.002, 0.0105, np.abs(sd_blade + 0.002))) * (1.0 - edge_bite * 0.45) * border_fade
        rim_col = np.clip(c_b1 * 0.68 + c_b2 * 0.32, 0.0, 1.0)
        blade_buf = alpha_over(blade_buf, rim_col, rim_dism * 0.88)
        blade_buf = additive_glow(blade_buf, rim_col, rim_dism * 0.48)

        # Cut Plane 1 (90-deg perpendicular waist cleave for Act 1 WCS!)
        w_ax, w_ay = 0.02, 0.58
        w_bx, w_by = 0.68, 0.24
        w_vx, w_vy = w_bx - w_ax, w_by - w_ay
        w_len = math.hypot(w_vx, w_vy) + 1e-6
        w_ux, w_uy = w_vx / w_len, w_vy / w_len
        w_nx, w_ny = -w_uy, w_ux
        cut_cx, cut_cy = 0.30, 0.435
        s_plane = (x - cut_cx) * w_nx + (y - cut_cy) * w_ny

        # Act 2: 22 SAVAGE, FULL-CANVAS, ASYMMETRIC SUKUNA CLEAVES (8 colossal monochrome majors + 14 crimson rips!)
        # (ax, ay, bx, by, stagger_start, width_scale, is_major)
        feral_cleaves = (
            (0.01, 0.12, 0.82, 0.60, 0.000, 1.62, True),   # 1: Opening savage full-canvas diagonal rip
            (0.78, 0.04, 0.06, 0.86, 0.110, 1.56, True),   # 2: Brutal full-canvas counter-cleave
            (0.01, 0.48, 0.76, 0.32, 0.205, 1.06, False),  # 3: Whipping horizontal tear
            (0.38, 0.02, 0.18, 0.92, 0.290, 1.38, True),   # 4: Near-vertical spine bisect (MAJOR!)
            (0.04, 0.86, 0.84, 0.34, 0.370, 1.54, True),   # 5: Massive lower-wing gouge
            (0.66, 0.12, 0.01, 0.38, 0.440, 1.04, False),  # 6: High spearhead snap
            (0.12, 0.02, 0.68, 0.94, 0.500, 1.24, False),  # 7: Diagonal tail cleave
            (0.02, 0.66, 0.66, 0.80, 0.555, 1.02, False),  # 8: Low barb snap
            (0.76, 0.22, 0.18, 0.76, 0.605, 1.18, False),  # 9: Tight cross-bite
            (0.02, 0.26, 0.80, 0.72, 0.650, 1.52, True),   # 10: Heavy diagonal overdrive cut
            (0.54, 0.02, 0.01, 0.60, 0.690, 1.08, False),  # 11: Rapid upper-left slice
            (0.18, 0.94, 0.80, 0.14, 0.725, 1.36, True),   # 12: Long tail-to-wing whip (MAJOR!)
            (0.01, 0.06, 0.50, 0.86, 0.755, 1.06, False),  # 13: Steep left-edge shred
            (0.82, 0.52, 0.04, 0.20, 0.784, 1.48, True),   # 14: Savage horizontal-angled rip
            (0.28, 0.08, 0.70, 0.92, 0.808, 1.06, False),  # 15: Rapid spine-to-tail burst
            (0.01, 0.62, 0.78, 0.10, 0.832, 1.16, False),  # 16: High-speed upper whip
            (0.58, 0.90, 0.04, 0.22, 0.852, 1.14, False),  # 17: Reverse diagonal maul
            (0.02, 0.36, 0.82, 0.46, 0.872, 1.10, False),  # 18: Razor waist-shred
            (0.42, 0.02, 0.56, 0.90, 0.890, 1.06, False),  # 19: Steep right-wing bisect
            (0.80, 0.72, 0.08, 0.04, 0.906, 1.54, True),   # 20: Colossal final cross-rip
            (0.06, 0.78, 0.74, 0.24, 0.920, 1.14, False),  # 21: Blistering pre-detonation slash
            (0.68, 0.14, 0.02, 0.72, 0.934, 1.18, False),  # 22: Final crescendo snap into detonation!
        )

        # LIVE PHYSICAL BLADE CARVING during 22-Cleave buildup: every landed Cleave gouges a dark void fissure + molten edge!
        if clv_t >= 0.0 and clv_det_w < 0.05:
            d_carve = np.full_like(sd_blade, 1e9)
            for fax, fay, fbx, fby, st, w_sc, is_maj in feral_cleaves:
                if clv_t >= st:
                    lp_c = min(1.0, (clv_t - st) / 0.095)
                    d_carve = np.minimum(d_carve, sd_segment(x, y, fax, fay, fax + (fbx - fax) * lp_c, fay + (fby - fay) * lp_c))
            in_b = (sd_blade < 0.004)
            # Deep dark gouge notches carved directly into blade_buf + blazing white-hot molten wound rims!
            g_void = (1.0 - smoothstep(0.003, 0.014, d_carve)) * in_b
            g_rim = (1.0 - smoothstep(0.008, 0.024, d_carve)) * in_b
            blade_buf[..., 3] *= (1.0 - g_void * 0.52)
            blade_buf = alpha_over(blade_buf, obsidian, g_void * 0.88)
            blade_buf = additive_glow(blade_buf, crimson, g_rim * 0.96)
            blade_buf = additive_glow(blade_buf, white_hot, (1.0 - smoothstep(0.002, 0.009, d_carve)) * in_b * 1.0)

        # Per-hit violent blade recoil jolt during the 22-Cleave buildup + rapid shudder during detonation!
        clv_shake_x = 0.0
        clv_shake_y = 0.0
        if clv_t >= 0.0 and clv_det_w < 0.05:
            for c_i, (fax, fay, fbx, fby, st, w_sc, is_maj) in enumerate(feral_cleaves):
                age_c = clv_t - st
                if 0.0 <= age_c < 0.085:
                    jolt = math.sin((age_c / 0.085) * math.pi) * (0.024 if is_maj else 0.012)
                    ang_j = math.atan2(fby - fay, fbx - fax)
                    clv_shake_x += math.cos(ang_j) * jolt
                    clv_shake_y += math.sin(ang_j) * jolt
            clv_shake_x = max(-0.028, min(0.028, clv_shake_x))
            clv_shake_y = max(-0.028, min(0.028, clv_shake_y))
        elif clv_det_w > 0.05:
            shk_amp = 0.022 * (clv_det_w ** 1.15)
            clv_shake_x = shk_amp * math.sin(t_clv * 105.0)
            clv_shake_y = shk_amp * math.cos(t_clv * 128.0)

        # Compute 4-Shard Explosive Physical Shred factor during the 22-Cleave Detonation (6.37s -> 7.17s)!
        clv_shred_t = 0.0
        if 2.20 <= t_clv < 3.00:
            u_sh = (t_clv - 2.20) / 0.80
            if u_sh < 0.22:
                clv_shred_t = 1.18 * (1.0 - (1.0 - u_sh / 0.22) ** 3.0)
            elif u_sh < 0.72:
                clv_shred_t = 1.12 - 0.08 * ((u_sh - 0.22) / 0.50) + 0.07 * math.sin(u_sh * 52.0)
            else:
                clv_shred_t = 1.04 * ((1.0 - (u_sh - 0.72) / 0.28) ** 2.4)

        if clv_scar_w > 0.01:
            d_feral = np.full_like(sd_blade, 1e9)
            for fax, fay, fbx, fby, _st, _ws, _maj in feral_cleaves:
                d_feral = np.minimum(d_feral, sd_segment(x, y, fax, fay, fbx, fby))
            g_blk = (1.0 - smoothstep(0.006, 0.020, d_feral)) * (sd_blade < 0.004) * clv_scar_w
            g_m = (1.0 - smoothstep(0.003, 0.017, d_feral)) * (sd_blade < 0.004) * clv_scar_w
            g_hot = (1.0 - smoothstep(0.001, 0.007, d_feral)) * (sd_blade < 0.004) * clv_scar_w
            blade_buf = alpha_over(blade_buf, obsidian, g_blk * 0.65)
            blade_buf = additive_glow(blade_buf, crimson, g_m * 1.0)
            blade_buf = additive_glow(blade_buf, white_hot, g_hot * 1.0)

        if split_t > 0.002:
            # --- ACT 1: ULTRA-VIOLENT 2-HALF PHYSICAL BISECTION ---
            top_shk_x = 0.009 * math.sin(t_wcs * 110.0) * slash_w
            top_shk_y = 0.009 * math.cos(t_wcs * 130.0) * slash_w
            if abs(top_shk_x) > 1e-4 or abs(top_shk_y) > 1e-4:
                top_src_buf = _sample_buf_bilinear(blade_buf, x, y, top_shk_x, top_shk_y)
                s_top = ((x - top_shk_x) - cut_cx) * w_nx + ((y - top_shk_y) - cut_cy) * w_ny
            else:
                top_src_buf = blade_buf
                s_top = s_plane
            top_mask = (1.0 - smoothstep(-0.005, 0.003, s_top)) * border_fade
            top_a = top_src_buf[..., 3] * top_mask
            top_rgb = top_src_buf[..., :3].copy()
            top_cut_rim = (1.0 - smoothstep(0.004, 0.040, np.abs(s_top))) * (top_a > 0.05) * min(1.0, split_t)
            top_rgb = np.clip(top_rgb + crimson * (top_cut_rim[..., None] * 1.0) + white_hot * ((top_cut_rim ** 1.25)[..., None] * 1.0), 0.0, 1.0)

            bot_jolt_x = 0.012 * math.cos(t_wcs * 95.0) * slash_w
            bot_jolt_y = 0.012 * math.sin(t_wcs * 115.0) * slash_w
            shift_x = (w_nx * 0.140 + w_ux * 0.132) * split_t + bot_jolt_x
            shift_y = (w_ny * 0.140 + w_uy * 0.132) * split_t + bot_jolt_y
            bot_buf = _sample_buf_bilinear(blade_buf, x, y, shift_x, shift_y)
            s_src = ((x - shift_x) - cut_cx) * w_nx + ((y - shift_y) - cut_cy) * w_ny
            bot_mask = smoothstep(-0.003, 0.005, s_src) * border_fade
            bot_a = bot_buf[..., 3] * bot_mask
            bot_rgb = bot_buf[..., :3].copy()
            bot_cut_rim = (1.0 - smoothstep(0.004, 0.040, np.abs(s_src))) * (bot_a > 0.05) * min(1.0, split_t)
            bot_rgb = np.clip(bot_rgb + crimson * (bot_cut_rim[..., None] * 1.0) + white_hot * ((bot_cut_rim ** 1.25)[..., None] * 1.0), 0.0, 1.0)

            canvas = alpha_over(canvas, bot_rgb, bot_a)
            canvas = alpha_over(canvas, top_rgb, top_a)

            if 0.50 <= t_wcs <= 1.85:
                arc_env = math.sin(((t_wcs - 0.50) / 1.35) * math.pi) ** 0.55 * min(1.0, split_t) * border_fade
                for ak in range(3):
                    along_a = (ak - 1.0) * 0.115 + 0.03 * math.sin(t_wcs * 18.0 + ak * 2.1)
                    ax0 = cut_cx + w_ux * along_a
                    ay0 = cut_cy + w_uy * along_a
                    bx0 = ax0 + shift_x * 0.92
                    by0 = ay0 + shift_y * 0.92
                    mx0 = 0.5 * (ax0 + bx0) + w_ux * (0.042 * math.sin(t_wcs * 36.0 + ak * 2.4))
                    my0 = 0.5 * (ay0 + by0) + w_uy * (0.042 * math.sin(t_wcs * 36.0 + ak * 2.4))
                    da = np.minimum(sd_segment(x, y, ax0, ay0, mx0, my0), sd_segment(x, y, mx0, my0, bx0, by0))
                    canvas = alpha_over(canvas, obsidian, (1.0 - smoothstep(0.006, 0.015, da)) * arc_env * 0.92)
                    canvas = additive_glow(canvas, crimson, (1.0 - smoothstep(0.003, 0.010, da)) * arc_env * 0.98)
                    canvas = additive_glow(canvas, white_hot, (1.0 - smoothstep(0.001, 0.005, da)) * arc_env * 1.0)

            if 0.40 <= t_wcs <= 1.85:
                for sk in range(12):
                    u_sp = ((t_wcs - 0.40) * 1.75 + sk / 12.0) % 1.0
                    sfade = (math.sin(u_sp * math.pi) ** 0.70) * min(1.0, split_t) * border_fade
                    along_s = (sk - 5.5) * 0.052 + (0.075 if sk % 2 == 0 else -0.075) * u_sp
                    out_s = (0.012 + 0.125 * u_sp) * split_t
                    sx0 = cut_cx + w_ux * along_s + w_nx * out_s
                    sy0 = cut_cy + w_uy * along_s + w_ny * out_s
                    slen_sp = 0.052 if sk % 3 == 0 else 0.036
                    sx1 = sx0 + w_ux * (slen_sp if sk % 2 == 0 else -slen_sp) + w_nx * (0.018 * u_sp)
                    sy1 = sy0 + w_uy * (slen_sp if sk % 2 == 0 else -slen_sp) + w_ny * (0.018 * u_sp)
                    dsp = sd_segment(x, y, sx0, sy0, sx1, sy1)
                    canvas = alpha_over(canvas, obsidian, (1.0 - smoothstep(0.006, 0.014, dsp)) * sfade * 0.92)
                    canvas = additive_glow(canvas, crimson, (1.0 - smoothstep(0.002, 0.009, dsp)) * sfade * 1.0)
                    canvas = additive_glow(canvas, white_hot, (1.0 - smoothstep(0.001, 0.004, dsp)) * sfade * 1.0)
        elif clv_shred_t > 0.02:
            # --- ACT 2 DETONATION: PHYSICAL 4-SHARD ASYMMETRIC EXPLOSIVE BLADE SHRED! ---
            # 2 savage asymmetric slash planes crossing at (0.34, 0.48) tear the blade into 4 violent exploding wedges!
            p1_nx, p1_ny = -0.514, 0.858   # Normal to Cleave #1 diagonal
            p2_nx, p2_ny = 0.743, 0.669    # Normal to Cleave #2 counter-diagonal
            scx, scy = 0.34, 0.48
            # (sign1, sign2, blast_dx, blast_dy) — Shard 0 (pointer tip) stays anchored w/ violent tremor!
            shards = (
                (-1.0, -1.0, clv_shake_x * 0.65, clv_shake_y * 0.65),
                (-1.0, +1.0, +0.095 * clv_shred_t + clv_shake_x, -0.050 * clv_shred_t + clv_shake_y),
                (+1.0, -1.0, -0.068 * clv_shred_t - clv_shake_x, +0.090 * clv_shred_t + clv_shake_y),
                (+1.0, +1.0, +0.088 * clv_shred_t + clv_shake_x, +0.105 * clv_shred_t - clv_shake_y),
            )
            for sgn1, sgn2, dx_sh, dy_sh in reversed(shards):
                sh_buf = _sample_buf_bilinear(blade_buf, x, y, dx_sh, dy_sh)
                sx_q = (x - dx_sh) - scx
                sy_q = (y - dy_sh) - scy
                s1_q = sx_q * p1_nx + sy_q * p1_ny
                s2_q = sx_q * p2_nx + sy_q * p2_ny
                m1 = smoothstep(-0.004, 0.004, s1_q * sgn1)
                m2 = smoothstep(-0.004, 0.004, s2_q * sgn2)
                sh_a = sh_buf[..., 3] * m1 * m2 * border_fade
                sh_rgb = sh_buf[..., :3].copy()
                # Incandescent white-hot + crimson severed molten rims on every shattered wedge!
                d_edge = np.minimum(np.abs(s1_q), np.abs(s2_q))
                sh_rim = (1.0 - smoothstep(0.003, 0.036, d_edge)) * (sh_a > 0.05) * min(1.0, clv_shred_t)
                sh_rgb = np.clip(sh_rgb + crimson * (sh_rim[..., None] * 1.0) + white_hot * ((sh_rim ** 1.2)[..., None] * 1.0), 0.0, 1.0)
                canvas = alpha_over(canvas, sh_rgb, sh_a)
        elif abs(clv_shake_x) > 1e-4 or abs(clv_shake_y) > 1e-4:
            shk_buf = _sample_buf_bilinear(blade_buf, x, y, clv_shake_x, clv_shake_y)
            canvas = alpha_over(canvas, shk_buf[..., :3], shk_buf[..., 3] * border_fade)
        else:
            canvas = alpha_over(canvas, blade_buf[..., :3], blade_buf[..., 3])

        # 2) Render ALL active non-stop 40-cut Malevolent Shrine Dismantle slashes (sleek & razor-sharp so Cleaves tower above!)
        gap_clear = 1.0
        if split_t > 0.25:
            in_chasm = smoothstep(-0.004, 0.014, s_plane) * (1.0 - smoothstep(0.130 * split_t - 0.014, 0.130 * split_t + 0.006, s_plane))
            gap_clear = 1.0 - 0.88 * in_chasm

        for d_cut, taper, env, w_sc in active_slashes:
            e_dim = env * noise_dim * gap_clear
            e_ink = np.minimum(1.0, e_dim * 1.15)
            w_ink = 0.024 * w_sc * taper
            w_red = 0.0145 * w_sc * taper
            w_hot = 0.0068 * w_sc * taper
            m_ink = (1.0 - smoothstep(w_ink * 0.45, w_ink, d_cut)) * e_ink
            m_red = (1.0 - smoothstep(w_red * 0.30, w_red, d_cut)) * e_dim
            m_hot = (1.0 - smoothstep(w_hot * 0.25, w_hot, d_cut)) * e_dim
            canvas = alpha_over(canvas, obsidian, m_ink * 0.99)
            canvas = alpha_over(canvas, crimson, m_red * 0.99)
            canvas = additive_glow(canvas, crimson, m_red * 0.16)
            canvas = alpha_over(canvas, white_hot, m_hot * 0.90)
            canvas = additive_glow(canvas, white_hot, m_hot * 0.34)

        for ix_s, iy_s, sp_e in impact_sparks[:7]:
            ddx, ddy = x - ix_s, y - iy_s
            dc = np.sqrt(ddx * ddx + ddy * ddy)
            cross = np.minimum(np.abs(ddy) + np.abs(ddx) * 0.20, np.abs(ddx) + np.abs(ddy) * 0.20)
            sp_d = sp_e * noise_dim
            star = (1.0 - smoothstep(0.002, 0.011, cross)) * (1.0 - smoothstep(0.022, 0.066, dc)) * sp_d * border_fade
            canvas = alpha_over(canvas, obsidian, (1.0 - smoothstep(0.005, 0.017, cross)) * (1.0 - smoothstep(0.026, 0.070, dc)) * sp_d * 0.72 * border_fade)
            canvas = additive_glow(canvas, crimson, star * 0.96)
            canvas = additive_glow(canvas, white_hot, (1.0 - smoothstep(0.001, 0.005, cross)) * (1.0 - smoothstep(0.016, 0.048, dc)) * sp_d * 1.0 * border_fade)

        # Helper to draw a stark monochrome manga impact slash along any cut plane
        def _draw_monochrome_wcs(ccx, ccy, ux_c, uy_c, nx_c, ny_c, half_len, sw, width_mul=1.0):
            nonlocal canvas
            g_ax = ccx - ux_c * half_len
            g_ay = ccy - uy_c * half_len
            g_len = half_len * 2.0
            proj_w = (x - g_ax) * ux_c + (y - g_ay) * uy_c
            t_w = np.clip(proj_w / g_len, 0.0, 1.0)
            perp_w = (x - g_ax) * nx_c + (y - g_ay) * ny_c
            end_w = np.maximum(0.0, np.maximum(-proj_w, proj_w - g_len))
            dw = np.sqrt(perp_w * perp_w + end_w * end_w)
            taper_w = np.clip(np.sin(t_w * math.pi), 0.0, 1.0) ** 0.95
            w_ink = ((0.128 * sw + 0.014) * taper_w + 0.005) * width_mul
            w_wh = ((0.082 * sw + 0.007) * taper_w + 0.002) * width_mul
            w_blk = (0.044 * sw * taper_w) * width_mul
            canvas = alpha_over(canvas, obsidian, (1.0 - smoothstep(w_ink * 0.50, w_ink + 0.018, dw)) * sw * 0.99 * border_fade)
            canvas = alpha_over(canvas, white_hot, (1.0 - smoothstep(w_wh * 0.34, w_wh, dw)) * sw * 1.0 * border_fade)
            canvas = alpha_over(canvas, obsidian, (1.0 - smoothstep(w_blk * 0.32, w_blk + 0.002, dw)) * sw * 1.0 * border_fade)

        # 3) ACT 1: ULTRA-VIOLENT WCS REALITY-TEAR PRE-CUT & CATACLYSMIC DETONATION!
        if pre_cut_w > 0.01:
            p_ax = cut_cx - w_ux * 0.52
            p_ay = cut_cy - w_uy * 0.52
            p_bx = cut_cx + w_ux * 0.60
            p_by = cut_cy + w_uy * 0.60
            dw_pre = sd_segment(x, y, p_ax, p_ay, p_bx, p_by)
            canvas = alpha_over(canvas, obsidian, (1.0 - smoothstep(0.014, 0.032, dw_pre)) * pre_cut_w * 0.99 * border_fade)
            canvas = additive_glow(canvas, crimson, (1.0 - smoothstep(0.006, 0.022, dw_pre)) * pre_cut_w * 0.96 * border_fade)
            canvas = additive_glow(canvas, white_hot, (1.0 - smoothstep(0.002, 0.012, dw_pre)) * pre_cut_w * 1.0 * border_fade)
            g_u = t_wcs / 0.30
            gx = p_ax + (p_bx - p_ax) * g_u
            gy = p_ay + (p_by - p_ay) * g_u
            dg = np.sqrt((x - gx) ** 2 + (y - gy) ** 2)
            cr_g = np.minimum(np.abs((x - gx) * w_nx + (y - gy) * w_ny) + np.abs((x - gx) * w_ux + (y - gy) * w_uy) * 0.14,
                              np.abs((x - gx) * w_ux + (y - gy) * w_uy) + np.abs((x - gx) * w_nx + (y - gy) * w_ny) * 0.18)
            canvas = additive_glow(canvas, white_hot, (1.0 - smoothstep(0.003, 0.016, cr_g)) * (1.0 - smoothstep(0.04, 0.15, dg)) * pre_cut_w * 1.0 * border_fade)
            canvas = additive_glow(canvas, white_hot, (1.0 - smoothstep(0.008, 0.088, dg)) * pre_cut_w * 1.0 * border_fade)

        if slash_w > 0.01:
            gap_cx = cut_cx + w_nx * (0.068 * split_t) + w_ux * (0.052 * split_t)
            gap_cy = cut_cy + w_ny * (0.068 * split_t) + w_uy * (0.052 * split_t)
            for off_n, w_m in ((-0.075, 0.42), (0.078, 0.40)):
                _draw_monochrome_wcs(
                    gap_cx + w_nx * off_n,
                    gap_cy + w_ny * off_n,
                    w_ux, w_uy, w_nx, w_ny,
                    w_len * 0.72, slash_w * 0.88, w_m,
                )
            dw_bg = sd_segment(x, y, gap_cx - w_ux * 0.56, gap_cy - w_uy * 0.56, gap_cx + w_ux * 0.56, gap_cy + w_uy * 0.56)
            canvas = additive_glow(canvas, crimson, (1.0 - smoothstep(0.020, 0.155 * slash_w + 0.025, dw_bg)) * slash_w * 0.88 * border_fade)
            _draw_monochrome_wcs(gap_cx, gap_cy, w_ux, w_uy, w_nx, w_ny, w_len * 0.88, slash_w, 1.12)

            if t_wcs < 0.85:
                f_burst = (1.0 - (t_wcs - 0.30) / 0.55) ** 0.78
                d_cb = np.sqrt((x - gap_cx) ** 2 + (y - gap_cy) ** 2)
                dx_c, dy_c = x - gap_cx, y - gap_cy
                fl_along = np.abs(dx_c * w_nx + dy_c * w_ny) + np.abs(dx_c * w_ux + dy_c * w_uy) * 0.10
                fl_perp = np.abs(dx_c * w_ux + dy_c * w_uy) + np.abs(dx_c * w_nx + dy_c * w_ny) * 0.14
                fl_diag = np.abs(dx_c * 0.707 + dy_c * 0.707) + np.abs(dx_c * 0.707 - dy_c * 0.707) * 0.22
                fl_star = np.minimum(np.minimum(fl_along, fl_perp), fl_diag)
                canvas = alpha_over(canvas, obsidian, (1.0 - smoothstep(0.018, 0.048, fl_star)) * (1.0 - smoothstep(0.18, 0.44, d_cb)) * f_burst * 0.95 * border_fade)
                canvas = additive_glow(canvas, crimson, (1.0 - smoothstep(0.010, 0.036, fl_star)) * (1.0 - smoothstep(0.16, 0.44, d_cb)) * f_burst * 0.92 * border_fade)
                canvas = additive_glow(canvas, white_hot, (1.0 - smoothstep(0.004, 0.024, fl_star)) * (1.0 - smoothstep(0.14, 0.42, d_cb)) * f_burst * 1.0 * border_fade)
                canvas = additive_glow(canvas, white_hot, (1.0 - smoothstep(0.010, 0.135, d_cb)) * f_burst * 1.0 * border_fade)

        if seal_flash > 0.01:
            dw_s = sd_segment(x, y, w_ax, w_ay, w_bx, w_by)
            canvas = alpha_over(canvas, obsidian, (1.0 - smoothstep(0.012, 0.032, dw_s)) * seal_flash * 0.85 * border_fade)
            canvas = additive_glow(canvas, crimson, (1.0 - smoothstep(0.005, 0.030, dw_s)) * seal_flash * 1.0 * border_fade)
            canvas = additive_glow(canvas, white_hot, (1.0 - smoothstep(0.001, 0.013, dw_s)) * seal_flash * 1.0 * border_fade)
            d_sc = np.sqrt((x - cut_cx) ** 2 + (y - cut_cy) ** 2)
            canvas = additive_glow(canvas, white_hot, (1.0 - smoothstep(0.005, 0.080, d_sc)) * seal_flash * 1.0 * border_fade)

        # 4) ACT 2: SAVAGE 22-CLEAVE RAPID-FIRE CARVING -> 4-SHARD CATACLYSMIC MONOCHROME DETONATION!
        def _draw_feral_cleave(fax, fay, fbx, fby, draw_p, w_sc, is_det, is_major, env_c):
            nonlocal canvas
            if env_c < 0.02 or draw_p <= 0.02:
                return
            vx_c, vy_c = fbx - fax, fby - fay
            L_c = math.hypot(vx_c, vy_c) + 1e-6
            ux_c, uy_c = vx_c / L_c, vy_c / L_c
            nx_c, ny_c = -uy_c, ux_c
            cur_len = max(1e-4, L_c * draw_p)
            proj_c = (x - fax) * ux_c + (y - fay) * uy_c
            t_loc_c = np.clip(proj_c / cur_len, 0.0, 1.0)
            perp_c = (x - fax) * nx_c + (y - fay) * ny_c
            end_c = np.maximum(0.0, np.maximum(-proj_c, proj_c - cur_len))
            dc = np.sqrt(perp_c * perp_c + end_c * end_c)
            taper_c = np.clip(np.sin(t_loc_c * math.pi), 0.0, 1.0) ** 0.84
            if is_det:
                w_o = (0.062 * env_c * w_sc + 0.006) * taper_c + 0.002
                w_w = (0.038 * env_c * w_sc + 0.003) * taper_c + 0.001
                w_k = (0.020 * env_c * w_sc) * taper_c
                canvas = alpha_over(canvas, obsidian, (1.0 - smoothstep(w_o * 0.50, w_o + 0.014, dc)) * env_c * 0.99 * border_fade)
                if is_major:
                    canvas = additive_glow(canvas, crimson, (1.0 - smoothstep(w_o * 0.45, w_o + 0.024, dc)) * env_c * 0.72 * border_fade)
                    canvas = alpha_over(canvas, white_hot, (1.0 - smoothstep(w_w * 0.34, w_w, dc)) * env_c * 1.0 * border_fade)
                    canvas = alpha_over(canvas, obsidian, (1.0 - smoothstep(w_k * 0.32, w_k + 0.001, dc)) * env_c * 0.99 * border_fade)
                else:
                    canvas = additive_glow(canvas, crimson, (1.0 - smoothstep(w_o * 0.24, w_o + 0.006, dc)) * env_c * 1.0 * border_fade)
                    canvas = additive_glow(canvas, white_hot, (1.0 - smoothstep(w_w * 0.20, w_w * 0.80, dc)) * env_c * 1.0 * border_fade)
            else:
                if is_major:
                    # Major buildup Cleaves rip in STARK MONOCHROME BLACK-AND-WHITE (unmistakably heavier than Dismantle!)
                    w_o = (0.036 * w_sc) * taper_c + 0.003
                    w_w = (0.020 * w_sc) * taper_c + 0.002
                    w_k = (0.009 * w_sc) * taper_c
                    canvas = alpha_over(canvas, obsidian, (1.0 - smoothstep(w_o * 0.48, w_o + 0.009, dc)) * env_c * 0.99 * border_fade)
                    canvas = additive_glow(canvas, crimson, (1.0 - smoothstep(w_o * 0.40, w_o + 0.016, dc)) * env_c * 0.85 * border_fade)
                    canvas = alpha_over(canvas, white_hot, (1.0 - smoothstep(w_w * 0.34, w_w, dc)) * env_c * 1.0 * border_fade)
                    canvas = alpha_over(canvas, obsidian, (1.0 - smoothstep(w_k * 0.30, w_k + 0.001, dc)) * env_c * 0.98 * border_fade)
                else:
                    w_o = (0.028 * w_sc) * taper_c + 0.002
                    w_r = (0.017 * w_sc) * taper_c + 0.001
                    w_w = (0.0085 * w_sc) * taper_c + 0.001
                    canvas = alpha_over(canvas, obsidian, (1.0 - smoothstep(w_o * 0.46, w_o + 0.008, dc)) * env_c * 0.98 * border_fade)
                    canvas = alpha_over(canvas, crimson, (1.0 - smoothstep(w_r * 0.28, w_r, dc)) * env_c * 1.0 * border_fade)
                    canvas = additive_glow(canvas, white_hot, (1.0 - smoothstep(w_w * 0.22, w_w, dc)) * env_c * 1.0 * border_fade)

        # Stage A: After the 0.5s dead silence, 22 savage Cleaves carve the jolting blade alongside 10 Dismantles!
        if clv_t >= 0.0 and clv_det_w < 0.05:
            env_cb = 1.0 if t_clv < 2.15 else max(0.0, 1.0 - (t_clv - 2.15) / 0.10)
            for fax, fay, fbx, fby, st, w_sc, is_maj in feral_cleaves:
                if clv_t < st:
                    continue
                lp = min(1.0, (clv_t - st) / 0.095)
                _draw_feral_cleave(fax, fay, fbx, fby, lp, w_sc, False, is_maj, env_cb)
                age_c = clv_t - st
                if age_c < 0.115:
                    fl_c = math.sin((age_c / 0.115) * math.pi) * env_cb
                    mx_c = fax + (fbx - fax) * lp
                    my_c = fay + (fby - fay) * lp
                    d_mc = np.sqrt((x - mx_c) ** 2 + (y - my_c) ** 2)
                    cr_m = np.minimum(np.abs(y - my_c) + np.abs(x - mx_c) * 0.18, np.abs(x - mx_c) + np.abs(y - my_c) * 0.18)
                    sc_sp = 1.35 if is_maj else 1.0
                    canvas = alpha_over(canvas, obsidian, (1.0 - smoothstep(0.005, 0.018 * sc_sp, cr_m)) * (1.0 - smoothstep(0.020, 0.088 * sc_sp, d_mc)) * fl_c * 0.80 * border_fade)
                    canvas = additive_glow(canvas, crimson, (1.0 - smoothstep(0.003, 0.014 * sc_sp, cr_m)) * (1.0 - smoothstep(0.018, 0.085 * sc_sp, d_mc)) * fl_c * 1.0 * border_fade)
                    canvas = additive_glow(canvas, white_hot, (1.0 - smoothstep(0.003, 0.064 * sc_sp, d_mc)) * fl_c * 1.0 * border_fade)

        # Stage B: CATACLYSMIC 4-SHARD 22-CLEAVE DETONATION (8 colossal monochrome rips + 14 crimson rips + 18 explosive shards!)
        if 2.20 <= t_clv < 3.00:
            if clv_det_w > 0.01:
                for fax, fay, fbx, fby, _st, w_sc, is_maj in feral_cleaves:
                    if not is_maj:
                        _draw_feral_cleave(fax, fay, fbx, fby, 1.0, w_sc * 1.00, True, False, clv_det_w)
                for fax, fay, fbx, fby, _st, w_sc, is_maj in feral_cleaves:
                    if is_maj:
                        _draw_feral_cleave(fax, fay, fbx, fby, 1.0, w_sc * 1.14, True, True, clv_det_w)

            # 18 high-velocity razor blood-crimson & white-hot shards exploding radially outward (even after slashes snap away!)
            u_exp = max(0.0, min(1.0, (t_clv - 2.20) / 0.78))
            exp_fade_s = math.sin(u_exp * math.pi) ** 0.48
            if exp_fade_s > 0.02:
                exp_fade = exp_fade_s * border_fade
                for ek in range(18):
                    ang_e = ek * (tau / 18.0) + 0.17 * (ek % 3)
                    ca_e, sa_e = math.cos(ang_e), math.sin(ang_e)
                    r0 = 0.08 + (0.33 + 0.07 * (ek % 2)) * (u_exp ** 0.65)
                    r1 = r0 + (0.115 - 0.045 * u_exp)
                    ex0, ey0 = 0.36 + ca_e * r0, 0.46 + sa_e * r0
                    ex1, ey1 = 0.36 + ca_e * r1, 0.46 + sa_e * r1
                    d_ex = sd_segment(x, y, ex0, ey0, ex1, ey1)
                    canvas = alpha_over(canvas, obsidian, (1.0 - smoothstep(0.008, 0.019, d_ex)) * exp_fade * 0.96)
                    canvas = additive_glow(canvas, crimson, (1.0 - smoothstep(0.003, 0.012, d_ex)) * exp_fade * 1.0)
                    canvas = additive_glow(canvas, white_hot, (1.0 - smoothstep(0.001, 0.0055, d_ex)) * exp_fade * 1.0)

            # 6 massive jagged anime impact cross-flashes erupting across the shattered core!
            if clv_det_w > 0.02:
                for sx_i, sy_i, sc_i in ((0.36, 0.42, 1.38), (0.28, 0.58, 1.15), (0.52, 0.44, 1.08), (0.20, 0.26, 0.98), (0.46, 0.70, 0.94), (0.42, 0.24, 0.92)):
                    ddx, ddy = x - sx_i, y - sy_i
                    dc_s = np.sqrt(ddx * ddx + ddy * ddy)
                    cr_s = np.minimum(np.abs(ddy) + np.abs(ddx) * 0.16, np.abs(ddx) + np.abs(ddy) * 0.16)
                    st_s = (1.0 - smoothstep(0.002, 0.018 * sc_i, cr_s)) * (1.0 - smoothstep(0.036 * sc_i, 0.155 * sc_i, dc_s)) * clv_det_w * border_fade
                    canvas = alpha_over(canvas, obsidian, (1.0 - smoothstep(0.007, 0.026 * sc_i, cr_s)) * (1.0 - smoothstep(0.040 * sc_i, 0.160 * sc_i, dc_s)) * clv_det_w * 0.88 * border_fade)
                    canvas = additive_glow(canvas, crimson, st_s * 1.0)
                    canvas = additive_glow(canvas, white_hot, st_s * 1.0)
                    canvas = additive_glow(canvas, white_hot, (1.0 - smoothstep(0.005, 0.056 * sc_i, dc_s)) * clv_det_w * 1.0 * border_fade)

        return canvas

    if border_style == "slashes":
        # Samurai Forged Steel & Sweeping Sword-Draws: gleaming gilded-steel rim + rapid overshooting blade-slashes!
        canvas = alpha_over(canvas, c_border_outer, (1.0 - smoothstep(0.015, 0.030, sd_blade)) * 0.99)
        canvas = alpha_over(canvas, body_rgb, body_alpha * 0.99)
        # Gleaming forged metallic rim with fast traveling katana polish glint
        sheen = 0.65 + 0.35 * (0.5 + 0.5 * np.sin(perim_u * tau * 2.0 - phase * tau * 3.0)) ** 2.0
        rim_main = 1.0 - smoothstep(0.005, 0.015, np.abs(sd_blade))
        canvas = additive_glow(canvas, np.clip(c_b1 * 0.80 + c_core * 0.20, 0.0, 1.0), rim_main * sheen * 0.98)
        # 8 snappy razor-tapered sword-cuts whipping cleanly across the blade corners & edges!
        corner_cuts = (
            (0.24, 0.06, 0.64, 0.38, 0.00),
            (0.62, 0.20, 0.30, 0.54, 0.13),
            (0.03, 0.24, 0.14, 0.72, 0.25),
            (0.30, 0.50, 0.58, 0.88, 0.38),
            (0.58, 0.56, 0.24, 0.84, 0.50),
            (0.03, 0.64, 0.34, 0.48, 0.63),
            (0.14, 0.04, 0.62, 0.30, 0.75),
            (0.56, 0.30, 0.44, 0.82, 0.88),
        )
        for ax, ay, bx, by, off in corner_cuts:
            u = (phase * 2.0 + off) % 1.0
            if u >= 0.34:
                continue
            p = u / 0.34
            t0 = max(0.0, (p - 0.38) / 0.62) ** 1.25
            t1 = min(1.0, p / 0.30) ** 0.72
            if t1 <= t0 + 0.02:
                continue
            sx, sy = ax + (bx - ax) * t0, ay + (by - ay) * t0
            ex, ey = ax + (bx - ax) * t1, ay + (by - ay) * t1
            vx, vy = ex - sx, ey - sy
            slen = math.hypot(vx, vy) + 1e-6
            ux, uy = vx / slen, vy / slen
            nx, ny = -uy, ux
            proj = (x - sx) * ux + (y - sy) * uy
            t_loc = np.clip(proj / slen, 0.0, 1.0)
            perp = (x - sx) * nx + (y - sy) * ny
            end_d = np.maximum(0.0, np.maximum(-proj, proj - slen))
            d_cut = np.sqrt(perp * perp + end_d * end_d)
            taper = np.clip(np.clip(np.sin(t_loc * math.pi), 0.0, 1.0) ** 0.65, 0.05, 1.0)
            env = (math.sin(p * math.pi) ** 0.60) * border_fade
            canvas = alpha_over(canvas, obsidian, (1.0 - smoothstep(0.008 * taper, 0.020 * taper, d_cut)) * env * 0.90)
            canvas = additive_glow(canvas, c_b2, (1.0 - smoothstep(0.004 * taper, 0.014 * taper, d_cut)) * env * 0.98)
            canvas = additive_glow(canvas, c_core, (1.0 - smoothstep(0.002 * taper, 0.007 * taper, d_cut)) * env * 0.98)
        return canvas

    if border_style == "lightning":
        # Live High-Voltage Tesla Storm: 100% seamless crackling triangular bolts + snapping discharge forks + surge pulse!
        # Strict integer harmonics of phase -> blazing high-voltage motion with ZERO frame-59->0 seam!
        tri1 = np.abs(np.mod(perim_u * 14.0 + phase * 6.0, 1.0) - 0.5) * 2.0
        tri2 = np.abs(np.mod(perim_u * 27.0 - phase * 9.0, 1.0) - 0.5) * 2.0
        jag1 = (0.008 + 0.038 * np.abs(tri1 * 0.70 + tri2 * 0.30 - 0.14)) * tip_guard
        jag2 = (0.012 + 0.046 * np.abs(np.mod(perim_u * 19.0 - phase * 8.0, 1.0) - 0.5) * 2.0) * tip_guard
        sd_b1 = np.abs(sd_blade - jag1)
        sd_b2 = np.abs(sd_blade - jag2)
        d_any = np.minimum(sd_b1, sd_b2)
        # Surge pulse racing rapidly from tail to tip along the electric rim
        surge = 0.60 + 0.40 * (0.5 + 0.5 * np.sin(perim_u * tau * 3.0 - phase * tau * 4.0)) ** 2.0
        # High-contrast dark electric backing
        canvas = alpha_over(canvas, c_border_outer, (1.0 - smoothstep(0.013, 0.028, sd_blade)) * 0.97)
        canvas = alpha_over(canvas, obsidian, (1.0 - smoothstep(0.008, 0.020, d_any)) * 0.90 * border_fade)
        canvas = alpha_over(canvas, body_rgb, body_alpha * 0.99)
        canvas = additive_glow(canvas, c_b1, (1.0 - smoothstep(0.004, 0.013, np.abs(sd_blade))) * surge * 0.88)
        canvas = additive_glow(canvas, c_b1, (1.0 - smoothstep(0.003, 0.012, sd_b1)) * 0.99 * border_fade)
        canvas = additive_glow(canvas, c_b2, (1.0 - smoothstep(0.003, 0.011, sd_b2)) * 0.96 * border_fade)
        canvas = additive_glow(canvas, c_core, (1.0 - smoothstep(0.002, 0.006, d_any)) * 0.99 * border_fade)
        # 6 sudden jagged high-voltage discharge forks snapping off the blade corners!
        if verts is not None:
            for k in range(6):
                u_f = (phase * 3.0 + k * 0.1667) % 1.0
                if u_f >= 0.30:
                    continue
                env_f = math.sin((u_f / 0.30) * math.pi)
                bx, by, bnx, bny = _sample_poly_point(verts, (0.12 + k * 0.15) % 1.0)
                tx, ty = -bny, bnx
                mx = bx + bnx * 0.042 + tx * (0.024 if k % 2 == 0 else -0.024)
                my = by + bny * 0.042 + ty * (0.024 if k % 2 == 0 else -0.024)
                ex = mx + bnx * 0.046 + tx * (-0.018 if k % 2 == 0 else 0.018)
                ey = my + bny * 0.046 + ty * (-0.018 if k % 2 == 0 else 0.018)
                d_fk = np.minimum(sd_segment(x, y, bx, by, mx, my), sd_segment(x, y, mx, my, ex, ey))
                d_fk = np.where(sd_blade > 0.006, d_fk, 1e9)
                canvas = alpha_over(canvas, obsidian, (1.0 - smoothstep(0.008, 0.018, d_fk)) * env_f * 0.90 * border_fade)
                canvas = additive_glow(canvas, c_b2, (1.0 - smoothstep(0.003, 0.012, d_fk)) * env_f * 0.98 * border_fade)
                canvas = additive_glow(canvas, c_core, (1.0 - smoothstep(0.001, 0.006, d_fk)) * env_f * 0.99 * border_fade)
        return canvas

    if border_style == "thorns":
        # Living Cursed Briar Thorns: hooked demon-rose barbs smoothly sprouting, flexing & pulsing with dark energy!
        t_idx = np.floor(perim_u * 12.0)
        # Organic breathing growth wave traveling smoothly around the briar vine!
        grow_wave = 0.65 + 0.35 * np.sin(t_idx * 1.57 - phase * tau * 2.0)
        hook_u = np.mod(perim_u * 12.0 - np.maximum(sd_blade, 0.0) * (9.0 + 2.5 * np.sin(phase * tau * 2.0)), 1.0)
        barb = np.where(hook_u < 0.22, hook_u / 0.22, np.clip((0.56 - hook_u) / 0.34, 0.0, 1.0))
        barb = (barb ** 1.40) * 0.062 * grow_wave * tip_guard
        # Writhing thorny vine coil hugging the perimeter
        vine = (0.010 + 0.007 * np.sin(perim_u * tau * 24.0 - phase * tau * 2.0)) * tip_guard
        sd_thorn = sd_blade - np.maximum(barb, vine)
        canvas = alpha_over(canvas, obsidian, (1.0 - smoothstep(0.008, 0.023, sd_thorn)) * 0.99 * border_fade)
        thorn_fill = (1.0 - smoothstep(-0.002, 0.009, sd_thorn)) * (sd_blade > -0.004) * border_fade
        tip_t = np.clip(sd_blade / (barb + 0.010), 0.0, 1.0)[..., None]
        thorn_col = np.clip(c_b1 * (1.0 - tip_t * 0.78) + c_b2 * (tip_t * 0.78), 0.0, 1.0)
        canvas = alpha_over(canvas, thorn_col, thorn_fill * 0.98)
        canvas = alpha_over(canvas, body_rgb, body_alpha * 0.99)
        canvas = additive_glow(canvas, c_b1, (1.0 - smoothstep(0.004, 0.013, np.abs(sd_blade))) * 0.95)
        pulse_t = 0.45 + 0.55 * (0.5 + 0.5 * np.sin(perim_u * tau * 4.0 - phase * tau * 3.0)) ** 2.0
        edge_glint = (1.0 - smoothstep(0.003, 0.010, np.abs(sd_thorn))) * (barb > 0.014) * pulse_t
        canvas = additive_glow(canvas, np.clip(c_b2 * 0.45 + c_core * 0.55, 0.0, 1.0), edge_glint * 0.99)
        return canvas

    if border_style == "crystals":
        # Living Crystallizing 3D Gemstone Spires + Sweeping Prismatic Light + 6 Sparkling Diamond Tip Star-Flares!
        u_c = np.mod(perim_u * 10.0, 1.0)
        cid = np.floor(perim_u * 10.0)
        # Smooth organic crystalline breathing + alternating tall primary & companion spires
        breath = 0.82 + 0.18 * np.sin(cid * 1.9 - phase * tau * 2.0)
        h_scale = np.where(np.mod(cid, 2.0) < 0.5, 0.062, 0.040) * breath
        spire = np.clip(1.0 - np.abs(u_c - 0.5) * 2.25, 0.0, 1.0) * h_scale * tip_guard
        sd_cryst = sd_blade - spire
        canvas = alpha_over(canvas, np.clip(c_border_outer * 0.68, 0.0, 1.0), (1.0 - smoothstep(0.007, 0.022, sd_cryst)) * 0.99 * border_fade)
        # Rotating directional light catches left vs right crystal facets dramatically!
        light_sw = np.sin(perim_u * tau * 2.0 - phase * tau * 2.0)
        right_face = (u_c >= 0.5).astype(np.float32)
        face_lit = np.clip(np.where(right_face > 0.5, 0.55 + 0.45 * light_sw, 0.55 - 0.45 * light_sw), 0.15, 1.0)[..., None]
        center_ridge = (1.0 - smoothstep(0.02, 0.09, np.abs(u_c - 0.5))) * (spire > 0.010)
        sparkle = (0.5 + 0.5 * np.sin(cid * 2.5 + phase * tau * 3.0)) ** 3.0
        cryst_col = np.clip(
            (c_b1 * (1.0 - right_face[..., None] * 0.55) + c_b2 * (right_face[..., None] * 0.85 + 0.15)) * face_lit
            + c_core * (sparkle[..., None] * 0.58 + center_ridge[..., None] * 0.48),
            0.0,
            1.0,
        )
        cryst_mask = (1.0 - smoothstep(-0.002, 0.008, sd_cryst)) * (sd_blade > -0.004) * border_fade
        canvas = alpha_over(canvas, cryst_col, cryst_mask * 0.98)
        canvas = alpha_over(canvas, body_rgb, body_alpha * 0.99)
        canvas = additive_glow(canvas, np.clip(c_b1 * 0.50 + c_core * 0.50, 0.0, 1.0), (1.0 - smoothstep(0.004, 0.012, np.abs(sd_blade))) * 0.95)
        # 6 crisp 4-point diamond star-flares twinkling smoothly right off the tall crystal tips!
        if verts is not None:
            for k in range(6):
                tw = max(0.0, math.sin((phase * 2.0 + k * 0.1667) * tau)) ** 2.2
                if tw > 0.06:
                    bx, by, bnx, bny = _sample_poly_point(verts, (0.15 + k * 0.145) % 1.0)
                    fx, fy = bx + bnx * 0.054, by + bny * 0.054
                    dx_s, dy_s = x - fx, y - fy
                    d_c = np.sqrt(dx_s * dx_s + dy_s * dy_s)
                    d_cr = np.minimum(np.abs(dy_s) + np.abs(dx_s) * 0.24, np.abs(dx_s) + np.abs(dy_s) * 0.24)
                    st = np.maximum(1.0 - smoothstep(0.005, 0.014, d_c), (1.0 - smoothstep(0.003, 0.011, d_cr)) * (1.0 - smoothstep(0.016, 0.044, d_c))) * tw * border_fade
                    canvas = alpha_over(canvas, obsidian, st * 0.72)
                    canvas = additive_glow(canvas, c_b2, st * 0.90)
                    canvas = additive_glow(canvas, c_core, (st ** 1.8) * 0.99)
        return canvas

    if border_style == "runes":
        # Royal Amethyst — Sleek Imperial Gold Filigree Border: solid brushed-gold rim + liquid-gold sheen + 4 crisp royal diamond studs!
        canvas = alpha_over(canvas, np.clip(c_border_outer * 0.72, 0.0, 1.0), (1.0 - smoothstep(0.015, 0.030, sd_blade)) * 0.99)
        canvas = alpha_over(canvas, body_rgb, body_alpha * 0.99)
        # Smooth continuous brushed-gold metallic rim with warm royal luster sweep
        sheen = 0.70 + 0.30 * (0.5 + 0.5 * np.sin(perim_u * tau * 2.0 - phase * tau * 2.0)) ** 2.0
        gold_col = np.clip(c_b1 * (0.78 + 0.22 * sheen[..., None]) + c_b2 * ((sheen ** 2.2) * 0.42)[..., None], 0.0, 1.0)
        rim = 1.0 - smoothstep(0.006, 0.016, np.abs(sd_blade))
        canvas = additive_glow(canvas, gold_col, rim * 0.99)
        # 4 sleek royal diamond filigree crests perched neatly along the rim (clean, balanced jewelry aesthetic!)
        u_stud = np.mod(perim_u * 4.0 + 0.12, 1.0) - 0.5
        d_stud = np.abs(u_stud) * 0.30 + np.abs(sd_blade - 0.008)
        stud_tw = 0.60 + 0.40 * np.sin(perim_u * tau * 4.0 - phase * tau * 2.0)
        canvas = alpha_over(canvas, obsidian, (1.0 - smoothstep(0.020, 0.030, d_stud)) * 0.92 * tip_guard)
        canvas = alpha_over(canvas, c_b1, (1.0 - smoothstep(0.011, 0.021, d_stud)) * 0.98 * tip_guard)
        canvas = additive_glow(canvas, c_core, (1.0 - smoothstep(0.003, 0.011, d_stud)) * stud_tw * 0.98 * tip_guard)
        return canvas

    if border_style == "plasma_beads":
        # Sakura Blade — Graceful Satin Blossom-Silk Rim: slender rose-white & pale-gold border with silky gliding petal-light ribbons!
        canvas = alpha_over(canvas, np.clip(c_border_outer * 0.65, 0.0, 1.0), (1.0 - smoothstep(0.012, 0.025, sd_blade)) * 0.98)
        canvas = alpha_over(canvas, body_rgb, body_alpha * 0.99)
        # Delicate slender satin sakura-blush rim (NO bumpy warts!)
        silk_wave = 0.5 + 0.5 * np.sin(perim_u * tau * 2.0 - phase * tau * 2.0)
        rim_col = np.clip(c_b1 * (0.65 + 0.35 * silk_wave[..., None]) + c_b2 * (0.35 - 0.15 * silk_wave[..., None]), 0.0, 1.0)
        rim = 1.0 - smoothstep(0.005, 0.013, np.abs(sd_blade))
        canvas = additive_glow(canvas, rim_col, rim * 0.96)
        # 3 silky luminous blossom light-ribbons gliding smoothly right along the slender rim!
        u_p = np.mod(perim_u * 3.0 - phase * 2.0, 1.0)
        ribbon = np.clip(1.0 - u_p / 0.45, 0.0, 1.0) ** 2.2
        glint_head = 1.0 - smoothstep(0.0, 0.055, np.minimum(u_p, 1.0 - u_p))
        canvas = additive_glow(canvas, np.clip(c_b2 * 0.5 + c_core * 0.5, 0.0, 1.0), rim * ribbon * 0.72)
        canvas = additive_glow(canvas, c_core, (1.0 - smoothstep(0.004, 0.015, np.abs(sd_blade))) * glint_head * 0.98 * tip_guard)
        return canvas

    if border_style == "sawtooth":
        # Copper Spark — Machined Forged-Copper Precision Gear Rim + 10 Blazing Molten Welding Sparks!
        u_s = np.mod(perim_u * 16.0 - phase * 3.0, 1.0)
        # Crisp tight precision-machined bevel teeth (sleek metallic look, not jagged spikes!)
        tooth = np.where(u_s < 0.25, u_s / 0.25, np.where(u_s < 0.62, 1.0, np.clip((1.0 - u_s) / 0.38, 0.0, 1.0))) * 0.028 * tip_guard
        sd_saw = sd_blade - tooth
        canvas = alpha_over(canvas, obsidian, (1.0 - smoothstep(0.006, 0.018, sd_saw)) * 0.99 * border_fade)
        # Gleaming metallic brushed-copper sheen across the machined gear teeth
        metal_sh = 0.68 + 0.32 * (0.5 + 0.5 * np.sin(perim_u * tau * 3.0 - phase * tau * 2.0)) ** 2.0
        cop_col = np.clip(c_b1 * (0.75 + 0.25 * metal_sh[..., None]) + c_b2 * ((metal_sh ** 2.0) * 0.35)[..., None], 0.0, 1.0)
        saw_fill = (1.0 - smoothstep(-0.002, 0.008, sd_saw)) * (sd_blade > -0.004) * border_fade
        canvas = alpha_over(canvas, cop_col, saw_fill * 0.98)
        canvas = additive_glow(canvas, c_core, (1.0 - smoothstep(0.002, 0.008, np.abs(sd_saw))) * (tooth > 0.015) * 0.92)
        canvas = alpha_over(canvas, body_rgb, body_alpha * 0.99)
        canvas = additive_glow(canvas, np.clip(c_b1 * 0.65 + c_b2 * 0.35, 0.0, 1.0), (1.0 - smoothstep(0.004, 0.012, np.abs(sd_blade))) * 0.96)
        # 10 blazing hot molten welding/grinder sparks arcing cleanly off the copper gear corners!
        if verts is not None:
            for k in range(10):
                u_sp = (phase * 3.0 + k * 0.10) % 1.0
                fade_sp = (1.0 - u_sp) * math.sin(min(1.0, u_sp * 2.4) * (math.pi * 0.5))
                bx, by, bnx, bny = _sample_poly_point(verts, (0.12 + k * 0.086) % 1.0)
                tx, ty = -bny, bnx
                dx_v = tx * 0.72 + bnx * 0.68
                dy_v = ty * 0.72 + bny * 0.68
                sx = bx + dx_v * (0.018 + 0.13 * u_sp)
                sy = by + dy_v * (0.018 + 0.13 * u_sp) + 0.055 * (u_sp ** 2)
                ex = sx - dx_v * 0.044
                ey = sy - dy_v * 0.044 - 0.020 * u_sp
                d_sp = sd_segment(x, y, sx, sy, ex, ey)
                d_sp = np.where(sd_blade > 0.008, d_sp, 1e9)
                canvas = alpha_over(canvas, obsidian, (1.0 - smoothstep(0.007, 0.015, d_sp)) * fade_sp * 0.85 * border_fade)
                canvas = additive_glow(canvas, np.array([1.0, 0.48, 0.08], dtype=np.float32), (1.0 - smoothstep(0.003, 0.011, d_sp)) * fade_sp * 0.98 * border_fade)
                canvas = additive_glow(canvas, c_core, (1.0 - smoothstep(0.001, 0.005, d_sp)) * fade_sp * 0.99 * border_fade)
        return canvas

    if border_style == "drip":
        # Toxic Venom — Aggressive Living Radioactive Symbiote Ooze + Heavy Hanging Acid Tendrils + 8 Falling Droplets!
        grav = 0.45 + 0.55 * smoothstep(0.10, 0.68, y)
        u_d = np.mod(perim_u * 7.0, 1.0) - 0.5
        d_idx = np.floor(perim_u * 7.0)
        swell_phase = 0.5 + 0.5 * np.sin(d_idx * 2.1 + phase * tau * 2.0)
        # Bold bulging symbiote slime tendrils hanging heavily off the blade!
        lobe = np.exp(-((u_d / 0.27) ** 2)) * (0.50 + 0.50 * swell_phase)
        drip_h = (0.018 + 0.062 * lobe * grav) * tip_guard
        sd_drip = sd_blade - drip_h
        # Radioactive biohazard glow aura hugging the oozing rim
        bio_glow = np.exp(-((np.maximum(sd_drip, 0.0) / 0.042) ** 1.4)) * (sd_blade > 0.0) * border_fade * (0.72 + 0.28 * math.sin(phase * tau * 2.0))
        canvas = additive_glow(canvas, np.array([0.45, 1.0, 0.0], dtype=np.float32), bio_glow * 0.42)
        # Deep mutagen-violet contrast crust framing the radioactive acid-green slime!
        canvas = alpha_over(canvas, np.array([0.16, 0.0, 0.26], dtype=np.float32), (1.0 - smoothstep(0.008, 0.025, sd_drip)) * 0.99 * border_fade)
        drip_mask = (1.0 - smoothstep(-0.002, 0.010, sd_drip)) * (sd_blade > -0.005) * border_fade
        # Vivid radioactive green core oozing into mutagen-purple outer sheen!
        swell_t = np.clip(sd_blade / (drip_h + 0.014), 0.0, 1.0)[..., None]
        drip_col = np.clip(c_b1 * (1.0 - swell_t * 0.55) + c_b2 * (swell_t * 0.55), 0.0, 1.0)
        canvas = alpha_over(canvas, drip_col, drip_mask * 0.99)
        # Wet glossy toxic highlight crescent on every swollen slime belly
        gloss = (1.0 - smoothstep(0.003, 0.011, np.abs(sd_drip + 0.009))) * (drip_h > 0.022) * border_fade
        canvas = additive_glow(canvas, c_core, gloss * 0.96)
        canvas = alpha_over(canvas, body_rgb, body_alpha * 0.99)
        canvas = additive_glow(canvas, c_b1, (1.0 - smoothstep(0.005, 0.015, np.abs(sd_blade))) * 0.96)
        # 8 bold, glossy, gravity-accelerating toxic droplets visibly detaching & falling straight down (+y)!
        if verts is not None:
            for k in range(8):
                u_dr = (phase * 2.0 + k * 0.125) % 1.0
                fade_dr = math.sin(u_dr * math.pi) ** 0.70
                bx, by, bnx, bny = _sample_poly_point(verts, (0.16 + k * 0.105) % 1.0)
                dx_p = bx + bnx * 0.036
                dy_p = by + bny * 0.026 + 0.15 * (u_dr ** 1.65)
                rad = (0.020 if k % 2 == 0 else 0.015) * (1.0 - 0.30 * u_dr)
                d_dr = np.sqrt(((x - dx_p) / rad) ** 2 + ((y - dy_p) / (rad * 1.32)) ** 2) * rad
                d_dr = np.where(sd_blade > 0.006, d_dr, 1e9)
                col_d = c_b1 if (k % 3 != 0) else c_b2
                canvas = alpha_over(canvas, np.array([0.12, 0.0, 0.20], dtype=np.float32), (1.0 - smoothstep(rad + 0.005, rad + 0.015, d_dr)) * fade_dr * 0.94 * border_fade)
                canvas = alpha_over(canvas, col_d, (1.0 - smoothstep(rad * 0.48, rad, d_dr)) * fade_dr * 0.99 * border_fade)
                canvas = additive_glow(canvas, c_core, (1.0 - smoothstep(0.001, rad * 0.52, np.sqrt((x - (dx_p - rad * 0.24)) ** 2 + (y - (dy_p - rad * 0.26)) ** 2))) * fade_dr * 0.98 * border_fade)
        return canvas

    if border_style == "double_rail":
        # Synthwave '84 — Polished 80s Outrun Chrome Neon Twin Rails (sleek tight channel + silky counter-orbiting glints!)
        rail_off = 0.029 * tip_guard
        canvas = alpha_over(canvas, obsidian, (1.0 - smoothstep(0.007, 0.019, sd_blade - rail_off)) * 0.98 * border_fade)
        canvas = alpha_over(canvas, body_rgb, body_alpha * 0.99)
        # Inner laser-cyan rail + silky clockwise light-cycle highlight
        u_in = np.mod(perim_u * 2.0 - phase * 2.0, 1.0)
        head_in = 1.0 - smoothstep(0.0, 0.08, np.minimum(u_in, 1.0 - u_in))
        comet_in = 0.62 + 0.38 * (np.clip(1.0 - u_in * 1.4, 0.0, 1.0) ** 1.6)
        r_in = 1.0 - smoothstep(0.004, 0.011, np.abs(sd_blade))
        canvas = additive_glow(canvas, np.clip(c_b1 * 0.88 + c_core * 0.12, 0.0, 1.0), r_in * comet_in * 0.99)
        canvas = additive_glow(canvas, c_core, r_in * head_in * 0.96)
        # Outer hot-magenta neon rail + silky counter-clockwise light-cycle highlight
        u_out = np.mod(perim_u * 2.0 + phase * 2.0, 1.0)
        head_out = 1.0 - smoothstep(0.0, 0.08, np.minimum(u_out, 1.0 - u_out))
        comet_out = 0.62 + 0.38 * (np.clip(1.0 - u_out * 1.4, 0.0, 1.0) ** 1.6)
        r_out = (1.0 - smoothstep(0.004, 0.011, np.abs(sd_blade - rail_off))) * tip_guard
        canvas = additive_glow(canvas, np.clip(c_b2 * 0.88 + c_core * 0.12, 0.0, 1.0), r_out * comet_out * 0.99)
        canvas = additive_glow(canvas, c_core, r_out * head_out * 0.96)
        return canvas

    # prism_wave: Flowing 3D Twin Braided Liquid-Aurora Ribbons with front/back depth & luminous crossover star-nodes!
    wave_s = np.sin(perim_u * tau * 6.0 - phase * tau * 2.0)
    wave_c = np.cos(perim_u * tau * 6.0 - phase * tau * 2.0)
    rib1_r = (0.020 + 0.018 * wave_s) * tip_guard
    rib2_r = (0.020 - 0.018 * wave_s) * tip_guard
    d_r1 = np.abs(sd_blade - rib1_r)
    d_r2 = np.abs(sd_blade - rib2_r)
    d_both = np.minimum(d_r1, d_r2)
    canvas = alpha_over(canvas, c_border_outer, (1.0 - smoothstep(0.012, 0.025, sd_blade)) * 0.98)
    canvas = alpha_over(canvas, obsidian, (1.0 - smoothstep(0.009, 0.022, d_both)) * 0.94 * border_fade)
    canvas = alpha_over(canvas, body_rgb, body_alpha * 0.99)
    wave_pal = np.stack([c_b1, c_b2, np.clip(c_core * 0.88 + c_b1 * 0.12, 0.0, 1.0)], axis=0)
    col_r1 = sample_palette(wave_pal, np.mod(perim_u * 2.0 - phase * 2.0, 1.0))
    col_r2 = sample_palette(wave_pal, np.mod(perim_u * 2.0 - phase * 2.0 + 0.50, 1.0))
    # 3D depth shading: front ribbon shines brighter while back ribbon dims softly as they braid over & under!
    dep1 = 0.65 + 0.35 * wave_c
    dep2 = 0.65 - 0.35 * wave_c
    canvas = additive_glow(canvas, col_r1, (1.0 - smoothstep(0.004, 0.011, np.abs(sd_blade))) * 0.72)
    canvas = additive_glow(canvas, col_r1, (1.0 - smoothstep(0.004, 0.013, d_r1)) * dep1 * 0.99 * border_fade)
    canvas = additive_glow(canvas, col_r2, (1.0 - smoothstep(0.004, 0.013, d_r2)) * dep2 * 0.99 * border_fade)
    cross_hot = (1.0 - smoothstep(0.003, 0.012, np.maximum(d_r1, d_r2))) * tip_guard
    canvas = additive_glow(canvas, c_core, cross_hot * 0.99)
    return canvas


def _get_static_geo(size: int, mode: str, effect_kind: str) -> dict:
    key = (size, mode, effect_kind)
    if key in _GEO_CACHE:
        return _GEO_CACHE[key]

    coords = (np.arange(size, dtype=np.float32) + 0.5) / size
    x, y = np.meshgrid(coords, coords)
    geo: dict = {"x": x, "y": y}

    if mode in ("arrow", "hand", "help"):
        base_verts = [
            (0.06, 0.06),
            (0.06, 0.72),
            (0.16, 0.60),
            (0.25, 0.54),
            (0.38, 0.85),
            (0.50, 0.80),
            (0.36, 0.49),
            (0.50, 0.53),
            (0.62, 0.45),
        ]
        cx, cy = 0.26, 0.41

        # Keep cursor 100% full size for EVERY outside effect (no shrinking or hotspot shift!)
        verts = base_verts

        sd_blade = sd_polygon(x, y, verts)
        geo["verts"] = verts
        geo["core_cx"] = cx
        geo["core_cy"] = cy
        geo["sd_blade"] = sd_blade
        geo["perim_u"] = polygon_perimeter_u(x, y, verts)
        geo["d_tip"] = np.sqrt((x - verts[0][0]) ** 2 + (y - verts[0][1]) ** 2).astype(np.float32)
        geo["sd_ul"] = sd_polygon(x + 0.030, y + 0.025, verts)
        geo["sd_dr"] = sd_polygon(x - 0.036, y - 0.030, verts)
        if mode == "help":
            # Help badge: glowing circular bubble with a bold "?" glyph inside
            qx, qy, q_r = 0.79, 0.75, 0.14
            geo["q_cx"], geo["q_cy"], geo["q_r"] = qx, qy, q_r
            geo["d_bubble"] = (np.sqrt((x - qx) ** 2 + (y - qy) ** 2) - q_r).astype(np.float32)
            gy = qy - 0.045
            dx_q, dy_q = x - qx, y - gy
            rq = np.sqrt(dx_q * dx_q + dy_q * dy_q)
            d_q_arc = np.where((dy_q < 0.02) | (dx_q > 0.0), np.abs(rq - 0.056), 1e9)
            d_q_stem = sd_segment(x, y, qx, gy + 0.050, qx, gy + 0.082)
            d_q_dot = np.sqrt((x - qx) ** 2 + (y - (gy + 0.122)) ** 2)
            geo["d_q"] = np.minimum(d_q_arc, np.minimum(d_q_stem, d_q_dot - 0.004)).astype(np.float32)

    elif mode == "ibeam":
        cx = 0.50
        d_top = sd_segment(x, y, 0.37, 0.14, 0.63, 0.14)
        d_bot = sd_segment(x, y, 0.37, 0.86, 0.63, 0.86)
        d_rail = sd_segment(x, y, cx, 0.14, cx, 0.86)
        geo["d_struct"] = np.minimum(d_rail, np.minimum(d_top, d_bot))

    elif mode == "crosshair":
        cx, cy = 0.50, 0.50
        d_h = np.minimum(sd_segment(x, y, 0.14, cy, 0.39, cy), sd_segment(x, y, 0.61, cy, 0.86, cy))
        d_v = np.minimum(sd_segment(x, y, cx, 0.14, cx, 0.39), sd_segment(x, y, cx, 0.61, cx, 0.86))
        d_dot = np.sqrt((x - cx) ** 2 + (y - cy) ** 2)
        geo["d_struct"] = np.minimum(np.minimum(d_h, d_v), d_dot - 0.015)

    elif mode in ("sizens", "sizewe", "sizenwse", "sizenesw", "sizeall", "uparrow", "pen"):
        ang_map = {
            "sizens": (0.0, True),
            "sizewe": (math.pi / 2.0, True),
            "sizenwse": (-math.pi / 4.0, True),
            "sizenesw": (math.pi / 4.0, True),
            "uparrow": (0.0, False),
            "pen": (-math.pi / 4.0, False),
            "sizeall": (0.0, True),
        }
        ang_r, two_way = ang_map[mode]
        dx, dy = x - 0.50, y - 0.50
        ca, sa = math.cos(-ang_r), math.sin(-ang_r)
        rx = dx * ca - dy * sa + 0.50
        ry = dx * sa + dy * ca + 0.50
        if mode == "sizeall":
            d_shaft = np.minimum(sd_segment(x, y, 0.22, 0.50, 0.78, 0.50), sd_segment(x, y, 0.50, 0.22, 0.50, 0.78)) - 0.020
            heads = [
                [(0.50, 0.10), (0.37, 0.26), (0.63, 0.26)],
                [(0.50, 0.90), (0.37, 0.74), (0.63, 0.74)],
                [(0.10, 0.50), (0.26, 0.37), (0.26, 0.63)],
                [(0.90, 0.50), (0.74, 0.37), (0.74, 0.63)],
            ]
            sd_shape = d_shaft
            for h_pts in heads:
                sd_shape = np.minimum(sd_shape, sd_polygon(x, y, h_pts))
        elif mode == "pen":
            sd_shape = sd_polygon(x, y, [(0.12, 0.12), (0.34, 0.22), (0.86, 0.74), (0.74, 0.86), (0.22, 0.34)])
        elif two_way:
            d_shaft = sd_segment(rx, ry, 0.50, 0.24, 0.50, 0.76) - 0.022
            h_top = sd_polygon(rx, ry, [(0.50, 0.10), (0.35, 0.29), (0.65, 0.29)])
            h_bot = sd_polygon(rx, ry, [(0.50, 0.90), (0.35, 0.71), (0.65, 0.71)])
            sd_shape = np.minimum(d_shaft, np.minimum(h_top, h_bot))
        else:
            d_shaft = sd_segment(rx, ry, 0.50, 0.28, 0.50, 0.84) - 0.026
            h_top = sd_polygon(rx, ry, [(0.50, 0.10), (0.32, 0.34), (0.68, 0.34)])
            sd_shape = np.minimum(d_shaft, h_top)
        geo["sd_shape"] = sd_shape

    elif mode == "no":
        r = np.sqrt((x - 0.50) ** 2 + (y - 0.50) ** 2)
        d_ring = np.abs(r - 0.30) - 0.032
        d_slash = sd_segment(x, y, 0.29, 0.29, 0.71, 0.71) - 0.028
        geo["sd_shape"] = np.minimum(d_ring, d_slash)

    _GEO_CACHE[key] = geo
    return geo


_TESSERACT_GRID_CACHE: dict[int, tuple[np.ndarray, np.ndarray]] = {}


def _get_tesseract_grid(ss: int) -> tuple[np.ndarray, np.ndarray]:
    cached = _TESSERACT_GRID_CACHE.get(ss)
    if cached is not None:
        return cached
    gy, gx = np.mgrid[0:ss, 0:ss].astype(np.float32)
    gx += 0.5
    gy += 0.5
    _TESSERACT_GRID_CACHE[ss] = (gx, gy)
    return gx, gy


def _sd_quad_fast(px: np.ndarray, py: np.ndarray, quad: list[tuple[float, float]]) -> np.ndarray:
    """Vectorized (4, H, W) signed distance to convex/general quad boundary."""
    vx = np.array([q[0] for q in quad], dtype=np.float32)[:, None, None]
    vy = np.array([q[1] for q in quad], dtype=np.float32)[:, None, None]
    wx = np.roll(vx, 1, axis=0)
    wy = np.roll(vy, 1, axis=0)
    ex = wx - vx
    ey = wy - vy
    px_v = px[None, :, :] - vx
    py_v = py[None, :, :] - vy
    denom = ex * ex + ey * ey + 1e-12
    t = np.clip((px_v * ex + py_v * ey) / denom, 0.0, 1.0)
    bx = px_v - ex * t
    by = py_v - ey * t
    d2 = np.min(bx * bx + by * by, axis=0)
    c1 = py[None, :, :] >= vy
    c2 = py[None, :, :] < wy
    c3 = ex * py_v > ey * px_v
    flips = ((c1 & c2 & c3) | ((~c1) & (~c2) & (~c3))).sum(axis=0)
    s = np.where((flips & 1) == 1, -1.0, 1.0).astype(np.float32)
    return s * np.sqrt(d2)


def _draw_aa_line_f(img: np.ndarray, ax: float, ay: float, bx: float, by: float, col: tuple[float, ...], thick: int = 1) -> None:
    """Sub-pixel (1/16px) anti-aliased OpenCV line onto float32 canvas."""
    cv2.line(
        img,
        (int(round(ax * 16.0)), int(round(ay * 16.0))),
        (int(round(bx * 16.0)), int(round(by * 16.0))),
        col,
        thickness=thick,
        lineType=cv2.LINE_AA,
        shift=4,
    )


_PHOTO_CUTOUT_CACHE: Image.Image | None = None


def render_photo_cutout_cursor(size: int) -> Image.Image:
    """Render the static cutout of the real HyperCube infinity-mirror sculpture with crisp edge sharpening."""
    global _PHOTO_CUTOUT_CACHE
    if _PHOTO_CUTOUT_CACHE is None:
        cut_path = os.path.join(OUT_DIR, "assets", "hypercube_photo_cutout.png")
        _PHOTO_CUTOUT_CACHE = Image.open(cut_path).convert("RGBA")
    if _PHOTO_CUTOUT_CACHE.size == (size, size):
        return _PHOTO_CUTOUT_CACHE.copy()
    resized = _PHOTO_CUTOUT_CACHE.resize((size, size), Image.Resampling.LANCZOS)
    # Sharpen RGB channels only so the transparent outer boundary stays halo-free
    r, g, b, a = resized.split()
    rad = 0.70 if size <= 128 else 0.80
    pct = 135
    rgb_sharp = Image.merge("RGB", (r, g, b)).filter(ImageFilter.UnsharpMask(radius=rad, percent=pct, threshold=2))
    rs, gs, bs = rgb_sharp.split()
    return Image.merge("RGBA", (rs, gs, bs, a))


def render_hypercube_4d_cursor(
    size: int,
    mode: str,
    phase: float,
    c_near_np: np.ndarray,
    c_far_np: np.ndarray,
    c_core_np: np.ndarray,
    c_body_np: np.ndarray,
) -> Image.Image:
    """Render an intricate Infinity-Mirror Optical Glass 4D Tesseract with multi-tier beveled reflections."""
    ss = min(512, max(96, size * 2))
    sf = ss / 64.0
    tau = 2.0 * math.pi
    lod = min(1.0, max(0.36, (size - 24.0) / 88.0))

    c_near = c_near_np.astype(np.float32)
    c_far = c_far_np.astype(np.float32)
    c_core = c_core_np.astype(np.float32)
    c_body = c_body_np.astype(np.float32)

    # Pure pitch-black obsidian glass void + ice-cyan + mint-aqua + warm rose-champagne core signature
    col_obsidian = np.clip(c_body * 0.08 + np.array([0.002, 0.004, 0.010], dtype=np.float32), 0.0, 0.03)
    col_abyss = np.clip(c_far * 0.10 + np.array([0.006, 0.022, 0.048], dtype=np.float32), 0.0, 1.0)
    col_deep_echo = np.clip(c_far * 0.24 + np.array([0.045, 0.26, 0.44], dtype=np.float32) * 0.80, 0.0, 1.0)
    col_aqua = np.clip(c_near * 0.28 + np.array([0.16, 0.74, 0.90], dtype=np.float32) * 0.78, 0.0, 1.0)
    col_ice = np.clip(c_near * 0.24 + np.array([0.58, 0.95, 1.00], dtype=np.float32) * 0.82, 0.0, 1.0)
    col_white = np.clip(c_core * 0.24 + np.array([0.94, 0.99, 1.00], dtype=np.float32) * 0.82, 0.0, 1.0)
    col_champagne = np.array([1.00, 0.66, 0.54], dtype=np.float32)
    col_rose_pearl = np.array([1.00, 0.86, 0.80], dtype=np.float32)

    is_busy = (mode == "busy")
    if is_busy:
        pts, z3, w, s_pts, s_z3, s_w = project_tesseract_busy(phase, ss, scale_frac=0.182, return_lattice=True)
        tip_idx = -1
    else:
        p_off = 0.08 if mode == "hand" else 0.0
        pts, z3, w, s_pts, s_z3, s_w = project_tesseract_locked(
            (phase + p_off) % 1.0, ss, hx64=16.0, hy64=16.0, px_scale_frac=0.178, return_lattice=True
        )
        tip_idx = 0

    depth = 0.58 * w + 0.42 * z3
    s_depth = 0.58 * s_w + 0.42 * s_z3

    # Exact projected center via hero inner shell (vertices 8..15)
    core_xy = pts[8:16].mean(axis=0)
    hx_c, hy_c = float(core_xy[0]), float(core_xy[1])

    # 1. Exact Crystal Silhouette & Deep Obsidian Mirror Interior
    hull_u8 = np.zeros((ss, ss), dtype=np.uint8)
    faces_sorted = sorted(OUTER_FACES_3D, key=lambda f: sum(depth[idx] for idx in f) * 0.25)
    face_polys: list[tuple[np.ndarray, float, float]] = []
    for f in faces_sorted:
        poly_f = np.array([[pts[idx, 0], pts[idx, 1]] for idx in f], dtype=np.float32)
        p0, p1, p2 = poly_f[0], poly_f[1], poly_f[2]
        area2d = float(abs((p1[0] - p0[0]) * (p2[1] - p0[1]) - (p1[1] - p0[1]) * (p2[0] - p0[0])))
        if area2d < 0.8 * sf * sf:
            continue
        poly_s = np.round(poly_f * 16.0).astype(np.int32)
        cv2.fillConvexPoly(hull_u8, poly_s, 255, lineType=cv2.LINE_AA, shift=4)
        dm = sum(float(depth[idx]) for idx in f) * 0.25
        face_polys.append((poly_f, dm, area2d))

    hull_mask = hull_u8.astype(np.float32) * (1.0 / 255.0)
    # Sleek micro-thin steel-obsidian outer contour (~0.5px at 256, ~0.7px at 48) for #ffffff crispness
    rim_k = 3 if ss < 300 else max(3, int(round(0.45 * sf)) | 1)
    k_dil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (rim_k, rim_k))
    hull_outer = cv2.dilate(hull_mask, k_dil)
    outer_rim = np.clip(hull_outer - hull_mask, 0.0, 1.0)

    gx, gy = _get_tesseract_grid(ss)
    dx_c = (gx - hx_c) / max(6.0, 22.0 * sf)
    dy_c = (gy - hy_c) / max(6.0, 22.0 * sf)
    r2_c = dx_c * dx_c + dy_c * dy_c

    glass_rgb = np.empty((ss, ss, 3), dtype=np.float32)
    abyss_mix = np.exp(-r2_c / 0.38)[..., None] * 0.22
    glass_rgb[:] = col_obsidian[None, None, :] + col_abyss[None, None, :] * abyss_mix

    # 2. Localized Faceted Mirror Highlights (keeps crystal voids pitch black so internal mirrors glow!)
    glaze_rgb = np.zeros((ss, ss, 3), dtype=np.float32)
    sweep = phase * tau + 0.75
    lx_d, ly_d = math.cos(sweep), math.sin(sweep)
    w_pane = max(1, int(round(0.42 * sf)))
    for poly_f, dm, area2d in face_polys:
        u = max(0.0, min(1.0, (dm + 1.45) / 2.9))
        fcx = float(poly_f[:, 0].mean())
        fcy = float(poly_f[:, 1].mean())
        glint_dot = max(0.0, ((fcx - hx_c) * lx_d + (fcy - hy_c) * ly_d) / max(6.0, 18.0 * sf))
        glaze_amt = (0.020 + 0.062 * u * u + 0.11 * glint_dot * u)
        pane_col = col_abyss * (1.0 - 0.30 * u) + col_aqua * (0.36 * u + 0.42 * glint_dot * u)
        poly_s = np.round(poly_f * 16.0).astype(np.int32)
        cv2.fillConvexPoly(glaze_rgb, poly_s, tuple(float(v) for v in (pane_col * glaze_amt)), lineType=cv2.LINE_AA, shift=4)
        cv2.polylines(glaze_rgb, [poly_s], True, tuple(float(v) for v in (col_aqua * (0.06 + 0.14 * u))), w_pane, cv2.LINE_AA, shift=4)

    spec_band = np.exp(-((((dx_c * lx_d + dy_c * ly_d) - 0.34 * math.sin(sweep)) / 0.13) ** 2))
    glass_rgb += glaze_rgb * 0.35 + col_aqua[None, None, :] * (spec_band * 0.035)[..., None]

    # 3. Back-to-Front Illuminated Chamber Panes & Infinity-Mirror Lattice (956 edges across 8 Tiers)
    chamber_buf = np.zeros((ss, ss, 3), dtype=np.float32)
    col_mint_aqua = np.array([0.36, 0.96, 0.96], dtype=np.float32)
    if size >= 44:
        # Delicate translucent mirror glow localized strictly inside Hero (1), Rose Core (2) & Corner Cubes (4)
        for q_idx, q_tier in INF_CHAMBER_QUADS:
            q_pts = pts[list(q_idx), :2].astype(np.float32)
            dm_q = float(depth[list(q_idx)].mean())
            uq = max(0.0, min(1.0, (dm_q + 1.45) / 2.9))
            q_s = np.round(q_pts * 16.0).astype(np.int32)
            if q_tier == 1:
                c_q = col_aqua * 0.55 + col_champagne * 0.45
                g_q = 0.018 + 0.034 * uq
            elif q_tier == 2:
                c_q = col_champagne
                g_q = 0.028 + 0.048 * uq
            else:
                c_q = col_deep_echo * 0.45 + col_mint_aqua * 0.55
                g_q = (0.012 + 0.032 * uq) * (0.55 + 0.45 * lod)
            cv2.fillConvexPoly(chamber_buf, q_s, tuple(float(v * g_q) for v in c_q), lineType=cv2.LINE_AA, shift=4)
        glass_rgb += chamber_buf

    edges_with_d = sorted(
        ((0.5 * (float(depth[i]) + float(depth[j])), i, j, tier) for i, j, tier in INF_EDGES_4D),
        key=lambda item: (item[0], -item[3]),
    )

    echo_back = np.zeros((ss, ss, 3), dtype=np.float32)
    echo_front = np.zeros((ss, ss, 3), dtype=np.float32)
    fg_dark_bar = np.zeros((ss, ss), dtype=np.float32)
    t_echo = 1 if ss < 380 else max(1, int(round(0.24 * sf)))
    t_mid = max(1, int(round(0.28 * sf)))
    skip_micro = size <= 44
    hi_detail = size >= 160

    # Subtle cobalt-blue holographic interference micro-grid etched into frontmost glass panes (zoom-in detail!)
    if hi_detail and len(face_polys) >= 4:
        col_cobalt = (0.06, 0.36, 0.88)
        for poly_f, dm_f, _ in face_polys[-4:]:
            uf = max(0.0, min(1.0, (dm_f + 1.45) / 2.9))
            if uf < 0.45:
                continue
            p0, p1, p2, p3 = poly_f[0], poly_f[1], poly_f[2], poly_f[3]
            g_a = 0.055 + 0.050 * uf
            c_grid = tuple(float(v * g_a) for v in col_cobalt)
            for s_i in (0.25, 0.50, 0.75):
                # 4x4 internal optical ruling grid lines
                _draw_aa_line_f(echo_front, float(p0[0] + (p1[0] - p0[0]) * s_i), float(p0[1] + (p1[1] - p0[1]) * s_i),
                                float(p3[0] + (p2[0] - p3[0]) * s_i), float(p3[1] + (p2[1] - p3[1]) * s_i), c_grid, thick=1)
                _draw_aa_line_f(echo_front, float(p0[0] + (p3[0] - p0[0]) * s_i), float(p0[1] + (p3[1] - p0[1]) * s_i),
                                float(p1[0] + (p2[0] - p1[0]) * s_i), float(p1[1] + (p2[1] - p1[1]) * s_i), c_grid, thick=1)
            # Ultra-fine 0.94 inset chamfered glass edge hairline
            fc_xy = poly_f.mean(axis=0, keepdims=True)
            chamfer_s = np.round((fc_xy + (poly_f - fc_xy) * 0.94) * 16.0).astype(np.int32)
            cv2.polylines(echo_front, [chamfer_s], True, tuple(float(v * (0.09 + 0.08 * uf)) for v in col_ice), 1, cv2.LINE_AA, shift=4)

    for dm_e, i, j, tier in edges_with_d:
        if tier in (0, 1):
            continue
        if skip_micro and tier in (5, 7, 8):
            continue
        if not hi_detail and tier == 8:
            continue
        if dm_e > -0.20 and (i >= 24 or j >= 24) and tier in (4, 5, 6, 7):
            continue
        ax, ay = float(pts[i, 0]), float(pts[i, 1])
        bx, by = float(pts[j, 0]), float(pts[j, 1])
        u = max(0.0, min(1.0, (dm_e + 1.45) / 2.9))
        is_mirror_room = (i >= 24 or j >= 24)
        u_ref = max(0.0, min(1.0, (dm_e + 3.8) / 3.6)) if is_mirror_room else u
        is_front = (dm_e >= 0.05) or (tier in (2, 3))
        if not is_front and tier == 5 and size <= 96 and not is_mirror_room:
            continue
        target_buf = echo_front if is_front else echo_back
        depth_falloff = 1.0 if (is_front or is_mirror_room) else (0.38 + 0.42 * u)
        if tier == 8:  # Subtle deep wall mirror frames (256px+ closeups)
            bright = (0.10 + 0.28 * u) * depth_falloff
            col = col_deep_echo * 0.55 + col_aqua * 0.45
            _draw_aa_line_f(target_buf, ax, ay, bx, by, tuple(float(c * bright) for c in col), thick=1)
        elif tier == 7:  # Bold glowing LED diagonal corner struts & mirror-room X-struts
            bright = ((0.26 + 0.48 * u_ref) if is_mirror_room else (0.38 + 0.56 * (u ** 1.02))) * depth_falloff
            col = col_aqua * (0.45 - 0.20 * u_ref) + col_ice * (0.55 + 0.20 * u_ref) if is_mirror_room else (col_ice * (0.52 - 0.22 * u) + col_white * (0.48 + 0.22 * u))
            _draw_aa_line_f(target_buf, ax, ay, bx, by, tuple(float(c * bright) for c in col), thick=1)
        elif tier == 5:  # 2nd-bounce deep mirror rooms & diagonal struts
            bright = (0.24 + 0.42 * (u_ref ** 1.05)) * (0.65 + 0.35 * lod) * depth_falloff
            col = col_deep_echo * (0.35 - 0.20 * u_ref) + col_aqua * (0.65 + 0.20 * u_ref)
            _draw_aa_line_f(target_buf, ax, ay, bx, by, tuple(float(c * bright) for c in col), thick=t_echo)
        elif tier == 6:  # Edge-bounce mirror rooms & 1st-bounce room frames
            bright = (0.32 + 0.52 * (u_ref ** 1.02)) * (0.70 + 0.30 * lod) * depth_falloff
            col = col_aqua * (0.48 - 0.22 * u_ref) + col_ice * (0.52 + 0.22 * u_ref)
            _draw_aa_line_f(target_buf, ax, ay, bx, by, tuple(float(c * bright) for c in col), thick=t_echo)
        elif tier == 4:  # 1st-bounce mirror-room inner cubes (bright ice-white behind every glass wall!)
            bright = (0.46 + 0.62 * u_ref) * (0.80 + 0.20 * lod) * depth_falloff
            col = col_ice * (0.48 - 0.22 * u_ref) + col_white * (0.52 + 0.22 * u_ref)
            _draw_aa_line_f(target_buf, ax, ay, bx, by, tuple(float(c * bright) for c in col), thick=t_mid)
        elif tier == 2:  # Mid Core Rose-Gold / Champagne Mirror Hypercube (0.18)
            bright = 0.52 + 0.48 * u
            col = col_champagne * 0.68 + col_rose_pearl * (0.32 + 0.20 * u)
            _draw_aa_line_f(target_buf, ax, ay, bx, by, tuple(float(c * bright) for c in col), thick=1)
        elif tier == 3:  # Central Singularity Cage (0.085) framing metallic pearl bead
            bright = 0.34 + 0.36 * u
            col = col_rose_pearl * 0.85 + col_champagne * 0.15
            _draw_aa_line_f(target_buf, ax, ay, bx, by, tuple(float(c * bright) for c in col), thick=t_echo)

    # Two-Pass Glass Depth Occlusion: composite back reflections -> mid-plane glass transmission -> front reflections!
    glass_rgb += echo_back
    mid_absorb = 0.58 + 0.22 * (1.0 - np.exp(-r2_c / 0.45))
    glass_rgb *= mid_absorb[..., None]
    glass_rgb += echo_front
    echo_buf = echo_back * 0.24 + echo_front

    # Subtle warm rose-champagne core aura (no blurry white center blob so inner cube stays razor sharp)
    pearl_halo = np.exp(-r2_c / 0.009) * 0.16
    glass_rgb += col_champagne[None, None, :] * pearl_halo[..., None]

    # Subtle hairline concentric rose-pearl core interference rings + cardinal optical ticks
    if hi_detail:
        c_ctr_s = (int(round(hx_c * 16.0)), int(round(hy_c * 16.0)))
        cv2.circle(
            glass_rgb,
            c_ctr_s,
            max(4, int(round(2.3 * sf * 16.0))),
            tuple(float(c * 0.24) for c in col_rose_pearl),
            thickness=1,
            lineType=cv2.LINE_AA,
            shift=4,
        )
        cv2.circle(
            glass_rgb,
            c_ctr_s,
            max(6, int(round(3.8 * sf * 16.0))),
            tuple(float(c * 0.11) for c in (col_champagne * 0.5 + col_aqua * 0.5)),
            thickness=1,
            lineType=cv2.LINE_AA,
            shift=4,
        )
        r_in_t, r_out_t = 1.65 * sf, 3.10 * sf
        c_tick = tuple(float(c * 0.22) for c in col_rose_pearl)
        for tx_d, ty_d in ((1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0)):
            _draw_aa_line_f(
                glass_rgb,
                hx_c + tx_d * r_in_t, hy_c + ty_d * r_in_t,
                hx_c + tx_d * r_out_t, hy_c + ty_d * r_out_t,
                c_tick, thick=1,
            )

    # Subtle pinpoint optical crystal dust glints (tiny, zero starburst clutter)
    for idx_s in range(len(s_pts)):
        sx, sy = float(s_pts[idx_s, 0]), float(s_pts[idx_s, 1])
        ix, iy = int(round(sx)), int(round(sy))
        if ix < 1 or ix >= ss - 1 or iy < 1 or iy >= ss - 1 or hull_mask[iy, ix] < 0.5:
            continue
        su = max(0.0, min(1.0, (float(s_depth[idx_s]) + 1.15) / 2.3))
        tw = 0.55 + 0.45 * math.sin(phase * tau + idx_s * 1.9)
        rad_g = max(1, int(round(0.32 * sf)))
        sp_col = col_champagne * 0.4 + col_ice * 0.6 if idx_s % 5 == 0 else col_ice
        cv2.circle(
            glass_rgb,
            (int(round(sx * 16.0)), int(round(sy * 16.0))),
            max(2, int(round(rad_g * 16.0))),
            tuple(float(c * (0.28 + 0.55 * su) * tw) for c in sp_col),
            thickness=-1,
            lineType=cv2.LINE_AA,
            shift=4,
        )

    # 4. Physical Double-Bevel Struts for Hero Core (Tier 1) & Primary Exoskeleton (Tier 0) back-to-front!
    fg_spec = np.zeros((ss, ss, 3), dtype=np.float32)
    fg_edges = [item for item in edges_with_d if item[3] in (0, 1)]
    t_bevel_body = max(1, int(round(0.75 * sf)))
    t_bevel_line = max(1, int(round(0.24 * sf)))

    for dm_e, i, j, tier in fg_edges:
        if dm_e > -0.20 and (i >= 24 or j >= 24) and tier in (4, 5, 6, 7):
            continue
        ax, ay = float(pts[i, 0]), float(pts[i, 1])
        bx, by = float(pts[j, 0]), float(pts[j, 1])
        vx, vy = bx - ax, by - ay
        elen = math.hypot(vx, vy)
        if elen < 0.5:
            continue
        nx, ny = -vy / elen, vx / elen
        if nx * (-0.7) + ny * (-0.7) < 0.0:
            nx, ny = -nx, -ny
        u = max(0.0, min(1.0, (dm_e + 1.45) / 2.9))

        if tier == 1:
            # Hero Central Chamber Cube: Sleek Rose-Champagne + Cold Aqua bimetallic double-bevel frame!
            bev_off = (0.24 if ss < 256 else 0.22) * sf * (0.74 + 0.26 * u)
            t_hero_line = 1 if ss <= 192 else t_bevel_line
            if u > 0.35:
                _draw_aa_line_f(fg_dark_bar, ax, ay, bx, by, (0.42,), thick=max(1, int(round(0.42 * sf))))
            c_hi = col_rose_pearl * (0.48 + 0.38 * u) + col_champagne * 0.54
            c_lo = col_mint_aqua * (0.46 + 0.38 * u) + col_champagne * 0.24
            b_gain = 0.46 + 0.42 * (u ** 1.05)
            _draw_aa_line_f(fg_spec, ax + nx * bev_off, ay + ny * bev_off, bx + nx * bev_off, by + ny * bev_off, tuple(float(c * b_gain) for c in c_hi), thick=t_hero_line)
            _draw_aa_line_f(fg_spec, ax - nx * bev_off, ay - ny * bev_off, bx - nx * bev_off, by - ny * bev_off, tuple(float(c * b_gain * 0.88) for c in c_lo), thick=t_hero_line)
        else:
            # Primary Outer Smoked-Glass Frame: subtle refractive dark bar + sleek cyan/ice edge (lets inner LEDs dominate!)
            bev_off = (0.48 if ss < 256 else 0.44) * sf * (0.68 + 0.34 * u)
            t_outer_line = 1 if ss <= 192 else t_bevel_line
            if u > 0.44:
                _draw_aa_line_f(fg_dark_bar, ax, ay, bx, by, (0.55 * min(1.0, (u - 0.38) * 1.4),), thick=t_bevel_body)
            c_key = col_aqua * (0.55 - 0.20 * u) + col_ice * (0.45 + 0.20 * u)
            c_opp = col_deep_echo * 0.35 + col_mint_aqua * 0.65
            g_key = 0.26 + 0.54 * (u ** 1.15)
            g_opp = 0.18 + 0.42 * (u ** 1.05)
            _draw_aa_line_f(fg_spec, ax + nx * bev_off, ay + ny * bev_off, bx + nx * bev_off, by + ny * bev_off, tuple(float(c * g_key) for c in c_key), thick=t_outer_line)
            _draw_aa_line_f(fg_spec, ax - nx * bev_off, ay - ny * bev_off, bx - nx * bev_off, by - ny * bev_off, tuple(float(c * g_opp) for c in c_opp), thick=t_outer_line)
            if hi_detail and u > 0.58:
                # 3rd inner glass slab refraction hairline + micro chromatic dispersion whisper
                _draw_aa_line_f(fg_spec, ax + nx * (bev_off * 0.34), ay + ny * (bev_off * 0.34), bx + nx * (bev_off * 0.34), by + ny * (bev_off * 0.34), tuple(float(c * 0.26 * u) for c in col_ice), thick=1)
                _draw_aa_line_f(fg_spec, ax - nx * (bev_off * 1.42), ay - ny * (bev_off * 1.42), bx - nx * (bev_off * 1.42), by - ny * (bev_off * 1.42), tuple(float(c * 0.14 * u) for c in col_champagne), thick=1)
                if u > 0.64 and elen > 6.0 * sf:
                    c_vern = tuple(float(c * (0.28 * u)) for c in col_white)
                    v_span = bev_off * 0.72
                    for t_v in (0.25, 0.50, 0.75):
                        px_v = ax + vx * t_v
                        py_v = ay + vy * t_v
                        _draw_aa_line_f(fg_spec, px_v - nx * v_span, py_v - ny * v_span, px_v + nx * v_span, py_v + ny * v_span, c_vern, thick=1)
            if u > 0.60:
                _draw_aa_line_f(fg_spec, ax, ay, bx, by, tuple(float(c * (u - 0.50) * 0.98) for c in col_white), thick=t_bevel_line)

    # Tiny miter corner bevel glints on near outer vertices + crisp cross-facet sparks on high-res
    for k in range(32 if hi_detail else 16):
        uk = max(0.0, min(1.0, (float(depth[k]) + 1.45) / 2.9))
        if uk > 0.55:
            vx_k, vy_k = float(pts[k, 0]), float(pts[k, 1])
            g_col = col_rose_pearl if k >= 16 else col_white
            g_gain = (uk - 0.45) * (0.75 if k >= 16 else 1.1)
            cv2.circle(
                fg_spec,
                (int(round(vx_k * 16.0)), int(round(vy_k * 16.0))),
                max(3, int(round((0.28 if k >= 16 else 0.38) * sf * 16.0))),
                tuple(float(c * g_gain) for c in g_col),
                thickness=-1,
                lineType=cv2.LINE_AA,
                shift=4,
            )
            if hi_detail and uk > 0.72:
                sp_l = (0.70 if k >= 16 else 0.95) * sf
                c_sp = tuple(float(c * (uk - 0.55) * 0.85) for c in g_col)
                _draw_aa_line_f(fg_spec, vx_k - sp_l, vy_k, vx_k + sp_l, vy_k, c_sp, thick=1)
                _draw_aa_line_f(fg_spec, vx_k, vy_k - sp_l, vx_k, vy_k + sp_l, c_sp, thick=1)

    # Apply subtle dark refractive glass tint from foreground struts BEFORE adding crisp foreground bevel seams
    if np.any(fg_dark_bar > 0.01):
        bar_k = np.clip(fg_dark_bar, 0.0, 0.62)[..., None]
        glass_rgb = glass_rgb * (1.0 - bar_k) + (col_abyss[None, None, :] * 0.95) * bar_k

    # Dual-stage optical glass dispersion bloom: tight specular glare + soft volumetric aquamarine scatter!
    bloom_src = fg_spec + echo_buf * 0.52
    spec_tight = cv2.GaussianBlur(bloom_src, (0, 0), sigmaX=max(0.55, 0.55 * sf), sigmaY=max(0.55, 0.55 * sf))
    spec_wide = cv2.GaussianBlur(bloom_src, (0, 0), sigmaX=max(1.2, 1.55 * sf), sigmaY=max(1.2, 1.55 * sf))
    glass_rgb = glass_rgb + fg_spec + spec_tight * 0.30 + spec_wide * 0.22

    # Clean photographic S-curve highlight compression (preserves deep black voids + razor bright specular edges!)
    hdr_lum = glass_rgb
    tone_rgb = hdr_lum / (1.0 + hdr_lum * 0.24)
    np.clip(tone_rgb, 0.0, 1.0, out=tone_rgb)

    # Composite final obsidian crystal inside hull_mask + sleek beveled glass rim (NO heavy cartoon border!)
    rim_glint = np.clip(0.5 + 0.5 * (dx_c * lx_d + dy_c * ly_d), 0.0, 1.0) ** 2
    rim_rgb = col_obsidian[None, None, :] * 0.85 + col_aqua[None, None, :] * (0.28 * rim_glint)[..., None]
    canvas = np.zeros((ss, ss, 4), dtype=np.float32)
    fill_a = np.clip(hull_mask * 0.96, 0.0, 1.0)
    canvas[..., :3] = tone_rgb * hull_mask[..., None] + rim_rgb * outer_rim[..., None]
    canvas[..., 3] = np.clip(fill_a + outer_rim * 0.88, 0.0, 1.0)

    # 5. Razor Clean Optical Vertex Point ONLY at V0 (clean inside hull + crisp on white & dark pages!)
    if tip_idx >= 0:
        vx, vy = float(pts[tip_idx, 0]), float(pts[tip_idx, 1])
        pad = int(round(3.0 * sf)) + 2
        x0, x1 = max(0, int(math.floor(vx)) - pad), min(ss, int(math.ceil(vx)) + pad)
        y0, y1 = max(0, int(math.floor(vy)) - pad), min(ss, int(math.ceil(vy)) + pad)
        if x1 > x0 and y1 > y0:
            dx = gx[y0:y1, x0:x1] - vx
            dy = gy[y0:y1, x0:x1] - vy
            r_v = np.sqrt(dx * dx + dy * dy)
            sl_a = canvas[y0:y1, x0:x1, 3]
            sl_rgb = canvas[y0:y1, x0:x1, :3]
            dot_obs = (1.0 - smoothstep(0.68 * sf, 1.05 * sf, r_v)) * 0.92
            dot_ice = 1.0 - smoothstep(0.32 * sf, 0.70 * sf, r_v)
            dot_pin = 1.0 - smoothstep(0.08 * sf, 0.36 * sf, r_v)
            sl_rgb[:] = sl_rgb * (1.0 - dot_obs[..., None]) + col_obsidian[None, None, :] * dot_obs[..., None]
            sl_rgb[:] = sl_rgb * (1.0 - dot_ice[..., None]) + col_ice[None, None, :] * dot_ice[..., None]
            sl_rgb[:] = sl_rgb * (1.0 - dot_pin[..., None]) + col_white[None, None, :] * dot_pin[..., None]
            sl_a[:] = np.clip(np.maximum(sl_a, dot_obs), 0.0, 1.0)

    im_out = Image.fromarray((np.clip(canvas, 0.0, 1.0) * 255.0).astype(np.uint8))
    return im_out if ss == size else im_out.resize((size, size), Image.Resampling.LANCZOS)


def render_black_hole_cursor(
    size: int,
    mode: str,
    phase: float,
    c_near_np: np.ndarray,
    c_far_np: np.ndarray,
    c_core_np: np.ndarray,
    c_body_np: np.ndarray,
) -> Image.Image:
    """Render an asymmetric Interstellar Gargantua Black Hole with warped accretion disc & photon-cusp pointer."""
    ss = min(512, max(96, size * 2))
    sf = ss / 64.0
    tau = 2.0 * math.pi
    t_ph = (phase % 1.0) * tau
    gx, gy = _get_tesseract_grid(ss)

    is_busy = (mode == "busy")
    if is_busy:
        cx, cy = ss * 0.5, ss * 0.5
        r_eh = 7.6 * sf
        tilt = -0.35 + 0.14 * math.sin(t_ph)
    else:
        cx, cy = 36.5 * sf, 36.5 * sf
        r_eh = 8.3 * sf
        tilt = -0.44 + (0.06 if mode == "hand" else 0.0)

    c_void = np.array([0.014, 0.007, 0.022], dtype=np.float32)
    c_gold = np.clip(c_near_np.astype(np.float32) * 0.35 + np.array([1.00, 0.78, 0.34], dtype=np.float32) * 0.65, 0.0, 1.0)
    c_crimson = np.clip(c_far_np.astype(np.float32) * 0.35 + np.array([0.96, 0.24, 0.04], dtype=np.float32) * 0.65, 0.0, 1.0)
    c_hot = np.clip(c_core_np.astype(np.float32) * 0.35 + np.array([1.00, 0.96, 0.88], dtype=np.float32) * 0.65, 0.0, 1.0)

    dx = gx - cx
    dy = gy - cy
    r_sph = np.sqrt(dx * dx + dy * dy) + 1e-6

    ca, sa = math.cos(tilt), math.sin(tilt)
    dx_d = dx * ca + dy * sa
    dy_d = -dx * sa + dy * ca
    # Relativistic foreshortened accretion disc plane (squash factor 0.27)
    dy_sq = dy_d / 0.27
    r_disc = np.sqrt(dx_d * dx_d + dy_sq * dy_sq) + 1e-6
    ang_d = np.arctan2(dy_sq, dx_d)

    # Keplerian differential rotation: inner rings spin faster than outer rings (integer multiples -> 0 seam!)
    rn = r_disc / r_eh
    spiral = (
        0.52 * (0.5 + 0.5 * np.sin(ang_d * 2.0 + 11.5 / (rn + 0.45) - t_ph * 2.0))
        + 0.48 * (0.5 + 0.5 * np.cos(ang_d * 3.0 - 17.0 / (rn + 0.60) - t_ph))
    )
    disc_rad_prof = np.exp(-(((rn - 1.72) / 0.78) ** 2)) * smoothstep(0.92, 1.24, rn)
    # Relativistic Doppler beaming: approaching upper-left side blazes bright white-gold; receding side shifts molten orange-red
    doppler = np.clip(0.76 - 0.46 * (dx_d / r_disc), 0.28, 1.22)
    disc_int = np.clip(disc_rad_prof * (0.45 + 0.75 * spiral) * doppler, 0.0, 1.25)
    hot_mix = np.clip((doppler - 0.55) * 1.15 * (0.4 + 0.6 * spiral), 0.0, 1.0)[..., None]
    disc_col = c_crimson[None, None, :] * (1.0 - hot_mix) + c_gold[None, None, :] * hot_mix
    disc_col = np.clip(disc_col + c_hot[None, None, :] * (np.maximum(0.0, disc_int - 0.65) * 0.85)[..., None], 0.0, 1.0)

    # Gravitational Lensing Einstein Halo (wraps over top & bottom poles of the event horizon!)
    rsn = r_sph / r_eh
    pole_w = np.clip((np.abs(dy_d) / r_sph) ** 0.72, 0.12, 1.0)
    halo_swirl = 0.5 + 0.5 * np.sin(np.arctan2(dy_d, dx_d) * 3.0 + rsn * 4.5 - t_ph)
    halo_int = np.exp(-(((rsn - 1.16) / 0.34) ** 2)) * pole_w * (0.58 + 0.42 * halo_swirl)
    halo_col = c_crimson * 0.38 + c_gold * 0.62

    canvas = np.zeros((ss, ss, 4), dtype=np.float32)

    def _over(rgb: np.ndarray, a: np.ndarray) -> None:
        m = np.clip(a, 0.0, 1.0)
        inv = 1.0 - m
        canvas[..., :3] = canvas[..., :3] * inv[..., None] + rgb * m[..., None]
        canvas[..., 3] = canvas[..., 3] + (1.0 - canvas[..., 3]) * m

    def _glow(rgb: np.ndarray, a: np.ndarray) -> None:
        g = np.clip(a, 0.0, 1.0)
        canvas[..., :3] = np.clip(canvas[..., :3] + rgb * g[..., None], 0.0, 1.0)
        canvas[..., 3] = np.clip(canvas[..., 3] + g * 0.90, 0.0, 1.0)

    # 1. Dark Space-Corona Backing behind disc & halo (ensures blazing gold-white arcs pop on #ffffff!)
    corona_m = np.clip(np.maximum(disc_int * 1.15, halo_int * 1.15), 0.0, 1.0)
    _over(c_void[None, None, :], smoothstep(0.06, 0.38, corona_m) * 0.92)

    # 2. Back Half of Accretion Disc + Einstein Lensing Halo (behind black hole sphere)
    back_mask = smoothstep(0.14 * r_eh, -0.14 * r_eh, dy_d)
    _glow(halo_col[None, None, :], halo_int * 0.88)
    _glow(disc_col, disc_int * back_mask * 0.95)

    # 3. Solid Pitch-Black Event Horizon Void (#000000) + Razor Blazing Photon Sphere Rim
    eh_mask = 1.0 - smoothstep(r_eh * 0.94, r_eh * 1.04, r_sph)
    _over(np.zeros((1, 1, 3), dtype=np.float32), eh_mask)
    photon_ring = np.exp(-(((r_sph - r_eh * 1.03) / max(0.32, 0.42 * sf)) ** 2))
    _glow(c_hot[None, None, :], photon_ring * 0.96)

    # 4. Front Half of Tilted Accretion Disc sweeping IN FRONT OF the Black Hole!
    front_mask = smoothstep(-0.12 * r_eh, 0.16 * r_eh, dy_d)
    _over(c_void[None, None, :], np.clip(disc_int * front_mask * 1.25, 0.0, 0.82) * eh_mask)
    _glow(disc_col, disc_int * front_mask * 1.05)

    # 5. Relativistic Polar Photon-Jet Spearhead (emerges cleanly from Photon Ring to click tip (15, 15)!)
    if not is_busy:
        tx, ty = 15.0 * sf, 15.0 * sf
        d_jet, t_jet = _sd_seg_param(gx, gy, tx, ty, cx - 6.0 * sf, cy - 6.0 * sf)
        jet_rad = (0.45 + 1.95 * (t_jet ** 1.25)) * sf
        outside_eh = smoothstep(r_eh * 0.95, r_eh * 1.10, r_sph)
        # Dark obsidian contrast sheath + golden inner jet + white-hot relativistic core lance
        jet_rim = (1.0 - smoothstep(jet_rad * 0.80, jet_rad * 1.40, d_jet)) * outside_eh
        jet_gold = (1.0 - smoothstep(jet_rad * 0.34, jet_rad * 0.88, d_jet)) * outside_eh
        jet_core = (1.0 - smoothstep(jet_rad * 0.08, jet_rad * 0.44, d_jet)) * outside_eh
        _over(c_void[None, None, :], jet_rim * 0.95)
        _over(c_gold[None, None, :], jet_gold * 0.92)
        _glow(c_hot[None, None, :], jet_core * 0.98)

        # Tiny 4-point optical photon glint strictly at pointer apex (15, 15)
        dx_t, dy_t = gx - tx, gy - ty
        r2_t = dx_t * dx_t + dy_t * dy_t
        fl_t = np.exp(-((np.minimum(np.abs(dx_t), np.abs(dy_t)) / max(0.18, 0.24 * sf)) ** 2)) * np.exp(-r2_t / ((2.6 * sf) ** 2))
        _glow(c_hot[None, None, :], fl_t * 0.82 + np.exp(-r2_t / max(0.18, (0.50 * sf) ** 2)) * 0.95)

    im_out = Image.fromarray((np.clip(canvas, 0.0, 1.0) * 255.0).astype(np.uint8))
    return im_out if ss == size else im_out.resize((size, size), Image.Resampling.LANCZOS)


def render_violent_prism_frame(
    size: int,
    frame_idx: int,
    n_frames: int,
    mode: str = "arrow",
    cfg: dict | None = None,
    phase_override: float | None = None,
) -> Image.Image:
    if cfg is None:
        cfg = load_config()

    outside_effect = cfg.get("outside_effect", "none")
    eff_kind = outside_effect if mode in ("arrow", "hand", "help") else "none"
    geo = _get_static_geo(size, mode, eff_kind)
    x, y = geo["x"], geo["y"]
    canvas = np.zeros((size, size, 4), dtype=np.float32)

    phase = (phase_override % 1.0) if phase_override is not None else (frame_idx / max(1, n_frames))
    _is_dism_ptr = (cfg.get("border_style") == "dismantle") and (mode in ("arrow", "hand", "help"))
    # Lock interior/specular cycles to exact 1/12 sub-loop so seq-chunk base frames loop with 0.00 seam (zero fractal resets!)
    vis_phase = (phase * 12.0) % 1.0 if _is_dism_ptr else phase
    f_phase = vis_phase if _is_dism_ptr else ((phase * 3.0) % 1.0)
    tau = 2.0 * math.pi
    theta = f_phase * tau
    obsidian = np.array([0.00, 0.00, 0.00], dtype=np.float32)

    c_outline = hex_to_np(cfg["primary_color"])
    c_pattern = hex_to_np(cfg["secondary_color"])
    c_core = hex_to_np(cfg["core_color"])
    c_body = hex_to_np(cfg["body_color"])

    border_style = cfg.get("border_style", "classic")
    b_hex1 = cfg.get("border_color", "") or ""
    b_hex2 = cfg.get("border_color_2", "") or ""
    if b_hex1:
        c_b1 = hex_to_np(b_hex1)
        c_b2 = hex_to_np(b_hex2) if b_hex2 else np.clip(c_b1 * 0.60 + c_core * 0.40, 0.0, 1.0)
        c_border_outer = np.clip(c_b1 * 0.22, 0.0, 1.0)
        c_border_neon = np.clip(c_b1 * 0.72 + c_b2 * 0.28, 0.0, 1.0)
    else:
        # Exact classic Cyber Prism / Celestial Nebula border colors
        c_border_outer = np.clip(c_pattern * 0.24, 0.0, 1.0)
        c_border_neon = np.clip(c_pattern * 0.62 + c_core * 0.38, 0.0, 1.0)
        c_b1 = c_border_neon
        c_b2 = np.clip(c_outline * 0.72 + c_core * 0.28, 0.0, 1.0)

    raw_inside = cfg.get("inside_colors") or []
    inside_palette = (
        np.stack([hex_to_np(h) for h in raw_inside], axis=0)
        if isinstance(raw_inside, (list, tuple)) and len(raw_inside) >= 2
        else None
    )
    pattern = cfg.get("pattern", "prism")
    color_field_generic = np.mod((x * 0.85 + y * 0.95) + 0.14 * np.sin((x - y) * 9.0 + phase * tau), 1.0).astype(np.float32)

    # I-BEAM
    if mode == "ibeam":
        d_struct = geo["d_struct"]
        canvas = alpha_over(canvas, c_border_outer, (1.0 - smoothstep(0.016, 0.028, d_struct - 0.014)) * 0.99)
        bar_fill = 1.0 - smoothstep(0.010, 0.016, d_struct)
        wire, facet = compute_interior_pattern(x, y, 0.50, 0.50, f_phase, theta, pattern)
        bar_rgb = compose_interior_rgb(c_body, c_pattern, c_core, wire, facet, pattern, palette=inside_palette, color_field=color_field_generic, phase=phase)
        canvas = alpha_over(canvas, bar_rgb, bar_fill * 0.99)
        bevel = 1.0 - smoothstep(0.005, 0.011, np.abs(d_struct - 0.014))
        canvas = additive_glow(canvas, c_border_neon, bevel * 0.98)
        shine = np.exp(-(((y - (phase * 1.85 - 0.45)) / 0.065) ** 2))
        canvas = additive_glow(canvas, c_core, shine * (d_struct < 0.020) * 0.65)
        return Image.fromarray((np.clip(canvas, 0.0, 1.0) * 255.0).astype(np.uint8))

    # BUSY
    if mode == "busy":
        if border_style == "hypercube_4d":
            return render_hypercube_4d_cursor(size, "busy", phase, c_border_neon, c_outline, c_core, c_body)
        if border_style == "experimental_mirror":
            return render_experimental_mirror_cursor(size, "busy", phase, c_border_neon, c_outline, c_core, c_body)
        if border_style == "experimental_mirror_v2":
            return render_experimental_v2_cursor(size, "busy", phase, c_border_neon, c_outline, c_core, c_body)
        if border_style == "experimental_mirror_v3":
            return render_experimental_v3_cursor(size, "busy", phase, c_border_neon, c_outline, c_core, c_body)
        if border_style == "experimental_photo":
            return render_photo_cutout_cursor(size)
        if border_style == "replica_mirror":
            return render_replica_animated_cursor(size, "busy", phase, c_border_neon, c_outline, c_core, c_body)
        if border_style == "event_horizon":
            return render_black_hole_cursor(size, "busy", phase, c_border_neon, c_outline, c_core, c_body)
        cx, cy = 0.50, 0.50
        dx, dy = x - cx, y - cy
        r = np.sqrt(dx * dx + dy * dy) + 1e-8
        ang = np.arctan2(dy, dx)
        saw_wave = ((ang - theta * 2.0) * 6.0 / tau) % 1.0
        d_saw = np.abs(r - (0.23 + 0.11 * saw_wave))
        canvas = alpha_over(canvas, c_border_outer, (1.0 - smoothstep(0.018, 0.036, np.minimum(d_saw, r - 0.21))) * 0.98)
        wire, facet = compute_interior_pattern(x, y, cx, cy, f_phase, theta, pattern)
        disc_rgb = compose_interior_rgb(c_body, c_pattern, c_core, wire, facet, pattern, palette=inside_palette, color_field=color_field_generic, phase=phase)
        canvas = alpha_over(canvas, disc_rgb, (1.0 - smoothstep(0.19, 0.23, r)) * 0.99)
        canvas = additive_glow(canvas, c_border_neon, (1.0 - smoothstep(0.005, 0.012, d_saw)) * 0.96)
        shine = np.exp(-((((x + y) * 0.5 - (phase * 1.85 - 0.45)) / 0.070) ** 2))
        canvas = additive_glow(canvas, c_core, shine * (r < 0.36) * 0.55)
        return Image.fromarray((np.clip(canvas, 0.0, 1.0) * 255.0).astype(np.uint8))

    # CROSSHAIR
    if mode == "crosshair":
        d_struct = geo["d_struct"]
        canvas = alpha_over(canvas, c_border_outer, (1.0 - smoothstep(0.014, 0.028, d_struct - 0.010)) * 0.99)
        fill = 1.0 - smoothstep(0.008, 0.015, d_struct)
        canvas = alpha_over(canvas, c_body * 0.7 + c_pattern * 0.3, fill * 0.99)
        bevel = 1.0 - smoothstep(0.004, 0.010, np.abs(d_struct - 0.010))
        canvas = additive_glow(canvas, c_border_neon, bevel * 0.98)
        return Image.fromarray((np.clip(canvas, 0.0, 1.0) * 255.0).astype(np.uint8))

    # RESIZE / MOVE / UPARROW / PEN
    if mode in ("sizens", "sizewe", "sizenwse", "sizenesw", "sizeall", "uparrow", "pen"):
        sd_shape = geo["sd_shape"]
        canvas = alpha_over(canvas, c_border_outer, (1.0 - smoothstep(0.014, 0.026, sd_shape)) * 0.99)
        body_a = 1.0 - smoothstep(-0.003, 0.004, sd_shape)
        wire, facet = compute_interior_pattern(x, y, 0.50, 0.50, f_phase, theta, pattern, sd_shape)
        body_rgb = compose_interior_rgb(c_body, c_pattern, c_core, wire, facet, pattern, palette=inside_palette, color_field=color_field_generic, phase=phase)
        canvas = alpha_over(canvas, body_rgb, body_a * 0.99)
        edge_glow = 1.0 - smoothstep(0.006, 0.014, np.abs(sd_shape))
        canvas = additive_glow(canvas, c_border_neon, edge_glow * 0.99)
        shine = np.exp(-((((x + y) * 0.5 - (phase * 1.85 - 0.45)) / 0.065) ** 2))
        canvas = additive_glow(canvas, c_core, shine * (sd_shape < 0.009) * 0.60)
        return Image.fromarray((np.clip(canvas, 0.0, 1.0) * 255.0).astype(np.uint8))

    # NO (Forbidden)
    if mode == "no":
        sd_shape = geo["sd_shape"]
        canvas = alpha_over(canvas, obsidian, (1.0 - smoothstep(0.014, 0.026, sd_shape)) * 0.99)
        body_a = 1.0 - smoothstep(-0.003, 0.004, sd_shape)
        c_warn = np.array([1.00, 0.24, 0.45], dtype=np.float32)
        canvas = alpha_over(canvas, np.array([0.08, 0.01, 0.03], dtype=np.float32) + c_warn * 0.35, body_a * 0.99)
        edge_glow = 1.0 - smoothstep(0.006, 0.013, np.abs(sd_shape))
        canvas = additive_glow(canvas, c_warn * 0.70 + c_core * 0.30, edge_glow * 0.99)
        return Image.fromarray((np.clip(canvas, 0.0, 1.0) * 255.0).astype(np.uint8))

    # ARROW, HAND, HELP
    sd_blade = geo["sd_blade"]
    verts = geo["verts"]
    core_cx, core_cy = geo["core_cx"], geo["core_cy"]
    preset_id = cfg.get("preset", "")

    addon_helpers = {
        "smoothstep": smoothstep,
        "sd_segment": sd_segment,
        "sd_polygon": sd_polygon,
        "alpha_over": alpha_over,
        "additive_glow": additive_glow,
        "midpoint_lightning": midpoint_lightning,
        "chrono_mode": cfg.get("_chrono_mode", "normal"),
    }
    active_addons = [] if is_standalone_shape_cfg(cfg) else [a for a in (cfg.get("addons") or []) if a and a != "none"]
    eff_vis, eff_f, x_pat, y_pat, sd_eff, addon_state = apply_addon_physics(
        active_addons, mode, x, y, sd_blade, vis_phase, f_phase, tau, geo, addon_helpers
    )
    eff_theta = eff_f * tau

    # 0. OUTSIDE EFFECTS & EXCLUSIVE UNDER-BLADE THEME SIGNATURE
    border_fade = (
        smoothstep(0.01, 0.09, x)
        * smoothstep(0.01, 0.09, 1.0 - x)
        * smoothstep(0.01, 0.09, y)
        * smoothstep(0.01, 0.09, 1.0 - y)
    )

    # Exclusive theme-only background signature (skipped for Cyber Prism & Celestial Nebula)
    canvas = render_theme_signature(
        canvas, preset_id, x, y, sd_blade, verts, core_cx, core_cy,
        phase, theta, frame_idx, border_fade, c_b1, c_b2, c_core, layer="under",
    )

    if outside_effect == "celestial_cosmos":
        render_synergy_outside(
            canvas, preset_id, outside_effect, mode, x, y, sd_blade, verts,
            phase, theta, frame_idx, border_fade, c_outline, c_pattern, c_core,
        )

    for addon_id in active_addons:
        canvas = render_addon_under(
            canvas, addon_id, mode, x, y, sd_blade, verts,
            vis_phase, tau, border_fade, c_outline, c_pattern, c_core, geo, obsidian, addon_state, addon_helpers,
        )

    # STANDALONE IRREGULAR POINTER SHAPES (4D Tesseract, Black Hole Singularity) — skip flat triangle polygon!
    if border_style == "hypercube_4d":
        hc_im = render_hypercube_4d_cursor(size, mode, phase, c_border_neon, c_outline, c_core, c_body)
        hc_arr = np.asarray(hc_im, dtype=np.float32) / 255.0
        canvas = alpha_over(canvas, hc_arr[..., :3], hc_arr[..., 3])
    elif border_style == "experimental_mirror":
        em_im = render_experimental_mirror_cursor(size, mode, phase, c_border_neon, c_outline, c_core, c_body)
        em_arr = np.asarray(em_im, dtype=np.float32) / 255.0
        canvas = alpha_over(canvas, em_arr[..., :3], em_arr[..., 3])
    elif border_style == "experimental_mirror_v2":
        em2_im = render_experimental_v2_cursor(size, mode, phase, c_border_neon, c_outline, c_core, c_body)
        em2_arr = np.asarray(em2_im, dtype=np.float32) / 255.0
        canvas = alpha_over(canvas, em2_arr[..., :3], em2_arr[..., 3])
    elif border_style == "experimental_mirror_v3":
        em3_im = render_experimental_v3_cursor(size, mode, phase, c_border_neon, c_outline, c_core, c_body)
        em3_arr = np.asarray(em3_im, dtype=np.float32) / 255.0
        canvas = alpha_over(canvas, em3_arr[..., :3], em3_arr[..., 3])
    elif border_style == "experimental_photo":
        ep_im = render_photo_cutout_cursor(size)
        ep_arr = np.asarray(ep_im, dtype=np.float32) / 255.0
        canvas = alpha_over(canvas, ep_arr[..., :3], ep_arr[..., 3])
    elif border_style == "replica_mirror":
        rep_im = render_replica_animated_cursor(size, mode, phase, c_border_neon, c_outline, c_core, c_body)
        rep_arr = np.asarray(rep_im, dtype=np.float32) / 255.0
        canvas = alpha_over(canvas, rep_arr[..., :3], rep_arr[..., 3])
    elif border_style == "event_horizon":
        bh_im = render_black_hole_cursor(size, mode, phase, c_border_neon, c_outline, c_core, c_body)
        bh_arr = np.asarray(bh_im, dtype=np.float32) / 255.0
        canvas = alpha_over(canvas, bh_arr[..., :3], bh_arr[..., 3])
    else:
        # 1-3. Interior Pattern (2-4 color multi-tone or classic) + Pattern Synergy + Styled Perimeter Border
        body_alpha = 1.0 - smoothstep(-0.003, 0.004, sd_eff)
        wire, facet = compute_interior_pattern(x_pat, y_pat, core_cx, core_cy, eff_f, eff_theta, pattern, sd_eff, verts=verts)
        _pat_syn, wire, facet, syn_core_boost = apply_synergy_pattern(
            preset_id, pattern, x_pat, y_pat, core_cx, core_cy, eff_f, eff_theta, wire, facet
        )
        rim_sep = smoothstep(0.006, 0.022, -sd_eff)
        irid_grad = np.clip((x_pat * 0.65 + y_pat * 0.85 - 0.12) * 1.25, 0.0, 1.0)
        ang_blade = np.arctan2(y_pat - core_cy, x_pat - core_cx) / tau
        color_field = np.mod((x_pat * 0.95 + y_pat * 0.85) + 0.18 * np.sin(ang_blade * tau * 2.0 + eff_vis * tau), 1.0).astype(np.float32)
        body_rgb = compose_interior_rgb(
            c_body,
            c_pattern,
            c_core,
            wire * rim_sep,
            facet * rim_sep,
            pattern,
            c_accent=c_outline,
            grad_map=irid_grad,
            palette=inside_palette,
            color_field=color_field,
            phase=eff_vis,
        )
        if syn_core_boost is not None:
            body_rgb = np.clip(body_rgb + c_core * (syn_core_boost * rim_sep)[..., None] * 0.65, 0.0, 1.0)
        body_rgb, body_alpha = apply_addon_body_mod(body_rgb, body_alpha, addon_state, c_outline, c_pattern, c_core)
        canvas = render_styled_border(
            canvas,
            x_pat,
            y_pat,
            sd_eff,
            geo["perim_u"],
            geo["d_tip"],
            body_rgb,
            body_alpha,
            c_border_outer,
            c_border_neon,
            c_b1,
            c_b2,
            c_core,
            c_outline,
            irid_grad,
            border_style,
            phase if border_style == "dismantle" else eff_vis,
            eff_theta,
            frame_idx,
            border_fade,
            verts=verts,
        )

        # 4. Graceful Specular Shine Sweep (paused during Dismantle's WCS split & Cleave stillness/detonation!)
        _t_dism = phase * 10.0
        if not (border_style == "dismantle" and ((0.35 <= _t_dism <= 2.48) or (4.60 <= _t_dism <= 7.45))):
            proj = (x_pat - 0.04) * 0.707 + (y_pat - 0.04) * 0.707
            shine_pos = eff_vis * 1.85 - 0.45
            shine_w = 0.11 if border_style == "dismantle" else 0.055
            shine_amp = 0.16 if border_style == "dismantle" else 0.58
            shine_band = np.exp(-(((proj - shine_pos) / shine_w) ** 2))
            canvas = additive_glow(canvas, c_core * 0.75 + c_border_neon * 0.25, shine_band * (sd_eff < 0.008) * shine_amp)

    # 5. Exclusive Theme-Only Foreground Signature Effect (skipped for Cyber Prism & Celestial Nebula)
    canvas = render_theme_signature(
        canvas, preset_id, x, y, sd_blade, verts, core_cx, core_cy,
        phase, theta, frame_idx, border_fade, c_b1, c_b2, c_core, layer="over",
    )

    for addon_id in active_addons:
        canvas = render_addon_over(
            canvas, addon_id, mode, x, y, sd_eff, verts,
            vis_phase, tau, border_fade, c_outline, c_pattern, c_core, geo, addon_state, addon_helpers,
        )

    # Help badge: glowing bubble + bold "?" glyph
    if mode == "help":
        d_q = geo["d_q"]
        d_b = geo["d_bubble"]
        inside_b = 1.0 - smoothstep(-0.004, 0.004, d_b)
        pulse_h = 0.85 + 0.15 * math.sin(phase * tau * 2.0)
        # dark backing disc so the badge reads on white and dark screens
        canvas = alpha_over(canvas, obsidian, (1.0 - smoothstep(0.010, 0.034, d_b)) * 0.97)
        # tinted interior using the theme pattern color
        canvas = alpha_over(canvas, c_body * 0.55 + c_pattern * 0.20, inside_b * 0.95)
        # neon ring with a sweeping sparkle
        ring = 1.0 - smoothstep(0.004, 0.013, np.abs(d_b + 0.006))
        ang_b = np.arctan2(y - geo["q_cy"], x - geo["q_cx"])
        dang = np.abs(((ang_b - phase * tau + math.pi) % tau) - math.pi)
        sweep = np.exp(-((dang / 0.55) ** 2))
        canvas = additive_glow(canvas, c_border_neon, ring * (0.60 + 0.40 * sweep) * pulse_h * 0.98)
        canvas = additive_glow(canvas, c_core, ring * sweep * 0.60)
        # outer halo
        canvas = additive_glow(canvas, c_pattern, np.exp(-((np.maximum(d_b, 0.0) / 0.030) ** 1.6)) * (d_b > 0.0) * 0.30 * pulse_h)
        # bold "?" glyph
        canvas = alpha_over(canvas, c_border_outer, (1.0 - smoothstep(0.020, 0.032, d_q)) * inside_b * 0.99)
        canvas = alpha_over(canvas, np.clip(c_core * 0.85 + c_border_neon * 0.15, 0.0, 1.0), (1.0 - smoothstep(0.011, 0.019, d_q)) * inside_b * 0.99)
        canvas = additive_glow(canvas, c_border_neon, np.exp(-((d_q / 0.030) ** 2)) * inside_b * 0.35)

    rgba = (np.clip(canvas, 0.0, 1.0) * 255.0).astype(np.uint8)
    return Image.fromarray(rgba)


def render_preview_cursor_frames(cfg: dict, n_frames: int = 24) -> list[Image.Image]:
    """Render exact 64x64 cursor frames (2x supersampled from 128x128) for live Studio preview."""
    sharpen = ImageFilter.UnsharpMask(radius=0.5, percent=65, threshold=2)
    frames = []
    for i in range(n_frames):
        im128 = render_violent_prism_frame(128, i, n_frames, mode="arrow", cfg=cfg)
        frames.append(im128.resize((64, 64), Image.Resampling.LANCZOS).filter(sharpen))
    return frames


def save_transparent_gif(frames: list[Image.Image], path: str, duration_ms: int = 28):
    gif_frames = []
    for im in frames:
        rgba = np.array(im)
        alpha = rgba[..., 3]
        rgb_im = Image.fromarray(rgba[..., :3]).quantize(
            colors=255, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE
        )
        pal = rgb_im.getpalette()
        pal = pal[: 255 * 3] + [0, 0, 0] * (256 - len(pal) // 3)
        arr = np.array(rgb_im, dtype=np.uint8)
        arr[alpha < 48] = 255
        out_im = Image.fromarray(arr)
        out_im.putpalette(pal)
        out_im.info["transparency"] = 255
        gif_frames.append(out_im)

    gif_frames[0].save(
        path,
        save_all=True,
        append_images=gif_frames[1:],
        duration=duration_ms,
        loop=0,
        disposal=2,
        transparency=255,
    )


def build_cur_bytes(im: Image.Image, hotspot_x: int, hotspot_y: int) -> bytes:
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    png_data = buf.getvalue()
    w, h = im.size
    wb = w if w < 256 else 0
    hb = h if h < 256 else 0
    icondir = struct.pack("<HHH", 0, 2, 1)
    entry = struct.pack("<BBBBHHII", wb, hb, 0, 0, hotspot_x, hotspot_y, len(png_data), 22)
    return icondir + entry + png_data


def save_ani(
    frames: list[Image.Image],
    path: str,
    hotspot_x: int,
    hotspot_y: int,
    jif_rate: int = 2,
    seq: list[int] | None = None,
    rates: list[int] | None = None,
):
    n_frames = len(frames)
    n_steps = len(seq) if seq is not None else n_frames
    flags = 3 if seq is not None else 1  # AF_ICON (1) | AF_SEQUENCE (2)
    anih_data = struct.pack("<9I", 36, n_frames, n_steps, 0, 0, 0, 0, jif_rate, flags)
    anih_chunk = b"anih" + struct.pack("<I", len(anih_data)) + anih_data

    extra_chunks = bytearray()
    if rates is not None:
        rate_data = struct.pack(f"<{len(rates)}I", *rates)
        extra_chunks += b"rate" + struct.pack("<I", len(rate_data)) + rate_data
    if seq is not None:
        seq_data = struct.pack(f"<{len(seq)}I", *seq)
        extra_chunks += b"seq " + struct.pack("<I", len(seq_data)) + seq_data

    icon_chunks = bytearray()
    for im in frames:
        cur = build_cur_bytes(im, hotspot_x, hotspot_y)
        icon_chunks += b"icon" + struct.pack("<I", len(cur)) + cur
        if len(cur) % 2 == 1:
            icon_chunks += b"\x00"

    fram_body = b"fram" + bytes(icon_chunks)
    list_chunk = b"LIST" + struct.pack("<I", len(fram_body)) + fram_body
    acon_body = b"ACON" + anih_chunk + bytes(extra_chunks) + list_chunk
    riff = b"RIFF" + struct.pack("<I", len(acon_body)) + acon_body

    tmp_path = f"{path}.{os.getpid()}.tmp"
    with open(tmp_path, "wb") as f:
        f.write(riff)
    os.replace(tmp_path, path)


def _build_dismantle_ani_plan(mode: str) -> tuple[list[float], list[int] | None, list[int] | None]:
    """Build a constant-30-FPS (jif_rate=2, 300 steps = 10.00s exact!) Windows .ani seq plan
    using <=199 unique frames so win32k stays lag-free while keeping normal 10.0s speed."""
    if mode != "arrow":
        base_phases = [((75 + k) / 300.0) % 1.0 for k in range(25)]
        return base_phases, None, None

    sample_phases: list[float] = []
    seq: list[int] = []

    # 1) Base Pure-Dismantle loop D (indices 0..24 = steps 75..99)
    for k in range(25):
        sample_phases.append(((75 + k) / 300.0) % 1.0)

    def _add_steps(start_step: int, count: int):
        for s in range(start_step, start_step + count):
            idx = len(sample_phases)
            sample_phases.append((s / 300.0) % 1.0)
            seq.append(idx)

    # 2) Act 1 WCS: steps 0..74 (0.00s -> 2.50s)
    _add_steps(0, 75)
    # 3) Pure Dismantle Frenzy: steps 75..124 -> reuse D[0..24] x2
    for _ in range(2):
        seq.extend(range(25))
    # 4) Act 2 Dramatic 22-Cleave sequence: steps 125..223 (99 frames -> total 199 unique frames < 200!)
    _add_steps(125, 99)
    seq.append(0)
    # 5) Pure Dismantle Frenzy: steps 225..299 -> reuse D[0..24] x3
    for _ in range(3):
        seq.extend(range(25))

    return sample_phases, seq, None


def save_frame0_preview(cfg: dict, out_path: str):
    w, h = 680, 220
    modes = ["arrow", "hand", "ibeam", "busy"]
    img = Image.new("RGB", (w, h), (255, 255, 255))
    img.paste(Image.new("RGB", (w // 2, h), (8, 10, 16)), (w // 2, 0))
    for col_offset in (0, w // 2):
        for idx, m in enumerate(modes):
            im = render_violent_prism_frame(128, 0, 36, mode=m, cfg=cfg).resize((76, 76), Image.Resampling.LANCZOS)
            img.paste(im, (col_offset + 12 + idx * 80, 72), im)
    img.save(out_path)


def _get_dpi_scale() -> float:
    try:
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
        return max(1.0, ctypes.windll.user32.GetDpiForSystem() / 96.0)
    except Exception:
        return 1.0


def _render_and_save_variants(
    variants: list[tuple[str, tuple[int, int]]],
    cfg: dict,
    fast: bool,
    progress_cb=None,
):
    sharpen = ImageFilter.UnsharpMask(radius=0.5, percent=65, threshold=2)

    def _plan_for_mode(mode: str):
        seq_plan: list[int] | None = None
        rate_plan: list[int] | None = None
        phase_plan: list[float] | None = None
        if fast:
            if mode in ("arrow", "hand", "help"):
                if cfg.get("preset") == "celestial_nebula" and cfg.get("outside_effect") == "celestial_cosmos":
                    n_frames, jif_rate = 180, 1
                elif cfg.get("border_style") == "dismantle":
                    phase_plan, seq_plan, rate_plan = _build_dismantle_ani_plan(mode)
                    n_frames, jif_rate = len(phase_plan), 2
                elif cfg.get("border_style") == "prism_refract":
                    n_frames = 120 if mode == "arrow" else 60
                    jif_rate = 1
                elif cfg.get("border_style") == "experimental_photo":
                    n_frames, jif_rate = 1, 60
                elif cfg.get("border_style") == "replica_mirror":
                    n_frames = 120 if mode == "arrow" else 45
                    jif_rate = 1
                elif cfg.get("border_style") in ("hypercube_4d", "experimental_mirror", "experimental_mirror_v2", "experimental_mirror_v3", "event_horizon"):
                    n_frames = 90 if mode == "arrow" else 45
                    jif_rate = 1  # Buttery 60 FPS 1.5s cycle, ~2x faster build!
                elif any(a in ("chrono_pendulum", "frost_crystal", "shrine_torii", "orbital_satellites") for a in (cfg.get("addons") or [])):
                    n_frames = 120 if mode == "arrow" else 60
                    jif_rate = 1
                else:
                    n_frames, jif_rate = 90, 1
            elif mode in ("busy", "ibeam"):
                if cfg.get("border_style") == "experimental_photo" and mode == "busy":
                    n_frames, jif_rate = 1, 60
                elif cfg.get("border_style") == "replica_mirror" and mode == "busy":
                    n_frames, jif_rate = 45, 1
                elif cfg.get("border_style") in ("hypercube_4d", "experimental_mirror", "experimental_mirror_v2", "experimental_mirror_v3", "event_horizon") and mode == "busy":
                    n_frames, jif_rate = 45, 1
                else:
                    n_frames, jif_rate = 60, 1
            else:
                n_frames, jif_rate = 30, 2
        else:
            n_frames, jif_rate = 108, 2
        return n_frames, jif_rate, phase_plan, seq_plan, rate_plan

    plans = [(mode, hx, hy, *_plan_for_mode(mode)) for mode, (hx, hy) in variants]
    total_frames = max(1, sum(p[3] for p in plans))
    done_frames = 0

    for mode, hx, hy, n_frames, jif_rate, phase_plan, seq_plan, rate_plan in plans:

        target_size = max(24, min(192, int(cfg.get("cursor_size", 32))))
        ani_px = max(32, min(256, int(round(target_size * _get_dpi_scale()))))
        direct_4d = cfg.get("border_style") in ("hypercube_4d", "experimental_mirror", "experimental_mirror_v2", "experimental_mirror_v3", "experimental_photo", "replica_mirror", "event_horizon") and (mode in ("arrow", "hand", "help", "busy"))
        render_px = ani_px if direct_4d else (64 if ani_px <= 48 else (96 if ani_px <= 96 else (128 if ani_px <= 128 else 256)))
        shx = max(0, min(ani_px - 1, round(hx * ani_px / 64.0)))
        shy = max(0, min(ani_px - 1, round(hy * ani_px / 64.0)))

        # Pre-warm static geometry cache on main thread, then render all frames in parallel (NumPy releases GIL!)
        eff_kind = cfg.get("outside_effect", "none") if mode in ("arrow", "hand", "help") else "none"
        _get_static_geo(render_px, mode, eff_kind)
        workers = min(12, max(4, os.cpu_count() or 4))

        def _render_one(idx: int) -> Image.Image:
            p_ov = phase_plan[idx] if phase_plan is not None else None
            im_src = render_violent_prism_frame(render_px, idx, n_frames, mode=mode, cfg=cfg, phase_override=p_ov)
            if ani_px == render_px:
                return im_src
            out = im_src.resize((ani_px, ani_px), Image.Resampling.LANCZOS)
            return out.filter(sharpen) if ani_px <= 96 else out

        with ThreadPoolExecutor(max_workers=workers) as ex:
            cur_frames = []
            for im_res in ex.map(_render_one, range(n_frames)):
                cur_frames.append(im_res)
                done_frames += 1
                if progress_cb is not None and (done_frames % 3 == 0 or done_frames == total_frames):
                    progress_cb(done_frames, total_frames)

        if not fast and mode in ("arrow", "hand", "ibeam", "busy"):
            hi_frames = [
                render_violent_prism_frame(256, i, n_frames, mode=mode, cfg=cfg)
                for i in range(n_frames)
            ]
            save_transparent_gif(hi_frames, os.path.join(OUT_DIR, f"cyber_prism_{mode}_256.gif"), duration_ms=28)
            save_transparent_gif(cur_frames, os.path.join(OUT_DIR, f"cyber_prism_{mode}_64.gif"), duration_ms=28)

        ani_path = os.path.join(OUT_DIR, f"cyber_prism_{mode}.ani")
        save_ani(cur_frames, ani_path, hotspot_x=shx, hotspot_y=shy, jif_rate=jif_rate, seq=seq_plan, rates=rate_plan)


def build_primary_pointers(cfg: dict | None = None, progress_cb=None):
    """Fastest possible build of the primary arrow pointer -> applies immediately."""
    if cfg is None:
        cfg = load_config()
    ptr_hx, ptr_hy = get_pointer_hotspot(cfg)
    _render_and_save_variants(
        [("arrow", (ptr_hx, ptr_hy))],
        cfg,
        fast=True,
        progress_cb=progress_cb,
    )


def build_secondary_cursors(cfg: dict | None = None, progress_cb=None):
    """Build remaining 12 cursors (help, ibeam, busy, resize, etc.) + frame0 preview."""
    if cfg is None:
        cfg = load_config()
    ptr_hx, ptr_hy = get_pointer_hotspot(cfg)
    _render_and_save_variants(
        [
            ("help", (ptr_hx, ptr_hy)),
            ("pen", (8, 8)),
            ("ibeam", (32, 32)),
            ("busy", (32, 32)),
            ("crosshair", (32, 32)),
            ("sizens", (32, 32)),
            ("sizewe", (32, 32)),
            ("sizenwse", (32, 32)),
            ("sizenesw", (32, 32)),
            ("sizeall", (32, 32)),
            ("uparrow", (32, 6)),
            ("no", (32, 32)),
        ],
        cfg,
        fast=True,
        progress_cb=progress_cb,
    )
    save_frame0_preview(cfg, os.path.join(OUT_DIR, "preview_frame0.png"))


def build_chrono_anomaly_arrows(cfg: dict, cancel_cb=None):
    """Pre-render rewind, overdrive, and dilate Chronoweave pointer .ani files for instant runtime swaps."""
    chrono_dir = os.path.join(OUT_DIR, "active_cursors", "chrono_variants")
    os.makedirs(chrono_dir, exist_ok=True)
    target_size = max(24, min(192, int(cfg.get("cursor_size", 32))))
    ani_px = max(32, min(256, int(round(target_size * _get_dpi_scale()))))
    direct_4d = (cfg.get("border_style") in ("hypercube_4d", "experimental_mirror", "experimental_mirror_v2", "experimental_mirror_v3", "experimental_photo", "replica_mirror"))
    render_px = ani_px if direct_4d else (64 if ani_px <= 48 else (96 if ani_px <= 96 else (128 if ani_px <= 128 else 256)))
    hx, hy = get_pointer_hotspot(cfg)
    shx = max(0, min(ani_px - 1, round(hx * ani_px / 64.0)))
    shy = max(0, min(ani_px - 1, round(hy * ani_px / 64.0)))
    sharpen = ImageFilter.UnsharpMask(radius=0.5, percent=65, threshold=2)
    eff_kind = cfg.get("outside_effect", "none")
    _get_static_geo(render_px, "arrow", eff_kind)
    workers = min(8, max(4, os.cpu_count() or 4))

    for cmode, n_f, j_rate in [("rewind", 25, 2), ("overdrive", 25, 1), ("dilate", 25, 6)]:
        if cancel_cb and cancel_cb():
            return
        c_var = dict(cfg)
        c_var["_chrono_mode"] = cmode

        def _r_var(idx: int, cv=c_var, nf=n_f) -> Image.Image:
            im = render_violent_prism_frame(render_px, idx, nf, mode="arrow", cfg=cv)
            if ani_px == render_px:
                return im
            out = im.resize((ani_px, ani_px), Image.Resampling.LANCZOS)
            return out.filter(sharpen) if ani_px <= 96 else out

        with ThreadPoolExecutor(max_workers=workers) as ex:
            frames = list(ex.map(_r_var, range(n_f)))
        if cancel_cb and cancel_cb():
            return
        save_ani(frames, os.path.join(chrono_dir, f"arrow_{cmode}.ani"), hotspot_x=shx, hotspot_y=shy, jif_rate=j_rate)


def build_all_cursors(cfg: dict | None = None, fast: bool = False):
    if cfg is None:
        cfg = load_config()

    ptr_hx, ptr_hy = get_pointer_hotspot(cfg)
    variants = [
        ("arrow", (ptr_hx, ptr_hy)),
        ("hand", (ptr_hx, ptr_hy)),
        ("help", (ptr_hx, ptr_hy)),
        ("pen", (8, 8)),
        ("ibeam", (32, 32)),
        ("busy", (32, 32)),
        ("crosshair", (32, 32)),
        ("sizens", (32, 32)),
        ("sizewe", (32, 32)),
        ("sizenwse", (32, 32)),
        ("sizenesw", (32, 32)),
        ("sizeall", (32, 32)),
        ("uparrow", (32, 6)),
        ("no", (32, 32)),
    ]
    _render_and_save_variants(variants, cfg, fast=fast)
    save_frame0_preview(cfg, os.path.join(OUT_DIR, "preview_frame0.png"))


def main():
    fast = "--fast" in sys.argv
    build_all_cursors(fast=fast)


if __name__ == "__main__":
    main()
