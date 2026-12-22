import math
import cv2
import numpy as np
from PIL import Image


def _build_replica_geometry():
    """Build calibrated 1:1 physical HyperCube sculpture geometry in [-1, 1]^3."""
    cube_v = np.array(
        [[1.0 if (i & (1 << b)) else -1.0 for b in range(3)] for i in range(8)],
        dtype=np.float32,
    )
    cube_e = [(i, j) for i in range(8) for j in range(i + 1, 8) if bin(i ^ j).count("1") == 1]

    a_list = []
    b_list = []
    col_list = []
    rad_list = []

    # 1. Outer glass mitered seams (0..11) — crisp icy-aquamarine crystal bevels
    for i, j in cube_e:
        a_list.append(cube_v[i] * 0.995)
        b_list.append(cube_v[j] * 0.995)
        col_list.append([0.14, 0.72, 0.92])
        rad_list.append(0.013)

    # 2. 8 Outer corner acrylic/steel beams (12..19) — electric turquoise/aquamarine glass rods
    for k in range(8):
        a_list.append(cube_v[k] * 0.33)
        b_list.append(cube_v[k] * 0.995)
        col_list.append([0.24, 0.84, 0.98])
        rad_list.append(0.032)

    # 3. Inner Tesseract Cage (20..31) — ±0.33 ice-white with cyan/lavender shimmer
    for i, j in cube_e:
        a_list.append(cube_v[i] * 0.33)
        b_list.append(cube_v[j] * 0.33)
        col_list.append([0.78, 0.92, 1.00])
        rad_list.append(0.022)

    # 4. 8 Inner Tesseract Connectors (32..39) — ±0.135 -> ±0.33 rose-lavender / ice-white LEDs
    for k in range(8):
        a_list.append(cube_v[k] * 0.135)
        b_list.append(cube_v[k] * 0.33)
        col_list.append([1.00, 0.80, 0.94])
        rad_list.append(0.018)

    # 5. Central Heart Core Cube (40..51) — ±0.135 hot champagne-rose/pink LED core
    for i, j in cube_e:
        a_list.append(cube_v[i] * 0.135)
        b_list.append(cube_v[j] * 0.135)
        col_list.append([1.00, 0.68, 0.82])
        rad_list.append(0.017)

    a_arr = np.array(a_list, dtype=np.float32)
    b_arr = np.array(b_list, dtype=np.float32)
    v_arr = b_arr - a_arr
    vv_arr = np.sum(v_arr * v_arr, axis=1).astype(np.float32)
    col_arr = np.array(col_list, dtype=np.float32)
    rad_arr = np.array(rad_list, dtype=np.float32)
    return a_arr, v_arr, vv_arr, col_arr, rad_arr


_REP_A, _REP_V, _REP_VV, _REP_COL, _REP_RAD = _build_replica_geometry()

_D3 = np.array([1.0, 1.0, 1.0], dtype=np.float32) / math.sqrt(3.0)
_U1 = np.array([1.0, -1.0, 0.0], dtype=np.float32) / math.sqrt(2.0)
_U2 = np.array([1.0, 1.0, -2.0], dtype=np.float32) / math.sqrt(6.0)
_BASIS_DIAG = np.stack([_U1, _U2, _D3], axis=1)


def _rot3(axis: int, ang: float) -> np.ndarray:
    m = np.eye(3, dtype=np.float32)
    c, s = math.cos(ang), math.sin(ang)
    i, j = (axis + 1) % 3, (axis + 2) % 3
    m[i, i], m[i, j] = c, -s
    m[j, i], m[j, j] = s, c
    return m


def _build_cam_mat(view_dir: np.ndarray) -> np.ndarray:
    vd = view_dir / np.linalg.norm(view_dir)
    c1 = np.array([1.0, -1.0, 0.0], dtype=np.float32)
    c1 -= np.dot(c1, vd) * vd
    c1 /= np.linalg.norm(c1)
    c2 = np.cross(vd, c1).astype(np.float32)
    c2 /= np.linalg.norm(c2)
    return np.stack([c1, c2, vd], axis=1) @ _BASIS_DIAG.T


_CAM_LOCKED = _build_cam_mat(np.array([0.36, 0.40, -0.84], dtype=np.float32))


def _raytrace_replica_frame(
    size: int,
    cam_rot: np.ndarray,
    d3: float,
    sc_world: float,
    cx_px: float,
    cy_px: float,
    flip_y: bool = False,
    n_bounces: int = 5,
    phase: float = 0.0,
    show_fx: bool = False,
) -> Image.Image:
    """Core vectorized optical raytracer with animated prism caustics & corner glints."""
    ss = min(256, max(96, size * 2)) if size < 192 else size
    px_scale = ss / size
    cx_s = cx_px * px_scale
    cy_s = cy_px * px_scale
    tau = 2.0 * math.pi
    t_ph = (phase % 1.0) * tau

    inv_sc = 1.0 / (ss * sc_world)
    ys, xs = np.mgrid[0:ss, 0:ss].astype(np.float32)
    px_n = (xs + 0.5 - cx_s) * inv_sc
    py_n = (-(ys + 0.5 - cy_s) if flip_y else (ys + 0.5 - cy_s)) * inv_sc

    ro_cam = np.array([0.0, 0.0, d3], dtype=np.float32)
    rd_cam = np.stack([px_n, py_n, np.full_like(px_n, -d3)], axis=-1)
    rd_cam /= np.linalg.norm(rd_cam, axis=-1, keepdims=True)

    mat_inv = cam_rot.T
    ro_loc = ro_cam @ mat_inv
    rd_loc = rd_cam @ mat_inv
    inv_rd = 1.0 / np.where(np.abs(rd_loc) < 1e-6, np.sign(rd_loc + 1e-9) * 1e-6, rd_loc)

    t_neg = (-1.0 - ro_loc) * inv_rd
    t_pos = (1.0 - ro_loc) * inv_rd
    t_min_v = np.minimum(t_neg, t_pos)
    t_max_v = np.maximum(t_neg, t_pos)
    t_enter = np.max(t_min_v, axis=-1)
    t_exit = np.min(t_max_v, axis=-1)

    hit_mask = (t_exit > np.maximum(0.0, t_enter))
    aa_margin = (t_exit - t_enter) / np.maximum(1e-4, inv_sc * 1.35)
    alpha_map = np.clip(aa_margin, 0.0, 1.0).astype(np.float32)

    idx_y, idx_x = np.nonzero(hit_mask)
    if len(idx_x) == 0:
        return Image.new("RGBA", (size, size), (0, 0, 0, 0))

    p = ro_loc[None, :] + t_enter[idx_y, idx_x, None] * rd_loc[idx_y, idx_x]
    d = rd_loc[idx_y, idx_x].copy()
    n_rays = len(idx_x)

    t_en_sel = t_min_v[idx_y, idx_x]
    enter_axis = np.argmax(t_en_sel, axis=-1)
    n_enter = np.zeros_like(d)
    n_enter[np.arange(n_rays), enter_axis] = -np.sign(d[np.arange(n_rays), enter_axis])
    ndotv = np.abs(np.sum(d * n_enter, axis=-1))
    fresnel = 0.03 + 0.12 * ((1.0 - ndotv) ** 2.4)

    # Deep obsidian mirror void + rich dark dichroic thin-film crystal panes (deep contrast, NOT bright washed cyan!)
    accum = np.zeros((n_rays, 3), dtype=np.float32)
    pane_sheen = np.clip(0.40 + 0.35 * n_enter[:, 0] - 0.25 * p[:, 1], 0.0, 1.0)
    accum += np.array([0.004, 0.014, 0.022], dtype=np.float32)[None, :] * (0.45 + 0.55 * pane_sheen)[:, None]

    # Subtle dichroic thin-film shimmer at grazing angles only
    film_phi = (1.0 - ndotv) * 4.4 + p[:, 0] * 1.6 - p[:, 2] * 1.4 + t_ph
    dichroic = np.stack(
        [
            0.35 + 0.45 * np.cos(film_phi + 0.6),
            0.55 + 0.40 * np.cos(film_phi + 2.3),
            0.75 + 0.25 * np.cos(film_phi + 3.8),
        ],
        axis=-1,
    )
    accum += np.clip(dichroic, 0.05, 1.0) * (fresnel * 0.95)[:, None]

    # Focused caustic ribbon across glass panes (subtle so dark obsidian depth stays deep!)
    caustic_wave = 0.5 + 0.5 * np.sin(p[:, 0] * 3.1 - p[:, 2] * 2.6 + p[:, 1] * 1.8 + t_ph)
    caustic_band = caustic_wave ** 3.6
    accum += (
        np.array([0.03, 0.48, 0.66], dtype=np.float32)[None, :] * (0.10 * caustic_band)[:, None]
        + np.array([0.52, 0.18, 0.82], dtype=np.float32)[None, :] * (0.06 * (1.0 - caustic_wave) ** 3.6)[:, None]
    )

    # Top face (+Y) localized aquamarine diamond reflection pool
    is_top_face = (enter_axis == 1) & (n_enter[:, 1] > 0.5)
    top_pool = np.exp(-((p[:, 0] ** 2 + p[:, 2] ** 2) / 0.55)) * 0.30 + 0.05
    accum += np.where(is_top_face[:, None], np.array([0.04, 0.58, 0.78], dtype=np.float32)[None, :] * top_pool[:, None], 0.0)

    # Subtle cut-crystal vertex glints
    corner_d2 = np.min((np.abs(p) - 1.0) ** 2, axis=-1) + np.sum((np.abs(p) - 1.0) ** 2, axis=-1)
    vertex_glint = np.exp(-corner_d2 / 0.008) * 0.65
    accum += np.array([0.78, 0.96, 1.00], dtype=np.float32)[None, :] * vertex_glint[:, None]

    p = p + d * 1e-3
    throughput = np.ones((n_rays, 3), dtype=np.float32)
    mirror_tint = np.array([0.74, 0.86, 0.92], dtype=np.float32)

    a_s = _REP_A[None, :, :]
    v_s = _REP_V[None, :, :]
    vv_s = _REP_VV[None, :]
    rad_s = _REP_RAD[None, :]
    rad2_s = rad_s * rad_s

    for bounce in range(n_bounces):
        inv_d = 1.0 / np.where(np.abs(d) < 1e-6, np.sign(d + 1e-9) * 1e-6, d)
        t_walls = np.where(d > 0.0, 1.0 - p, -1.0 - p) * inv_d
        t_walls = np.maximum(1e-4, t_walls)
        hit_axis = np.argmin(t_walls, axis=-1)
        t_seg = t_walls[np.arange(n_rays), hit_axis]

        # Solid dark-mirrored 0.135 center cube
        tc_neg = (-0.135 - p) * inv_d
        tc_pos = (0.135 - p) * inv_d
        tc_min = np.max(np.minimum(tc_neg, tc_pos), axis=-1)
        tc_max = np.min(np.maximum(tc_neg, tc_pos), axis=-1)
        hit_core = (tc_max > np.maximum(0.0, tc_min)) & (tc_min < t_seg)
        t_eff_seg = np.where(hit_core, np.maximum(1e-4, tc_min), t_seg)

        u_seg = t_eff_seg[:, None] * d
        aa = t_eff_seg * t_eff_seg
        w0 = p[:, None, :] - a_s

        cc = np.einsum("ni,si->ns", u_seg, _REP_V)
        dd = np.einsum("ni,nsi->ns", u_seg, w0)
        ee = np.einsum("si,nsi->ns", _REP_V, w0)

        denom = aa[:, None] * vv_s - cc * cc
        safe_denom = np.where(denom > 1e-7, denom, 1.0)
        s_n = np.where(denom > 1e-7, cc * ee - vv_s * dd, 0.0)
        s_c = np.clip(s_n / safe_denom, 0.0, 1.0)
        t_c = np.clip((cc * s_c + ee) / np.maximum(1e-6, vv_s), 0.0, 1.0)
        s_c = np.clip((cc * t_c - dd) / np.maximum(1e-6, aa[:, None]), 0.0, 1.0)

        diff = w0 + s_c[:, :, None] * u_seg[:, None, :] - t_c[:, :, None] * v_s
        dist2 = np.sum(diff * diff, axis=-1)
        dist = np.sqrt(dist2 + 1e-10)

        # Volumetric LED glow: razor core + crisp light scatter + racing photon comets
        led_glow = (
            np.exp(-dist2 / (rad2_s * 0.36)) * 1.45
            + np.exp(-dist2 / (rad2_s * 2.6)) * 0.14
        )
        strut_idx = np.arange(len(_REP_A), dtype=np.float32)[None, :]
        comet_phase = (t_c - (phase % 1.0) - strut_idx * 0.17 - bounce * 0.11) % 1.0
        comet_dist = np.minimum(comet_phase, 1.0 - comet_phase)
        comet_packet = np.exp(-(comet_dist * comet_dist) / 0.016)
        photon_pulse = 0.84 + 0.65 * comet_packet
        led_glow *= photon_pulse

        bar_bevel = np.exp(-((dist[:, 12:32] - rad_s[:, 12:32] * 0.85) / (rad_s[:, 12:32] * 0.35)) ** 2) * 1.05
        led_glow[:, 12:32] = (bar_bevel + np.exp(-dist2[:, 12:32] / (rad2_s[:, 12:32] * 2.4)) * 0.12) * photon_pulse[:, 12:32]

        if bounce == 0:
            led_glow[:, :12] *= 1.15
        else:
            led_glow[:, :12] *= 0.08
            led_glow[:, 12:20] *= 0.72

        led_glow[:, 40:52] *= (1.28 + 0.22 * math.sin(t_ph))
        core_halo = np.exp(-np.min(dist2[:, 32:52], axis=-1) / (0.036 * 0.036)) * 0.28
        accum += throughput * np.array([1.00, 0.50, 0.80], dtype=np.float32)[None, :] * core_halo[:, None] / (1.0 + 0.18 * bounce)
        if bounce <= 1:
            comet_spark = np.sum(np.exp(-dist2 / (rad2_s * 0.55)) * (comet_packet ** 2), axis=1)
            accum += throughput * np.array([1.00, 0.82, 0.94], dtype=np.float32)[None, :] * (0.30 * comet_spark)[:, None]

        # Overhead aquamarine-cyan wash kept balanced so bottom/center keep dark mirror depth
        y_hit = p[:, 1] + 0.5 * t_eff_seg * d[:, 1]
        cyan_wash = np.clip((y_hit + 0.05) / 1.05, 0.0, 1.0) ** 1.5
        contrib = led_glow @ _REP_COL
        contrib += (led_glow[:, 12:40].sum(axis=1)[:, None] * np.array([0.02, 0.28, 0.42], dtype=np.float32)[None, :]) * cyan_wash[:, None]

        bounce_fade = 1.0 / (1.0 + 0.14 * bounce)
        accum += throughput * contrib * bounce_fade

        # Physical dark smoked-glass/metal occlusion on outer corner beams (12..19) & inner cage bars (20..31) & solid core
        beam_d2 = np.min(dist2[:, 12:20], axis=-1)
        beam_occ = np.exp(-beam_d2 / (0.024 * 0.024)) * 0.78
        inner_d2 = np.min(dist2[:, 20:40], axis=-1)
        inner_occ = np.exp(-inner_d2 / (0.013 * 0.013)) * 0.52
        throughput *= (1.0 - np.maximum(beam_occ, inner_occ))[:, None]
        throughput = np.where(hit_core[:, None], throughput * 0.10, throughput)

        p = p + t_seg[:, None] * d
        p[np.arange(n_rays), hit_axis] -= np.sign(d[np.arange(n_rays), hit_axis]) * 1e-3
        d[np.arange(n_rays), hit_axis] *= -1.0
        throughput *= mirror_tint[None, :]

    # Dual-stage optical crystal HDR bloom + subtle radial lens chromatic aberration + external atmospheric aura!
    raw_canvas = np.zeros((ss, ss, 3), dtype=np.float32)
    raw_canvas[idx_y, idx_x] = accum
    bright_only = np.maximum(0.0, raw_canvas - 0.52)
    sf = ss / 128.0
    bloom_tight = cv2.GaussianBlur(bright_only, (0, 0), sigmaX=max(0.85, 1.3 * sf), sigmaY=max(0.85, 1.3 * sf))
    bloom_wide = cv2.GaussianBlur(bright_only, (0, 0), sigmaX=max(2.2, 3.8 * sf), sigmaY=max(2.2, 3.8 * sf))

    # Subtle 1px optical lens chromatic aberration (R pushed slightly outward, B slightly inward from cube center)
    ca_px = max(1.0, 0.75 * sf)
    m_r = np.float32([[1.0 + ca_px / ss, 0.0, -cx_s * ca_px / ss], [0.0, 1.0 + ca_px / ss, -cy_s * ca_px / ss]])
    m_b = np.float32([[1.0 - ca_px / ss, 0.0, cx_s * ca_px / ss], [0.0, 1.0 - ca_px / ss, cy_s * ca_px / ss]])
    bloom_ca = bloom_tight.copy()
    bloom_ca[:, :, 0] = cv2.warpAffine(bloom_tight[:, :, 0], m_r, (ss, ss), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    bloom_ca[:, :, 2] = cv2.warpAffine(bloom_tight[:, :, 2], m_b, (ss, ss), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)

    ext_bloom = bloom_ca * 0.44 + bloom_wide * 0.28
    hdr_bloomed = raw_canvas + ext_bloom

    tone_full = hdr_bloomed / (1.0 + hdr_bloomed * 0.42)
    np.clip(tone_full, 0.0, 1.0, out=tone_full)

    # Allow external photonic glow/glint aura to feather softly outside the solid cube contour!
    bloom_lum = np.max(ext_bloom, axis=-1)
    edge_soft_a = np.clip(bloom_lum * 0.88, 0.0, 0.92)
    final_alpha = np.maximum(alpha_map, edge_soft_a)
    # Feather very outer 2px border of canvas so glow never clips on image bounds
    edge_fade = np.ones((ss, ss), dtype=np.float32)
    edge_fade[:2, :] *= np.array([[0.0], [0.5]], dtype=np.float32)
    edge_fade[-2:, :] *= np.array([[0.5], [0.0]], dtype=np.float32)
    edge_fade[:, :2] *= np.array([[0.0, 0.5]], dtype=np.float32)
    edge_fade[:, -2:] *= np.array([[0.5, 0.0]], dtype=np.float32)
    final_alpha *= edge_fade

    # Composite 3D Special Effects AROUND the HyperCube (wrapped orbital gyro-arcs, crystal sparks, & laser pointer tip!)
    ext_fx_back = np.zeros((ss, ss, 4), dtype=np.float32)
    ext_fx_front = np.zeros((ss, ss, 4), dtype=np.float32)
    if show_fx:
        sc_f = ss / 64.0
        cube_px_r = ss * sc_world

        def _proj_3d_pt(pt3: np.ndarray) -> tuple[float, float, float]:
            vc = pt3 @ cam_rot
            zz = float(vc[2])
            sz = d3 / max(0.85, d3 - zz)
            sx = cx_s + float(vc[0]) * sz * cube_px_r
            sy = cy_s - float(vc[1]) * sz * cube_px_r
            return sx, sy, zz

        def _draw_orbit_ring(r_orb: float, tilt_x: float, tilt_z: float, spin_off: float, col_rgb: tuple, n_segs: int, dash_mode: int):
            r_m = _rot3(2, tilt_z) @ _rot3(0, tilt_x) @ _rot3(1, t_ph * 2.0 + spin_off)
            steps = 72
            pts_p = []
            for k in range(steps):
                a = (k / steps) * tau
                lp = np.array([r_orb * math.cos(a), 0.0, r_orb * math.sin(a)], dtype=np.float32) @ r_m.T
                pts_p.append((a, *_proj_3d_pt(lp)))
            th = max(1, int(round(0.32 * sc_f)))
            for k in range(steps):
                a0, x0, y0, z0 = pts_p[k]
                a1, x1, y1, z1 = pts_p[(k + 1) % steps]
                # Segmented energy arc gaps for high-tech holographic ring feel
                seg_u = ((a0 * n_segs / tau) % 1.0)
                if dash_mode == 1 and seg_u > 0.62:
                    continue
                if dash_mode == 2 and seg_u > 0.45:
                    continue
                is_front = 0.5 * (z0 + z1) >= -0.05
                buf = ext_fx_front if is_front else ext_fx_back
                gain = (0.72 + 0.28 * min(1.0, max(0.0, (z0 + 1.5) / 3.0))) if is_front else 0.45
                col_a = (col_rgb[0] * gain, col_rgb[1] * gain, col_rgb[2] * gain, 0.90 if is_front else 0.60)
                cv2.line(buf, (int(round(x0 * 16)), int(round(y0 * 16))), (int(round(x1 * 16)), int(round(y1 * 16))), col_a, th, cv2.LINE_AA, shift=4)

        # Dual counter-tilted holographic orbital rings cleanly OUTSIDE cube corners (r > sqrt(3)=1.732)
        _draw_orbit_ring(1.80, 0.56, -0.34, 0.0, (0.32, 0.96, 1.00), n_segs=6, dash_mode=1)
        _draw_orbit_ring(1.94, -0.66, 0.42, 1.2, (1.00, 0.72, 0.90), n_segs=4, dash_mode=2)

        # 14 Orbiting 3D luminous diamond starlight crystal motes outside cube corners
        for mk in range(14):
            a_m = (mk * 2.39996 + t_ph * (1.0 if mk % 2 == 0 else -1.0))
            inc = 0.55 * math.sin(mk * 1.7)
            rr = 1.72 + 0.30 * ((mk * 0.37) % 1.0)
            p_m = np.array([
                rr * math.cos(a_m),
                rr * 0.52 * math.sin(a_m * 1.5 + inc),
                rr * math.sin(a_m),
            ], dtype=np.float32)
            mx, my, mz = _proj_3d_pt(p_m)
            a_t = a_m - (0.20 if mk % 2 == 0 else -0.20)
            p_t = np.array([
                rr * math.cos(a_t),
                rr * 0.52 * math.sin(a_t * 1.5 + inc),
                rr * math.sin(a_t),
            ], dtype=np.float32)
            tx, ty, _ = _proj_3d_pt(p_t)
            is_front = mz >= -0.15
            buf = ext_fx_front if is_front else ext_fx_back
            mcol = (1.00, 0.80, 0.92) if mk % 3 == 0 else (0.50, 0.96, 1.00)
            twinkle = 0.74 + 0.26 * math.sin(t_ph * 2.0 + mk * 1.3)
            cv2.line(buf, (int(round(tx * 16)), int(round(ty * 16))), (int(round(mx * 16)), int(round(my * 16))),
                     (mcol[0] * 0.75 * twinkle, mcol[1] * 0.75 * twinkle, mcol[2] * 0.75 * twinkle, 0.75), 1, cv2.LINE_AA, shift=4)
            rad_m = max(3, int(round((0.36 + 0.18 * twinkle) * sc_f * 16.0)))
            cv2.circle(buf, (int(round(mx * 16)), int(round(my * 16))), rad_m, (mcol[0], mcol[1], mcol[2], 0.95 * twinkle), -1, cv2.LINE_AA, shift=4)
            if is_front and twinkle > 0.84:
                fl = 1.15 * sc_f
                cv2.line(buf, (int(round((mx - fl) * 16)), int(round(my * 16))), (int(round((mx + fl) * 16)), int(round(my * 16))), (1.0, 1.0, 1.0, 0.92), 1, cv2.LINE_AA, shift=4)
                cv2.line(buf, (int(round(mx * 16)), int(round((my - fl) * 16))), (int(round(mx * 16)), int(round((my + fl) * 16))), (1.0, 1.0, 1.0, 0.92), 1, cv2.LINE_AA, shift=4)

        # Luxury 2-Tone Cyber-Prism Spearhead Pointer pinned at exact (4, 4) hotspot + luminous tether!
        hx, hy = 4.0 * sc_f, 4.0 * sc_f
        tl_x, tl_y, _ = _proj_3d_pt(np.array([-0.86, 0.86, 0.0], dtype=np.float32))
        ctrl_x, ctrl_y = (hx + tl_x) * 0.5 + 2.2 * sc_f, (hy + tl_y) * 0.5 - 2.6 * sc_f
        tether_pts = []
        for si in range(13):
            u_t = si / 12.0
            bx = (1 - u_t) ** 2 * (hx + 5.2 * sc_f) + 2 * (1 - u_t) * u_t * ctrl_x + u_t ** 2 * tl_x
            by = (1 - u_t) ** 2 * (hy + 5.2 * sc_f) + 2 * (1 - u_t) * u_t * ctrl_y + u_t ** 2 * tl_y
            tether_pts.append((bx, by))
        for si in range(12):
            x0, y0 = tether_pts[si]
            x1, y1 = tether_pts[si + 1]
            pulse_t = 0.60 + 0.40 * math.sin(si * 0.70 - t_ph * 2.0)
            cv2.line(ext_fx_front, (int(round(x0 * 16)), int(round(y0 * 16))), (int(round(x1 * 16)), int(round(y1 * 16))),
                     (0.42 * pulse_t, 0.95 * pulse_t, 1.0 * pulse_t, 0.92), max(1, int(round(0.32 * sc_f))), cv2.LINE_AA, shift=4)

        # Sleek faceted 2-wing prism cursor spearhead (high-craft beveled look, zero clunky outline)
        p_tip = [hx, hy]
        p_r = [hx + 10.0 * sc_f, hy + 4.2 * sc_f]
        p_n = [hx + 5.2 * sc_f, hy + 5.2 * sc_f]
        p_l = [hx + 4.2 * sc_f, hy + 10.0 * sc_f]
        arr_all = np.round(np.array([p_tip, p_r, p_n, p_l], dtype=np.float32) * 16.0).astype(np.int32)
        wing_hi = np.round(np.array([p_tip, p_r, p_n], dtype=np.float32) * 16.0).astype(np.int32)
        wing_lo = np.round(np.array([p_tip, p_n, p_l], dtype=np.float32) * 16.0).astype(np.int32)
        cv2.polylines(ext_fx_front, [arr_all], True, (0.02, 0.05, 0.10, 0.96), max(2, int(round(0.95 * sc_f))), cv2.LINE_AA, shift=4)
        cv2.fillConvexPoly(ext_fx_front, wing_hi, (0.95, 0.99, 1.00, 1.0), lineType=cv2.LINE_AA, shift=4)
        cv2.fillConvexPoly(ext_fx_front, wing_lo, (0.62, 0.92, 1.00, 1.0), lineType=cv2.LINE_AA, shift=4)
        cv2.polylines(ext_fx_front, [arr_all], True, (0.45, 0.96, 1.00, 0.95), max(1, int(round(0.26 * sc_f))), cv2.LINE_AA, shift=4)
        cv2.circle(ext_fx_front, (int(round((hx + 4.6 * sc_f) * 16)), int(round((hy + 4.6 * sc_f) * 16))),
                   max(2, int(round(0.65 * sc_f * 16))), (1.00, 0.74, 0.88, 1.0), -1, cv2.LINE_AA, shift=4)

    # Layer composite: back orbital FX -> HDR HyperCube -> front orbital FX & unmistakable pointer tip
    canvas = np.zeros((ss, ss, 4), dtype=np.float32)
    canvas[:, :, :3] = tone_full
    canvas[:, :, 3] = final_alpha

    def _over_rgba(dst: np.ndarray, src: np.ndarray) -> np.ndarray:
        sa = src[:, :, 3:4]
        da = dst[:, :, 3:4]
        out_a = sa + da * (1.0 - sa)
        safe_a = np.maximum(1e-5, out_a)
        out_rgb = (src[:, :, :3] * sa + dst[:, :, :3] * da * (1.0 - sa)) / safe_a
        out_rgb = np.where(out_a > 1e-4, out_rgb, 0.0)
        return np.concatenate([out_rgb, out_a], axis=-1)

    if show_fx:
        canvas = _over_rgba(ext_fx_back, canvas)
        canvas = _over_rgba(canvas, ext_fx_front)

    out_u8 = np.round(np.clip(canvas, 0.0, 1.0) * 255.0).astype(np.uint8)
    im = Image.fromarray(out_u8, "RGBA")
    if ss != size:
        im = im.resize((size, size), Image.Resampling.LANCZOS)
    return im


def render_replica_cube(
    size: int = 256,
    yaw_rad: float = 0.77,
    pitch_rad: float = 0.17,
    d3: float = 3.9,
    sc_world: float = 0.292,
    n_bounces: int = 6,
) -> Image.Image:
    """Render static calibrated 3D optical replica of the HyperCube sculpture."""
    r_yaw = _rot3(1, yaw_rad)
    r_pitch = _rot3(0, pitch_rad)
    cam_rot = (r_pitch @ r_yaw).T
    return _raytrace_replica_frame(
        size=size,
        cam_rot=cam_rot,
        d3=d3,
        sc_world=sc_world,
        cx_px=size * 0.5,
        cy_px=size * 0.51,
        flip_y=True,
        n_bounces=n_bounces,
    )


def render_replica_animated_cursor(
    size: int,
    mode: str,
    phase: float,
    c_near_np: np.ndarray,
    c_far_np: np.ndarray,
    c_core_np: np.ndarray,
    c_body_np: np.ndarray,
) -> Image.Image:
    """Render animated 23-degree diamond-perspective 6-bounce HyperCube with custom prism lighting effects."""
    tau = 2.0 * math.pi
    # Quarter-turn (pi/2) turntable Y-spin matching the elevated 3/4 cube outline from user's reference
    yaw = 0.785 + (phase % 1.0) * (math.pi * 0.5)
    pitch = (0.40 if mode == "busy" else 0.36) + 0.03 * math.sin((phase % 1.0) * tau)
    r_yaw = _rot3(1, yaw)
    r_pitch = _rot3(0, pitch)
    cam_rot = (r_pitch @ r_yaw).T
    if mode == "busy":
        return _raytrace_replica_frame(
            size=size,
            cam_rot=cam_rot,
            d3=3.8,
            sc_world=0.195,
            cx_px=size * 0.50,
            cy_px=size * 0.50,
            flip_y=True,
            n_bounces=5,
            phase=phase,
            show_fx=False,
        )
    # Offset cube slightly closer to the (4, 4) prism spearhead with generous clearance for 1.80-1.94 orbital rings!
    return _raytrace_replica_frame(
        size=size,
        cam_rot=cam_rot,
        d3=3.8,
        sc_world=0.168,
        cx_px=size * 0.53,
        cy_px=size * 0.54,
        flip_y=True,
        n_bounces=5,
        phase=phase,
        show_fx=True,
    )
