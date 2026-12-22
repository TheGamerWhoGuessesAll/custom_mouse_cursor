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
    n_bounces: int = 6,
    phase: float = 0.0,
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

    # Smoked dark-teal glass sheen + chromatic Fresnel dispersion + bright aquamarine top diamond + rose center aura
    accum = np.zeros((n_rays, 3), dtype=np.float32)
    pane_sheen = np.clip(0.5 + 0.35 * n_enter[:, 0] - 0.25 * p[:, 1], 0.0, 1.0)
    accum += np.array([0.018, 0.056, 0.072], dtype=np.float32)[None, :] * (0.55 + 0.55 * pane_sheen)[:, None]

    # Prismatic RGB Fresnel sheen shifting across grazing glass edges
    prism_shift = 0.5 + 0.5 * np.sin(p[:, 0] * 3.2 + p[:, 2] * 2.8 + t_ph)
    fres_col = (
        np.array([0.12, 0.86, 1.00], dtype=np.float32)[None, :] * (0.65 + 0.35 * prism_shift)[:, None]
        + np.array([0.82, 0.42, 0.98], dtype=np.float32)[None, :] * (0.35 * (1.0 - prism_shift))[:, None]
    )
    accum += fres_col * (fresnel * 1.35)[:, None]

    # Sweeping volumetric prism caustic wave + god-ray light shafts across the crystal panes
    caustic_wave = 0.5 + 0.5 * np.sin(p[:, 0] * 2.8 - p[:, 2] * 2.4 + p[:, 1] * 1.6 + t_ph)
    caustic_band = caustic_wave ** 2.6
    accum += (
        np.array([0.05, 0.52, 0.68], dtype=np.float32)[None, :] * (0.14 * caustic_band)[:, None]
        + np.array([0.48, 0.20, 0.76], dtype=np.float32)[None, :] * (0.08 * (1.0 - caustic_wave) ** 2.8)[:, None]
    )

    # Top face (+Y) electric turquoise-cyan volumetric glow pool
    is_top_face = (enter_axis == 1) & (n_enter[:, 1] > 0.5)
    top_pool = np.exp(-((p[:, 0] ** 2 + p[:, 2] ** 2) / 0.68)) * 0.42 + 0.10
    accum += np.where(is_top_face[:, None], np.array([0.06, 0.74, 0.92], dtype=np.float32)[None, :] * top_pool[:, None], 0.0)

    # Crisp cut-crystal vertex corner star glints on outer glass corners
    corner_d2 = np.min((np.abs(p) - 1.0) ** 2, axis=-1) + np.sum((np.abs(p) - 1.0) ** 2, axis=-1)
    vertex_glint = np.exp(-corner_d2 / 0.011) * 0.85
    accum += np.array([0.75, 0.98, 1.00], dtype=np.float32)[None, :] * vertex_glint[:, None]

    p = p + d * 1e-3
    throughput = np.ones((n_rays, 3), dtype=np.float32)
    # Rich turquoise-silver mirror reflectivity preserving both hot rose core and glowing aqua chambers
    mirror_tint = np.array([0.76, 0.90, 0.95], dtype=np.float32)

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

        # Volumetric LED glow: razor core + rich internal light scatter + flowing photon pulses along struts!
        led_glow = (
            np.exp(-dist2 / (rad2_s * 0.42)) * 1.65
            + np.exp(-dist2 / (rad2_s * 3.8)) * 0.28
        )
        # Animated traveling photon pulses racing along struts & reflecting through all 6 mirror bounces
        photon_pulse = 1.0 + 0.38 * (0.5 + 0.5 * np.sin(t_c * math.pi * 2.0 - t_ph + bounce * 0.7)) ** 2.0
        led_glow *= photon_pulse

        # Dual-edge acrylic/metal bar profile for outer corner beams (12..19) & inner cage bars (20..31)
        bar_bevel = np.exp(-((dist[:, 12:32] - rad_s[:, 12:32] * 0.85) / (rad_s[:, 12:32] * 0.38)) ** 2) * 1.25
        led_glow[:, 12:32] = (bar_bevel + np.exp(-dist2[:, 12:32] / (rad2_s[:, 12:32] * 3.6)) * 0.26) * photon_pulse[:, 12:32]

        # Outer glass edges (0..11) crisp bounce-0 aquamarine crystal rim
        if bounce == 0:
            led_glow[:, :12] *= 1.40
        else:
            led_glow[:, :12] *= 0.14
            led_glow[:, 12:20] *= 0.78

        # Hot rose-pink/champagne core radiance + warm central halo inside the heart cube
        led_glow[:, 40:52] *= (1.28 + 0.22 * math.sin(t_ph))
        core_halo = np.exp(-np.min(dist2[:, 32:52], axis=-1) / (0.045 * 0.045)) * 0.34
        accum += throughput * np.array([1.00, 0.52, 0.78], dtype=np.float32)[None, :] * core_halo[:, None] / (1.0 + 0.18 * bounce)

        # Vivid overhead aquamarine-cyan volumetric wash in upper glass (+Y) and mirror corners
        y_hit = p[:, 1] + 0.5 * t_eff_seg * d[:, 1]
        cyan_wash = np.clip((y_hit + 0.10) / 1.10, 0.0, 1.0) ** 1.4
        contrib = led_glow @ _REP_COL
        contrib += (led_glow[:, 12:40].sum(axis=1)[:, None] * np.array([0.03, 0.38, 0.56], dtype=np.float32)[None, :]) * cyan_wash[:, None]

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

    # Optical crystal HDR bloom: add soft volumetric halation without washing out dark mirror voids
    raw_canvas = np.zeros((ss, ss, 3), dtype=np.float32)
    raw_canvas[idx_y, idx_x] = accum
    bright_only = np.maximum(0.0, raw_canvas - 0.65)
    sf = ss / 128.0
    bloom_tight = cv2.GaussianBlur(bright_only, (0, 0), sigmaX=max(0.75, 1.0 * sf), sigmaY=max(0.75, 1.0 * sf))
    bloom_wide = cv2.GaussianBlur(bright_only, (0, 0), sigmaX=max(1.6, 2.6 * sf), sigmaY=max(1.6, 2.6 * sf))
    hdr_bloomed = raw_canvas + bloom_tight * 0.28 + bloom_wide * 0.16

    tone_full = hdr_bloomed / (1.0 + hdr_bloomed * 0.42)
    np.clip(tone_full, 0.0, 1.0, out=tone_full)

    canvas = np.zeros((ss, ss, 4), dtype=np.float32)
    canvas[:, :, :3] = tone_full
    canvas[:, :, 3] = alpha_map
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
    pitch = (0.42 if mode == "busy" else 0.39) + 0.03 * math.sin((phase % 1.0) * tau)
    r_yaw = _rot3(1, yaw)
    r_pitch = _rot3(0, pitch)
    cam_rot = (r_pitch @ r_yaw).T
    sc_world = 0.222 if mode == "busy" else 0.232
    return _raytrace_replica_frame(
        size=size,
        cam_rot=cam_rot,
        d3=3.8,
        sc_world=sc_world,
        cx_px=size * 0.50,
        cy_px=size * 0.50,
        flip_y=True,
        n_bounces=6,
        phase=phase,
    )
