import math
import cv2
import numpy as np
from PIL import Image


def _build_replica_geometry():
    """Build clean 52-bar solid beveled-acrylic HyperCube sculpture geometry in [-1, 1]^3."""
    cube_v = np.array(
        [[1.0 if (i & (1 << b)) else -1.0 for b in range(3)] for i in range(8)],
        dtype=np.float32,
    )
    cube_e = [(i, j) for i in range(8) for j in range(i + 1, 8) if bin(i ^ j).count("1") == 1]

    a_list = []
    b_list = []
    col_list = []
    rad_list = []

    # 1. Outer mitered beveled glass edges (0..11) — thick, continuous solid cyan-white acrylic joins
    for i, j in cube_e:
        a_list.append(cube_v[i] * 0.990)
        b_list.append(cube_v[j] * 0.990)
        col_list.append([0.62, 0.94, 1.00])
        rad_list.append(0.038)

    # 2. 8 Outer diagonal beveled acrylic struts (12..19) — ±0.32 -> ±0.982 thick glass rods
    for k in range(8):
        a_list.append(cube_v[k] * 0.32)
        b_list.append(cube_v[k] * 0.982)
        col_list.append([0.56, 0.90, 0.98])
        rad_list.append(0.038)

    # 3. Clear Inner Cubic Frame (20..31) — ±0.32 uncluttered crisp bright white + subtle peach bevels
    for i, j in cube_e:
        a_list.append(cube_v[i] * 0.32)
        b_list.append(cube_v[j] * 0.32)
        col_list.append([1.00, 0.93, 0.95])
        rad_list.append(0.030)

    # 4. Inner-to-Heart Connectors (32..39) — ±0.135 -> ±0.32 warm pink/peach glass struts
    for k in range(8):
        a_list.append(cube_v[k] * 0.135)
        b_list.append(cube_v[k] * 0.32)
        col_list.append([1.00, 0.72, 0.68])
        rad_list.append(0.022)

    # 5. Central Heart Mirror-Cube (40..51) — ±0.135 bright warm pink/peach & white core
    for i, j in cube_e:
        a_list.append(cube_v[i] * 0.135)
        b_list.append(cube_v[j] * 0.135)
        col_list.append([1.00, 0.64, 0.62])
        rad_list.append(0.023)

    a_arr = np.array(a_list, dtype=np.float32)
    b_arr = np.array(b_list, dtype=np.float32)
    v_arr = b_arr - a_arr
    vv_arr = np.sum(v_arr * v_arr, axis=1).astype(np.float32)
    a2_arr = np.sum(a_arr * a_arr, axis=1).astype(np.float32)
    av_arr = np.sum(a_arr * v_arr, axis=1).astype(np.float32)
    col_arr = np.array(col_list, dtype=np.float32)
    rad_arr = np.array(rad_list, dtype=np.float32)
    return (
        a_arr,
        v_arr,
        np.ascontiguousarray(a_arr.T),
        np.ascontiguousarray(v_arr.T),
        vv_arr,
        a2_arr,
        av_arr,
        col_arr,
        rad_arr,
    )


_REP_A, _REP_V, _REP_AT, _REP_VT, _REP_VV, _REP_A2, _REP_AV, _REP_COL, _REP_RAD = _build_replica_geometry()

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

    # Physical 6-sided two-way mirror glass box faces (distinct planar sheen, bevel highlights, & top/base reflections)
    p_cam = p @ cam_rot
    n_cam = n_enter @ cam_rot
    up_cam = p_cam[:, 1] if flip_y else -p_cam[:, 1]
    n_up_cam = n_cam[:, 1] if flip_y else -n_cam[:, 1]

    accum = np.zeros((n_rays, 3), dtype=np.float32)
    # Planar glass body tone differentiated per face normal + crisp anisotropic diagonal reflection streak
    diag_gloss = np.exp(-((p_cam[:, 0] * 0.75 + up_cam * 0.55 - 0.15) ** 2) / 0.14) * 0.045
    pane_sheen = np.clip(0.45 + 0.35 * n_cam[:, 0] + 0.30 * up_cam, 0.0, 1.0)
    accum += np.array([0.010, 0.032, 0.048], dtype=np.float32)[None, :] * (0.45 + 0.75 * pane_sheen)[:, None]
    accum += np.array([0.16, 0.54, 0.68], dtype=np.float32)[None, :] * diag_gloss[:, None]

    # Chamfered two-way mirror border highlight just inside each outer mitered pane edge
    face_abs = np.abs(p)
    # Second largest coordinate measures proximity to pane edge (1.0 = right on cube seam)
    face_sorted = np.sort(face_abs, axis=-1)
    edge_band = np.exp(-((1.0 - face_sorted[:, 1]) / 0.035) ** 2) * 0.18
    accum += np.array([0.24, 0.78, 0.92], dtype=np.float32)[None, :] * edge_band[:, None]

    # Cool mirror reflection sheen on bottom/lower plane as well as rich emerald-turquoise light pool on top pane
    top_weight = np.clip((n_up_cam + 0.08) / 0.92, 0.0, 1.0) ** 1.6
    top_pool = (np.exp(-((p_cam[:, 0] ** 2 + up_cam ** 2) / 0.60)) * 0.24 + 0.04) * top_weight
    accum += np.array([0.04, 0.76, 0.92], dtype=np.float32)[None, :] * top_pool[:, None]
    low_weight = np.clip((-n_up_cam + 0.05) / 0.95, 0.0, 1.0) ** 1.8
    accum += np.array([0.06, 0.24, 0.32], dtype=np.float32)[None, :] * (low_weight * 0.38)[:, None]

    # Dichroic Fresnel cyan/silver sheen along grazing glass facets
    film_phi = (1.0 - ndotv) * 4.0 + p_cam[:, 0] * 1.3 + up_cam * 1.1 + t_ph
    dichroic = np.stack(
        [
            0.35 + 0.35 * np.cos(film_phi + 0.6),
            0.68 + 0.28 * np.cos(film_phi + 2.1),
            0.84 + 0.16 * np.cos(film_phi + 3.6),
        ],
        axis=-1,
    )
    accum += np.clip(dichroic, 0.05, 1.0) * (fresnel * 0.62)[:, None]

    # Crisp cut-crystal vertex mitered corner glints
    corner_d2 = np.min((np.abs(p) - 1.0) ** 2, axis=-1) + np.sum((np.abs(p) - 1.0) ** 2, axis=-1)
    vertex_glint = np.exp(-corner_d2 / 0.005) * 0.56
    accum += np.array([0.86, 0.98, 1.00], dtype=np.float32)[None, :] * vertex_glint[:, None]

    p = p + d * 1e-3
    throughput = np.ones((n_rays, 3), dtype=np.float32)
    # Neutral-cool silver two-way mirror reflectance: preserves warm pink/peach inner reflections 1..3 while deeper depths shift toward cyan-teal!
    mirror_tint = np.array([0.82, 0.86, 0.89], dtype=np.float32)
    min_rad = float(inv_sc * 0.95)

    vv_s = _REP_VV[None, :]
    a2_s = _REP_A2[None, :]
    av_s = _REP_AV[None, :]
    rad_s = _REP_RAD[None, :]
    strut_sym = np.sum(_REP_A + 0.5 * _REP_V, axis=1)[None, :] * 0.12
    phase_mod = phase % 1.0
    peach_tint = np.array([1.00, 0.62, 0.58], dtype=np.float32)[None, :]
    cyan_tint = np.array([0.04, 0.68, 0.86], dtype=np.float32)[None, :]

    for bounce in range(n_bounces):
        inv_d = 1.0 / np.where(np.abs(d) < 1e-6, np.sign(d + 1e-9) * 1e-6, d)
        t_walls = np.where(d > 0.0, 1.0 - p, -1.0 - p) * inv_d
        t_walls = np.maximum(1e-4, t_walls)
        hit_axis = np.argmin(t_walls, axis=-1)
        t_seg = t_walls[np.arange(n_rays), hit_axis]

        # Translucent dark-rose mirror 0.135 center box (gives clear center structure & depth contrast)
        tc_neg = (-0.135 - p) * inv_d
        tc_pos = (0.135 - p) * inv_d
        tc_min = np.max(np.minimum(tc_neg, tc_pos), axis=-1)
        tc_max = np.min(np.maximum(tc_neg, tc_pos), axis=-1)
        hit_core = (tc_max > np.maximum(0.0, tc_min)) & (tc_min < t_seg)

        # Allocation-free BLAS ray-segment distance math across 52 clean solid-glass bars
        aa = (t_seg * t_seg)[:, None]
        pp = np.sum(p * p, axis=1)[:, None]
        dp = np.sum(d * p, axis=1)[:, None]
        pA = p @ _REP_AT
        pV = p @ _REP_VT
        dA = d @ _REP_AT
        dV = d @ _REP_VT

        ww = pp - 2.0 * pA + a2_s
        dd = t_seg[:, None] * (dp - dA)
        ee = pV - av_s
        cc = t_seg[:, None] * dV

        denom = aa * vv_s - cc * cc
        valid = denom > 1e-7
        safe_denom = np.where(valid, denom, 1.0)
        s_c = np.clip(np.where(valid, cc * ee - vv_s * dd, 0.0) / safe_denom, 0.0, 1.0)
        t_un = (cc * s_c + ee) / np.maximum(1e-6, vv_s)
        t_c = np.clip(t_un, 0.0, 1.0)
        s_c = np.where((t_un < 0.0) | (t_un > 1.0), np.clip((cc * t_c - dd) / np.maximum(1e-6, aa), 0.0, 1.0), s_c)

        dist2 = np.maximum(
            0.0,
            ww + 2.0 * s_c * dd - 2.0 * t_c * ee + s_c * s_c * aa - 2.0 * s_c * t_c * cc + t_c * t_c * vv_s,
        )
        dist = np.sqrt(dist2 + 1e-10)

        # Thick solid beveled acrylic bar profile: crisp bright twin edge rails on foreground + smooth non-aliasing on deep bounces
        rad_b = np.maximum(rad_s * (1.0 + 0.05 * bounce), min_rad * (1.0 + 0.08 * bounce))
        u_bar = dist / rad_b

        rail_w = 0.22 + 0.08 * bounce
        edge_rail = np.exp(-((u_bar - 0.72) / rail_w) ** 2) * (1.15 if bounce == 0 else 0.92)
        inner_spine = np.exp(-(u_bar / (0.28 + 0.06 * bounce)) ** 2) * (0.70 if bounce == 0 else 0.58)
        glass_body = np.clip((1.05 - u_bar) / 0.22, 0.0, 1.0)
        led_glow = edge_rail + inner_spine + glass_body * 0.05

        # Subtle synchronized wave pulse ONLY on interior bars (keeps outer mitered seams 100% solid & unbroken!)
        comet_phase = (t_c - phase_mod - strut_sym - bounce * 0.11) % 1.0
        comet_dist = np.minimum(comet_phase, 1.0 - comet_phase)
        comet_packet = np.exp(-(comet_dist * comet_dist) / 0.028)
        photon_pulse = 0.90 + 0.30 * comet_packet
        led_glow[:, 12:52] *= photon_pulse[:, 12:52]

        # Clean infinity-mirror chamber separation: solid bold outer frame on bounce 0, near-invisible seams on bounces > 0
        # so mirrored inner cubes repeat cleanly across the faces instead of tangling in grid lines!
        if bounce == 0:
            led_glow[:, :12] *= 1.05
            led_glow[:, 12:20] *= 0.95
            led_glow[:, 20:52] *= 1.05
        else:
            led_glow[:, :12] *= 0.08
            led_glow[:, 12:20] *= 0.62
            led_glow[:, 20:52] *= 1.02

        # Warm pink/peach light on inner core & inner bevels + cool cyan highlights along outer glass edges
        mid_loc = p + 0.5 * t_seg[:, None] * d
        mid_cam_y = (mid_loc @ cam_rot)[:, 1]
        up_m = mid_cam_y if flip_y else -mid_cam_y
        cyan_wash = np.clip((up_m + 0.02) / 1.02, 0.0, 1.0) ** 1.45

        contrib = led_glow @ _REP_COL
        # Warm peach-pink accent on inner cubic frame & core (stays clearly visible in bounce 0, 1, 2!)
        inner_peach = led_glow[:, 20:32].sum(axis=1)[:, None] * peach_tint * (0.34 + 0.24 * (1.0 - cyan_wash[:, None]))
        outer_cyan = led_glow[:, :20].sum(axis=1)[:, None] * cyan_tint * cyan_wash[:, None] * 0.52
        contrib += inner_peach + outer_cyan

        # Subtle warm pink-peach glow strictly hugging the ±0.135 heart cube
        heart_glow = np.exp(-np.min(dist2[:, 32:52], axis=-1) / (0.026 * 0.026)) * 0.24
        accum += throughput * peach_tint * heart_glow[:, None] / (1.0 + 0.22 * bounce)

        bounce_fade = 1.0 / (1.0 + 0.14 * bounce)
        accum += throughput * contrib * bounce_fade

        # Solid physical acrylic bar occlusion: outer mitered seams & diagonal struts clearly sit IN FRONT of mirror depths
        bar_occ_rim = np.clip((0.96 - np.min(u_bar[:, :12], axis=-1)) / 0.25, 0.0, 1.0) * 0.82 if bounce == 0 else 0.0
        bar_occ_outer = np.clip((0.95 - np.min(u_bar[:, 12:20], axis=-1)) / 0.28, 0.0, 1.0) * 0.74
        bar_occ_inner = np.clip((0.92 - np.min(u_bar[:, 20:52], axis=-1)) / 0.28, 0.0, 1.0) * 0.62
        occ_all = np.maximum(np.maximum(bar_occ_outer, bar_occ_inner), bar_occ_rim)
        throughput *= (1.0 - occ_all)[:, None]
        throughput = np.where(hit_core[:, None], throughput * np.array([[0.50, 0.40, 0.44]], dtype=np.float32), throughput)

        p = p + t_seg[:, None] * d
        p[np.arange(n_rays), hit_axis] -= np.sign(d[np.arange(n_rays), hit_axis]) * 1e-3
        d[np.arange(n_rays), hit_axis] *= -1.0
        throughput *= mirror_tint[None, :]

    # Ultra-crisp high-threshold bloom (keeps crossing lines distinct with sharp contrast!)
    raw_canvas = np.zeros((ss, ss, 3), dtype=np.float32)
    raw_canvas[idx_y, idx_x] = accum
    bright_only = np.maximum(0.0, raw_canvas - 1.24)
    sf = ss / 128.0
    bloom_tight = cv2.GaussianBlur(bright_only, (0, 0), sigmaX=max(0.50, 0.65 * sf), sigmaY=max(0.50, 0.65 * sf))

    ca_px = max(0.6, 0.40 * sf)
    m_r = np.float32([[1.0 + ca_px / ss, 0.0, -cx_s * ca_px / ss], [0.0, 1.0 + ca_px / ss, -cy_s * ca_px / ss]])
    m_b = np.float32([[1.0 - ca_px / ss, 0.0, cx_s * ca_px / ss], [0.0, 1.0 - ca_px / ss, cy_s * ca_px / ss]])
    bloom_ca = bloom_tight.copy()
    bloom_ca[:, :, 0] = cv2.warpAffine(bloom_tight[:, :, 0], m_r, (ss, ss), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    bloom_ca[:, :, 2] = cv2.warpAffine(bloom_tight[:, :, 2], m_b, (ss, ss), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)

    ext_bloom = bloom_ca * 0.10
    hdr_bloomed = raw_canvas + ext_bloom

    # Luminance-preserving highlight compression (keeps vivid cyan, crisp white, and warm pink/peach distinct!)
    lum_hdr = np.max(hdr_bloomed, axis=-1, keepdims=True)
    tone_full = hdr_bloomed / (1.0 + lum_hdr * 0.34)
    np.clip(tone_full, 0.0, 1.0, out=tone_full)

    bloom_lum = np.max(ext_bloom, axis=-1)
    edge_soft_a = np.clip(bloom_lum * 0.78, 0.0, 0.88)
    final_alpha = np.maximum(alpha_map, edge_soft_a)
    edge_fade = np.ones((ss, ss), dtype=np.float32)
    edge_fade[:2, :] *= np.array([[0.0], [0.5]], dtype=np.float32)
    edge_fade[-2:, :] *= np.array([[0.5], [0.0]], dtype=np.float32)
    edge_fade[:, :2] *= np.array([[0.0, 0.5]], dtype=np.float32)
    edge_fade[:, -2:] *= np.array([[0.5, 0.0]], dtype=np.float32)
    final_alpha *= edge_fade

    # Pure cube only + sleek crystal pinpoint right on stationary V0=(14,14) corner
    canvas = np.zeros((ss, ss, 4), dtype=np.float32)
    canvas[:, :, :3] = tone_full
    canvas[:, :, 3] = final_alpha

    if show_fx:
        sc_f = ss / 64.0
        cube_px_r = ss * sc_world
        vc = np.array([-1.0, -1.0, -1.0], dtype=np.float32) @ cam_rot
        sz = d3 / max(0.85, d3 - float(vc[2]))
        v0x = cx_s + float(vc[0]) * sz * cube_px_r
        v0y = (cy_s - float(vc[1]) * sz * cube_px_r) if flip_y else (cy_s + float(vc[1]) * sz * cube_px_r)

        cap_buf = np.zeros((ss, ss, 4), dtype=np.float32)
        cv2.circle(cap_buf, (int(round(v0x * 16)), int(round(v0y * 16))),
                   max(2, int(round(0.85 * sc_f * 16))), (0.04, 0.14, 0.22, 0.92), -1, cv2.LINE_AA, shift=4)
        cv2.circle(cap_buf, (int(round(v0x * 16)), int(round(v0y * 16))),
                   max(2, int(round(0.54 * sc_f * 16))), (0.96, 1.00, 1.00, 1.0), -1, cv2.LINE_AA, shift=4)

        sa = cap_buf[:, :, 3:4]
        da = canvas[:, :, 3:4]
        out_a = sa + da * (1.0 - sa)
        safe_a = np.maximum(1e-5, out_a)
        out_rgb = (cap_buf[:, :, :3] * sa + canvas[:, :, :3] * da * (1.0 - sa)) / safe_a
        canvas[:, :, :3] = np.where(out_a > 1e-4, out_rgb, 0.0)
        canvas[:, :, 3:4] = out_a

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
    """Render vertex-locked spinning 8-bounce dense HyperCube (hotspot never moves)."""
    tau = 2.0 * math.pi
    t = (phase % 1.0) * tau

    if mode == "busy":
        r_world = _rot3(0, 0.36) @ _rot3(1, t)
        cam_rot = r_world.T
        return _raytrace_replica_frame(
            size=size,
            cam_rot=cam_rot,
            d3=3.8,
            sc_world=0.180,
            cx_px=size * 0.50,
            cy_px=size * 0.50,
            flip_y=True,
            n_bounces=6,
            phase=phase,
            show_fx=False,
        )

    # Seamless 120-deg (2pi/3) 3-fold symmetry spin around body diagonal -> 6s full rotation, ultra-smooth 60 FPS!
    p_off = 0.08 if mode == "hand" else 0.0
    p_eff = (phase + p_off) % 1.0
    t_120 = p_eff * (tau / 3.0)
    r_spin = _rot3(0, 0.08 * math.sin(p_eff * tau)) @ _rot3(2, t_120)
    r4 = _BASIS_DIAG @ r_spin @ _BASIS_DIAG.T
    cam_rot = r4.T @ _CAM_LOCKED.T
    d3 = 3.8
    sc_world = 0.188

    v0_cam = np.array([-1.0, -1.0, -1.0], dtype=np.float32) @ cam_rot
    v0_xy = v0_cam[:2] * (d3 / max(0.85, d3 - float(v0_cam[2])))
    tip_px = np.array([14.0 * size / 64.0, 14.0 * size / 64.0], dtype=np.float32)
    center_px = tip_px - v0_xy * (size * sc_world)
    return _raytrace_replica_frame(
        size=size,
        cam_rot=cam_rot,
        d3=d3,
        sc_world=sc_world,
        cx_px=float(center_px[0]),
        cy_px=float(center_px[1]),
        flip_y=False,
        n_bounces=6,
        phase=p_eff,
        show_fx=True,
    )
