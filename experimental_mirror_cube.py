import math
import numpy as np
from PIL import Image


def _build_sculpture_struts():
    """Build the 44 physical LED struts of the HyperCube sculpture in [-1, 1]^3."""
    cube_v = np.array(
        [[1.0 if (i & (1 << b)) else -1.0 for b in range(3)] for i in range(8)],
        dtype=np.float32,
    )
    cube_e = [(i, j) for i in range(8) for j in range(i + 1, 8) if bin(i ^ j).count("1") == 1]

    a_list = []
    b_list = []
    col_list = []
    rad_list = []

    # 1. Outer glass frame LEDs (±1.0): Electric cyan-ice
    for i, j in cube_e:
        a_list.append(cube_v[i] * 0.992)
        b_list.append(cube_v[j] * 0.992)
        col_list.append([0.42, 0.88, 1.00])
        rad_list.append(0.030)

    # 2. Central Hero Cube LEDs (±0.36): Bright white-champagne
    for i, j in cube_e:
        a_list.append(cube_v[i] * 0.36)
        b_list.append(cube_v[j] * 0.36)
        col_list.append([1.00, 0.93, 0.88])
        rad_list.append(0.026)

    # 3. 8 Main Diagonal Corner Struts (±0.36 -> ±1.0): Crisp ice-white/silver
    for k in range(8):
        a_list.append(cube_v[k] * 0.36)
        b_list.append(cube_v[k] * 0.992)
        col_list.append([0.82, 0.94, 1.00])
        rad_list.append(0.026)

    # 4. Inner Core Cube (±0.18): Warm rose-gold / champagne core
    for i, j in cube_e:
        a_list.append(cube_v[i] * 0.18)
        b_list.append(cube_v[j] * 0.18)
        col_list.append([1.00, 0.72, 0.58])
        rad_list.append(0.020)

    a_arr = np.array(a_list, dtype=np.float32)
    b_arr = np.array(b_list, dtype=np.float32)
    v_arr = b_arr - a_arr
    vv_arr = np.sum(v_arr * v_arr, axis=1).astype(np.float32)
    col_arr = np.array(col_list, dtype=np.float32)
    rad_arr = np.array(rad_list, dtype=np.float32)
    return a_arr, v_arr, vv_arr, col_arr, rad_arr


_STRUT_A, _STRUT_V, _STRUT_VV, _STRUT_COL, _STRUT_RAD = _build_sculpture_struts()

# 3D orthonormal basis around body diagonal (1, 1, 1)/sqrt(3) so V0=(-1,-1,-1) stays pinned to hotspot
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


def render_experimental_mirror_cursor(
    size: int,
    mode: str,
    phase: float,
    c_near_np: np.ndarray,
    c_far_np: np.ndarray,
    c_core_np: np.ndarray,
    c_body_np: np.ndarray,
) -> Image.Image:
    """Raytrace a 6-bounce optical two-way mirror HyperCube with real interior LED reflections."""
    # Oversample 2x for small/medium cursors, cap at 256 for fast builds
    ss = min(256, max(96, size * 2)) if size < 192 else size
    tau = 2.0 * math.pi
    t = (phase % 1.0) * tau

    if mode == "busy":
        r_world = _rot3(0, 0.42) @ _rot3(1, t)
        cam_rot = r_world.T
        d3 = 5.0
        sc_world = 0.185
        cx_px, cy_px = ss * 0.5, ss * 0.5
    else:
        p_off = 0.08 if mode == "hand" else 0.0
        t_eff = ((phase + p_off) % 1.0) * tau
        r_spin = _rot3(0, 0.14 * math.sin(t_eff * 2.0)) @ _rot3(2, t_eff)
        r4 = _BASIS_DIAG @ r_spin @ _BASIS_DIAG.T
        cam_rot = r4.T @ _CAM_LOCKED.T
        d3 = 5.2
        sc_world = 0.180
        # Pin V0 = (-1, -1, -1) to hotspot (16, 16) in 64px coords
        v0_cam = np.array([-1.0, -1.0, -1.0], dtype=np.float32) @ cam_rot
        v0_xy = v0_cam[:2] * (d3 / max(0.85, d3 - float(v0_cam[2])))
        tip_px = np.array([16.0 * ss / 64.0, 16.0 * ss / 64.0], dtype=np.float32)
        center_px = tip_px - v0_xy * (ss * sc_world)
        cx_px, cy_px = float(center_px[0]), float(center_px[1])

    # Build camera-space rays for all pixels, then transform into cube local space [-1, 1]^3
    inv_sc = 1.0 / (ss * sc_world)
    ys, xs = np.mgrid[0:ss, 0:ss].astype(np.float32)
    px_n = (xs + 0.5 - cx_px) * inv_sc
    py_n = (ys + 0.5 - cy_px) * inv_sc

    # Perspective ray from camera (0, 0, d3) through z=0 plane at (px_n, py_n, 0)
    ro_cam = np.array([0.0, 0.0, d3], dtype=np.float32)
    rd_cam = np.stack([px_n, py_n, np.full_like(px_n, -d3)], axis=-1)
    rd_cam /= np.linalg.norm(rd_cam, axis=-1, keepdims=True)

    # Transform rays into cube local space: cam_rot maps local->cam, so cam_rot.T maps cam->local
    mat_inv = cam_rot.T
    ro_loc = ro_cam @ mat_inv
    rd_loc = rd_cam @ mat_inv
    inv_rd = 1.0 / np.where(np.abs(rd_loc) < 1e-6, np.sign(rd_loc + 1e-9) * 1e-6, rd_loc)

    # Slab intersection with [-1, 1]^3
    t_neg = (-1.0 - ro_loc) * inv_rd
    t_pos = (1.0 - ro_loc) * inv_rd
    t_min_v = np.minimum(t_neg, t_pos)
    t_max_v = np.maximum(t_neg, t_pos)
    t_enter = np.max(t_min_v, axis=-1)
    t_exit = np.min(t_max_v, axis=-1)

    hit_mask = (t_exit > np.maximum(0.0, t_enter))
    # Anti-aliased outer silhouette alpha from distance to slab boundary
    aa_margin = (t_exit - t_enter) / np.maximum(1e-4, inv_sc * 1.35)
    alpha_map = np.clip(aa_margin, 0.0, 1.0).astype(np.float32)

    idx_y, idx_x = np.nonzero(hit_mask)
    if len(idx_x) == 0:
        return Image.new("RGBA", (size, size), (0, 0, 0, 0))

    # Active rays (N, 3)
    p = ro_loc[None, :] + t_enter[idx_y, idx_x, None] * rd_loc[idx_y, idx_x]
    d = rd_loc[idx_y, idx_x].copy()
    n_rays = len(idx_x)

    # Entry face normal for Fresnel glass sheen
    t_en_sel = t_min_v[idx_y, idx_x]
    enter_axis = np.argmax(t_en_sel, axis=-1)
    n_enter = np.zeros_like(d)
    n_enter[np.arange(n_rays), enter_axis] = -np.sign(d[np.arange(n_rays), enter_axis])
    ndotv = np.abs(np.sum(d * n_enter, axis=-1))
    fresnel = 0.03 + 0.18 * ((1.0 - ndotv) ** 2.8)

    # Deep obsidian-sapphire glass base + exterior cyan Fresnel reflection
    accum = np.zeros((n_rays, 3), dtype=np.float32)
    accum += np.array([0.004, 0.014, 0.032], dtype=np.float32)[None, :]
    accum += np.array([0.12, 0.62, 0.88], dtype=np.float32)[None, :] * fresnel[:, None]

    # Nudge ray slightly inside [-1, 1]^3
    p = p + d * 1e-3
    throughput = np.ones((n_rays, 3), dtype=np.float32)
    mirror_tint = np.array([0.60, 0.78, 0.90], dtype=np.float32)

    # Pre-broadcast strut constants
    a_s = _STRUT_A[None, :, :]       # (1, S, 3)
    v_s = _STRUT_V[None, :, :]       # (1, S, 3)
    vv_s = _STRUT_VV[None, :]        # (1, S)
    col_s = _STRUT_COL[None, :, :]   # (1, S, 3)
    rad_s = _STRUT_RAD[None, :]      # (1, S)

    n_bounces = 6
    for bounce in range(n_bounces):
        # Distance to exit [-1, 1]^3 along d
        inv_d = 1.0 / np.where(np.abs(d) < 1e-6, np.sign(d + 1e-9) * 1e-6, d)
        t_walls = np.where(d > 0.0, 1.0 - p, -1.0 - p) * inv_d
        t_walls = np.maximum(1e-4, t_walls)
        hit_axis = np.argmin(t_walls, axis=-1)
        t_seg = t_walls[np.arange(n_rays), hit_axis]

        # Segment u = t_seg * d, closest approach to all 44 struts
        u_seg = t_seg[:, None] * d  # (N, 3)
        aa = t_seg * t_seg          # (N,) since |d| == 1
        w0 = p[:, None, :] - a_s    # (N, S, 3)

        cc = np.einsum("ni,si->ns", u_seg, _STRUT_V)
        dd = np.einsum("ni,nsi->ns", u_seg, w0)
        ee = np.einsum("si,nsi->ns", _STRUT_V, w0)

        denom = aa[:, None] * vv_s - cc * cc
        safe_denom = np.where(denom > 1e-7, denom, 1.0)
        s_n = np.where(denom > 1e-7, cc * ee - vv_s * dd, 0.0)
        t_n = np.where(denom > 1e-7, aa[:, None] * ee - cc * dd, ee)

        s_c = np.clip(s_n / safe_denom, 0.0, 1.0)
        t_c = np.clip((cc * s_c + ee) / np.maximum(1e-6, vv_s), 0.0, 1.0)
        s_c = np.clip((cc * t_c - dd) / np.maximum(1e-6, aa[:, None]), 0.0, 1.0)

        diff = w0 + s_c[:, :, None] * u_seg[:, None, :] - t_c[:, :, None] * v_s
        dist2 = np.sum(diff * diff, axis=-1)  # (N, S)

        # Sharp LED core + soft volumetric halo
        r2 = rad_s * rad_s
        core_glow = np.exp(-dist2 / (r2 * 0.42)) * 1.45 + np.exp(-dist2 / (r2 * 3.6)) * 0.34
        # Slight distance attenuation within the deep mirror tunnel
        bounce_fade = 1.0 / (1.0 + 0.14 * bounce)
        led_contrib = core_glow @ _STRUT_COL
        accum += throughput * led_contrib * bounce_fade

        # Physical strut occlusion on bounce 0 so foreground bars sit cleanly in front
        if bounce == 0:
            min_d2 = np.min(dist2, axis=-1)
            occ = np.exp(-min_d2 / (0.018 * 0.018)) * 0.55
            throughput *= (1.0 - occ)[:, None]

        # Advance to wall and reflect
        p = p + t_seg[:, None] * d
        p[np.arange(n_rays), hit_axis] -= np.sign(d[np.arange(n_rays), hit_axis]) * 1e-3
        d[np.arange(n_rays), hit_axis] *= -1.0
        throughput *= mirror_tint[None, :]

    # Tone-map HDR accumulated light into crisp [0, 1] sRGB
    rgb = accum / (1.0 + accum * 0.38)
    np.clip(rgb, 0.0, 1.0, out=rgb)

    canvas = np.zeros((ss, ss, 4), dtype=np.float32)
    canvas[idx_y, idx_x, :3] = rgb
    canvas[:, :, 3] = alpha_map
    out_u8 = np.round(np.clip(canvas, 0.0, 1.0) * 255.0).astype(np.uint8)
    im = Image.fromarray(out_u8, "RGBA")
    if ss != size:
        im = im.resize((size, size), Image.Resampling.LANCZOS)
    return im
