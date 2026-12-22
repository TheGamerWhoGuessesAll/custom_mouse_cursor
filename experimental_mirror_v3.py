import math
import numpy as np
from PIL import Image


def _build_v3_struts():
    """Minimal, high-contrast LED struts: bright solid-core cube + subtle dark-glass frame/rails (no spiderweb)."""
    cube_v = np.array(
        [[1.0 if (i & (1 << b)) else -1.0 for b in range(3)] for i in range(8)],
        dtype=np.float32,
    )
    cube_e = [(i, j) for i in range(8) for j in range(i + 1, 8) if bin(i ^ j).count("1") == 1]

    a_list = []
    b_list = []
    col_list = []
    rad_list = []

    # 1. Outer glass edge bevels (±0.992): subtle dark cyan glass edge (bounce 0 only)
    for i, j in cube_e:
        a_list.append(cube_v[i] * 0.992)
        b_list.append(cube_v[j] * 0.992)
        col_list.append([0.24, 0.56, 0.72])
        rad_list.append(0.018)

    # 2. 8 Diagonal Corner Rails (±0.28 -> ±0.992): sleek subtle silver-cyan rails (dimmed on bounces)
    for k in range(8):
        a_list.append(cube_v[k] * 0.28)
        b_list.append(cube_v[k] * 0.992)
        col_list.append([0.36, 0.58, 0.74])
        rad_list.append(0.016)

    # 3. Central Solid-Mirror Core Cube (±0.28): BRIGHT champagne-rose/white LEDs — the hero of every mirror bounce!
    for i, j in cube_e:
        a_list.append(cube_v[i] * 0.28)
        b_list.append(cube_v[j] * 0.28)
        col_list.append([1.00, 0.90, 0.84])
        rad_list.append(0.022)

    a_arr = np.array(a_list, dtype=np.float32)
    b_arr = np.array(b_list, dtype=np.float32)
    v_arr = b_arr - a_arr
    vv_arr = np.sum(v_arr * v_arr, axis=1).astype(np.float32)
    col_arr = np.array(col_list, dtype=np.float32)
    rad_arr = np.array(rad_list, dtype=np.float32)
    return a_arr, v_arr, vv_arr, col_arr, rad_arr


_V3_A, _V3_V, _V3_VV, _V3_COL, _V3_RAD = _build_v3_struts()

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


_CAM_LOCKED = _build_cam_mat(np.array([0.34, 0.38, -0.86], dtype=np.float32))


def render_experimental_v3_cursor(
    size: int,
    mode: str,
    phase: float,
    c_near_np: np.ndarray,
    c_far_np: np.ndarray,
    c_core_np: np.ndarray,
    c_body_np: np.ndarray,
) -> Image.Image:
    """Raytrace a true strong-perspective 6-bounce infinity-mirror cube with crisp solid floating cubes."""
    ss = min(256, max(96, size * 2)) if size < 192 else size
    tau = 2.0 * math.pi
    t = (phase % 1.0) * tau

    # Stronger perspective (closer camera d3=3.2) so each mirror bounce visibly shrinks into infinity!
    if mode == "busy":
        r_world = _rot3(0, 0.42) @ _rot3(1, t)
        cam_rot = r_world.T
        d3 = 3.2
        sc_world = 0.165
        cx_px, cy_px = ss * 0.5, ss * 0.5
    else:
        p_off = 0.08 if mode == "hand" else 0.0
        t_eff = ((phase + p_off) % 1.0) * tau
        r_spin = _rot3(0, 0.12 * math.sin(t_eff * 2.0)) @ _rot3(2, t_eff)
        r4 = _BASIS_DIAG @ r_spin @ _BASIS_DIAG.T
        cam_rot = r4.T @ _CAM_LOCKED.T
        d3 = 3.3
        sc_world = 0.162
        v0_cam = np.array([-1.0, -1.0, -1.0], dtype=np.float32) @ cam_rot
        v0_xy = v0_cam[:2] * (d3 / max(0.85, d3 - float(v0_cam[2])))
        tip_px = np.array([16.0 * ss / 64.0, 16.0 * ss / 64.0], dtype=np.float32)
        center_px = tip_px - v0_xy * (ss * sc_world)
        cx_px, cy_px = float(center_px[0]), float(center_px[1])

    inv_sc = 1.0 / (ss * sc_world)
    ys, xs = np.mgrid[0:ss, 0:ss].astype(np.float32)
    px_n = (xs + 0.5 - cx_px) * inv_sc
    py_n = (ys + 0.5 - cy_px) * inv_sc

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
    fresnel = 0.02 + 0.16 * ((1.0 - ndotv) ** 2.8)

    # Deep obsidian-teal mirror void + cyan-turquoise glass top sheen
    accum = np.zeros((n_rays, 3), dtype=np.float32)
    accum += np.array([0.005, 0.016, 0.026], dtype=np.float32)[None, :]
    accum += np.array([0.06, 0.44, 0.64], dtype=np.float32)[None, :] * fresnel[:, None]

    p = p + d * 1e-3
    throughput = np.ones((n_rays, 3), dtype=np.float32)
    # High reflectivity so 6 bounces of floating cubes stay vivid & unmistakable!
    mirror_tint = np.array([0.80, 0.88, 0.94], dtype=np.float32)

    a_s = _V3_A[None, :, :]
    v_s = _V3_V[None, :, :]
    vv_s = _V3_VV[None, :]
    rad2_s = (_V3_RAD * _V3_RAD)[None, :]

    n_bounces = 6
    for bounce in range(n_bounces):
        inv_d = 1.0 / np.where(np.abs(d) < 1e-6, np.sign(d + 1e-9) * 1e-6, d)
        t_walls = np.where(d > 0.0, 1.0 - p, -1.0 - p) * inv_d
        t_walls = np.maximum(1e-4, t_walls)
        hit_axis = np.argmin(t_walls, axis=-1)
        t_seg = t_walls[np.arange(n_rays), hit_axis]

        # Solid dark-mirrored 0.28 core cube: every bounce reflects clean solid glowing cubes!
        tc_neg = (-0.28 - p) * inv_d
        tc_pos = (0.28 - p) * inv_d
        tc_min = np.max(np.minimum(tc_neg, tc_pos), axis=-1)
        tc_max = np.min(np.maximum(tc_neg, tc_pos), axis=-1)
        hit_core = (tc_max > np.maximum(0.0, tc_min)) & (tc_min < t_seg)
        t_eff_seg = np.where(hit_core, np.maximum(1e-4, tc_min), t_seg)

        u_seg = t_eff_seg[:, None] * d
        aa = t_eff_seg * t_eff_seg
        w0 = p[:, None, :] - a_s

        cc = np.einsum("ni,si->ns", u_seg, _V3_V)
        dd = np.einsum("ni,nsi->ns", u_seg, w0)
        ee = np.einsum("si,nsi->ns", _V3_V, w0)

        denom = aa[:, None] * vv_s - cc * cc
        safe_denom = np.where(denom > 1e-7, denom, 1.0)
        s_n = np.where(denom > 1e-7, cc * ee - vv_s * dd, 0.0)
        s_c = np.clip(s_n / safe_denom, 0.0, 1.0)
        t_c = np.clip((cc * s_c + ee) / np.maximum(1e-6, vv_s), 0.0, 1.0)
        s_c = np.clip((cc * t_c - dd) / np.maximum(1e-6, aa[:, None]), 0.0, 1.0)

        diff = w0 + s_c[:, :, None] * u_seg[:, None, :] - t_c[:, :, None] * v_s
        dist2 = np.sum(diff * diff, axis=-1)

        led_glow = np.exp(-dist2 / (rad2_s * 0.50)) * 1.85 + np.exp(-dist2 / (rad2_s * 2.4)) * 0.22
        # Keep outer frame + diagonal rails subtle on deeper bounces so the floating cubes pop cleanly
        if bounce > 0:
            led_glow[:, :12] *= 0.12
            led_glow[:, 12:20] *= 0.35

        bounce_fade = 1.0 / (1.0 + 0.12 * bounce)
        accum += throughput * (led_glow @ _V3_COL) * bounce_fade

        # Occlude rays behind the solid 0.28 cube so each reflected cube reads as a solid 3D object
        throughput = np.where(hit_core[:, None], throughput * 0.12, throughput)

        p = p + t_seg[:, None] * d
        p[np.arange(n_rays), hit_axis] -= np.sign(d[np.arange(n_rays), hit_axis]) * 1e-3
        d[np.arange(n_rays), hit_axis] *= -1.0
        throughput *= mirror_tint[None, :]

    rgb = accum / (1.0 + accum * 0.35)
    np.clip(rgb, 0.0, 1.0, out=rgb)

    canvas = np.zeros((ss, ss, 4), dtype=np.float32)
    canvas[idx_y, idx_x, :3] = rgb
    canvas[:, :, 3] = alpha_map
    out_u8 = np.round(np.clip(canvas, 0.0, 1.0) * 255.0).astype(np.uint8)
    im = Image.fromarray(out_u8, "RGBA")
    if ss != size:
        im = im.resize((size, size), Image.Resampling.LANCZOS)
    return im
