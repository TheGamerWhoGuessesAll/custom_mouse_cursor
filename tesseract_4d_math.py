import math
import numpy as np

# Canonical unit 4D hypercube [-1, 1]^4: 16 vertices, 32 edges, 24 square faces
VERTS_4D = np.array(
    [[1.0 if (i & (1 << b)) else -1.0 for b in range(4)] for i in range(16)],
    dtype=np.float64,
)
EDGES_4D: list[tuple[int, int]] = [
    (i, j) for i in range(16) for j in range(i + 1, 16) if bin(i ^ j).count("1") == 1
]
FACES_4D: list[tuple[int, int, int, int]] = [
    (i, i ^ (1 << b1), i ^ (1 << b1) ^ (1 << b2), i ^ (1 << b2))
    for i in range(16)
    for b1 in range(4)
    for b2 in range(b1 + 1, 4)
    if ((i >> b1) & 1) == 0 and ((i >> b2) & 1) == 0
]

# Orthonormal R^4 basis with e4 = (1, 1, 1, 1)/2 so any SO(3) rotation in span(e1,e2,e3) fixes V0=(-1,-1,-1,-1)
_D4 = np.array([1.0, 1.0, 1.0, 1.0]) * 0.5
_E1 = np.array([1.0, -1.0, 0.0, 0.0]) / math.sqrt(2.0)
_E2 = np.array([1.0, 1.0, -2.0, 0.0]) / math.sqrt(6.0)
_E3 = np.array([1.0, 1.0, 1.0, -3.0]) / math.sqrt(12.0)
_BASIS_DIAG = np.stack([_E1, _E2, _E3, _D4], axis=1)


def _rot_plane(i: int, j: int, ang: float) -> np.ndarray:
    m = np.eye(4, dtype=np.float64)
    c, s = math.cos(ang), math.sin(ang)
    m[i, i], m[i, j] = c, -s
    m[j, i], m[j, j] = s, c
    return m


def _build_locked_cam(target_d: np.ndarray) -> np.ndarray:
    td = target_d / np.linalg.norm(target_d)
    c1 = np.array([1.0, -1.0, 0.0, 0.0])
    c1 -= np.dot(c1, td) * td
    c1 /= np.linalg.norm(c1)
    c2 = np.array([0.0, 0.0, 1.0, 0.0])
    c2 -= np.dot(c2, td) * td + np.dot(c2, c1) * c1
    c2 /= np.linalg.norm(c2)
    c3 = np.array([0.0, 0.0, 0.0, 1.0])
    c3 -= np.dot(c3, td) * td + np.dot(c3, c1) * c1 + np.dot(c3, c2) * c2
    c3 /= np.linalg.norm(c3)
    if np.linalg.det(np.stack([c1, c2, c3, td], axis=1)) < 0:
        c3 = -c3
    return np.stack([c1, c2, c3, td], axis=1) @ _BASIS_DIAG.T


_CAM_LOCKED = _build_locked_cam(np.array([0.48, 0.48, 0.16, -0.72]))


# 32 deterministic interior 4D cosmic stars & nebula knots in [-0.78, 0.78]^4 (golden-ratio quasi-random)
def _build_cosmic_stars(count: int = 32) -> np.ndarray:
    primes = (0.61803398875, 0.32471795724, 0.22074408460, 0.16730397826)
    pts = np.zeros((count, 4), dtype=np.float64)
    for k in range(count):
        for d in range(4):
            u = ((k + 0.5) * primes[d] + 0.13 * (d + 1)) % 1.0
            pts[k, d] = (u * 2.0 - 1.0) * 0.76
    return pts


COSMIC_STARS_4D = _build_cosmic_stars(32)


# Canonical 6 square faces of the 8-vertex unit 3D cube [-1, 1]^3
OUTER_FACES_3D: list[tuple[int, int, int, int]] = [
    (0, 1, 3, 2), (4, 5, 7, 6),
    (0, 1, 5, 4), (2, 3, 7, 6),
    (0, 2, 6, 4), (1, 3, 7, 5),
]

# 3D orthonormal basis around body diagonal (1,1,1)/sqrt(3) for distortion-free spinning HyperCube
_D3 = np.array([1.0, 1.0, 1.0]) / math.sqrt(3.0)
_U1 = np.array([1.0, -1.0, 0.0]) / math.sqrt(2.0)
_U2 = np.array([1.0, 1.0, -2.0]) / math.sqrt(6.0)
_BASIS_3D_DIAG = np.stack([_U1, _U2, _D3], axis=1)


def _rot_3d_to_4d(m3: np.ndarray) -> np.ndarray:
    m4 = np.eye(4, dtype=np.float64)
    m4[:3, :3] = m3
    return m4


def _build_3d_cam(view_dir: np.ndarray) -> np.ndarray:
    vd = view_dir / np.linalg.norm(view_dir)
    c1 = np.array([1.0, -1.0, 0.0])
    c1 -= np.dot(c1, vd) * vd
    c1 /= np.linalg.norm(c1)
    c2 = np.cross(vd, c1)
    c2 /= np.linalg.norm(c2)
    return _rot_3d_to_4d(np.stack([c1, c2, vd], axis=1) @ _BASIS_3D_DIAG.T)


_CAM_3D_SCULPTURE = _build_3d_cam(np.array([0.38, 0.42, -0.82]))


def _build_infinity_lattice() -> tuple[np.ndarray, list[tuple[int, int, int]], list[tuple[tuple[int, int, int, int], int]]]:
    """Build HyperCube Infinity-Mirror Sculpture lattice: single crisp 3D outer cube + central core + 6 face mirrors + 8 corner pockets."""
    cube3d_v = np.array(
        [[1.0 if (i & (1 << b)) else -1.0 for b in range(3)] + [0.0] for i in range(8)],
        dtype=np.float64,
    )
    cube3d_e = [(i, j) for i in range(8) for j in range(i + 1, 8) if bin(i ^ j).count("1") == 1]

    verts_list: list[np.ndarray] = [cube3d_v.copy()]  # Tier 0: indices 0..7 (single crisp 3D outer glass cube)
    edges: list[tuple[int, int, int]] = [(i, j, 0) for i, j in cube3d_e]
    chamber_quads: list[tuple[tuple[int, int, int, int], int]] = []
    offset = 8

    def _add_3d_chamber(cx: float, cy: float, cz: float, cw: float, half: float, tier: int, w_span: float = 0.0, add_quads: bool = False) -> int:
        nonlocal offset
        start = offset
        v = cube3d_v * half
        if w_span > 0.0:
            v[:, 3] = np.array([-w_span if (i & 1) ^ ((i >> 1) & 1) ^ ((i >> 2) & 1) else w_span for i in range(8)])
        v[:, 0] += cx
        v[:, 1] += cy
        v[:, 2] += cz
        v[:, 3] += cw
        verts_list.append(v)
        for i, j in cube3d_e:
            edges.append((offset + i, offset + j, tier))
        if add_quads:
            for a, b, c, d in OUTER_FACES_3D:
                chamber_quads.append(((offset + a, offset + b, offset + c, offset + d), tier))
        offset += 8
        return start

    # Central Hero Cube (0.35) + Rose-Gold Core Cube (0.18)
    hero_start = _add_3d_chamber(0.0, 0.0, 0.0, 0.0, 0.35, 1, w_span=0.05, add_quads=True)
    _add_3d_chamber(0.0, 0.0, 0.0, 0.0, 0.18, 2, w_span=0.03, add_quads=True)

    # 8 Main Diagonal Corner Struts connecting outer cube (0..7) directly to central hero (8..15)
    for k in range(8):
        edges.append((k, hero_start + k, 7))

    # Helper: add a full reflected Tesseract unit (inner cube + 8 diagonal struts to its outer room corners)
    def _add_mirror_room(cx: float, cy: float, cz: float, cube_tier: int, strut_tier: int, frame_tier: int | None = None):
        nonlocal offset
        inner_s = _add_3d_chamber(cx, cy, cz, 0.0, 0.35, cube_tier, w_span=0.04, add_quads=(cube_tier == 4))
        outer_s = offset
        v_room = cube3d_v.copy()
        v_room[:, 0] += cx
        v_room[:, 1] += cy
        v_room[:, 2] += cz
        verts_list.append(v_room)
        for k in range(8):
            edges.append((inner_s + k, outer_s + k, strut_tier))
        if frame_tier is not None:
            for i, j in cube3d_e:
                edges.append((outer_s + i, outer_s + j, frame_tier))
        offset += 8

    # 6 First-Bounce Mirror Rooms behind the 6 glass walls (±2 on one axis)
    for axis in range(3):
        for sign in (-1.0, 1.0):
            p = [0.0, 0.0, 0.0]
            p[axis] = 2.0 * sign
            _add_mirror_room(p[0], p[1], p[2], cube_tier=4, strut_tier=7, frame_tier=6)

    # 12 Diagonal Edge-Bounce Mirror Rooms (±2 on two axes)
    for a1 in range(3):
        for a2 in range(a1 + 1, 3):
            for s1 in (-1.0, 1.0):
                for s2 in (-1.0, 1.0):
                    p = [0.0, 0.0, 0.0]
                    p[a1] = 2.0 * s1
                    p[a2] = 2.0 * s2
                    _add_mirror_room(p[0], p[1], p[2], cube_tier=6, strut_tier=5)

    # 6 Deep 2nd-Bounce Mirror Rooms (±4 on one axis) for true infinite-depth recession
    for axis in range(3):
        for sign in (-1.0, 1.0):
            p = [0.0, 0.0, 0.0]
            p[axis] = 4.0 * sign
            _add_mirror_room(p[0], p[1], p[2], cube_tier=5, strut_tier=5)

    # 2 Subtle Deep Wall Mirror Frames per outer face (256px+ closeups as Tier 8)
    for f in OUTER_FACES_3D:
        f_verts = cube3d_v[list(f)]
        f_ctr = f_verts.mean(axis=0, keepdims=True)
        for s_step in (0.86, 0.68):
            inward = 1.0 - (1.0 - s_step) * 0.90
            verts_list.append(f_ctr * inward + (f_verts - f_ctr) * s_step)
            for idx_e in range(4):
                edges.append((offset + idx_e, offset + ((idx_e + 1) & 3), 8))
            offset += 4

    return np.vstack(verts_list), edges, chamber_quads


INF_VERTS_4D, INF_EDGES_4D, INF_CHAMBER_QUADS = _build_infinity_lattice()


def _apply_4d_perspective(vc: np.ndarray, d4: float, d3: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    w = vc[:, 3]
    sw = d4 / np.maximum(0.65, d4 - w)
    v3 = vc[:, :3] * sw[:, None]
    z3 = v3[:, 2]
    sz = d3 / np.maximum(0.85, d3 - z3)
    xy = v3[:, :2] * sz[:, None]
    return xy, z3, w


def project_tesseract_locked(
    phase: float,
    size: int,
    hx64: float = 16.0,
    hy64: float = 16.0,
    px_scale_frac: float = 0.144,
    return_stars: bool = False,
    return_lattice: bool = False,
) -> tuple:
    """Project real 4D hypercube (plus optional cosmic stars & infinity-mirror lattice) with V0 pinned to hotspot."""
    tau = 2.0 * math.pi
    t = (phase % 1.0) * tau
    if return_lattice:
        r_3d = _rot_plane(1, 2, 0.14 * math.sin(t * 2.0)) @ _rot_plane(0, 1, t)
        r4 = _rot_3d_to_4d(_BASIS_3D_DIAG @ r_3d[:3, :3] @ _BASIS_3D_DIAG.T)
        mat = r4.T @ _CAM_3D_SCULPTURE.T
        src = np.vstack([INF_VERTS_4D, COSMIC_STARS_4D])
        xy, z3, w = _apply_4d_perspective(src @ mat, d4=4.5, d3=5.6)
    else:
        r_perp = _rot_plane(1, 2, 0.20 + 0.08 * math.sin(t * 2.0)) @ _rot_plane(0, 1, t)
        r4 = _BASIS_DIAG @ r_perp @ _BASIS_DIAG.T
        mat = r4.T @ _CAM_LOCKED.T
        src = np.vstack([VERTS_4D, COSMIC_STARS_4D]) if return_stars else VERTS_4D
        xy, z3, w = _apply_4d_perspective(src @ mat, d4=3.62, d3=5.45)

    sc = size / 64.0
    tip_px = np.array([hx64 * sc, hy64 * sc], dtype=np.float64)
    pts = (xy - xy[0:1]) * (size * px_scale_frac) + tip_px[None, :]
    if return_lattice:
        nv = len(INF_VERTS_4D)
        return pts[:nv], z3[:nv], w[:nv], pts[nv:], z3[nv:], w[nv:]
    if return_stars:
        return pts[:16], z3[:16], w[:16], pts[16:], z3[16:], w[16:]
    return pts, z3, w


def project_tesseract_busy(
    phase: float,
    size: int,
    scale_frac: float = 0.155,
    return_lattice: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Project centered double-isoclinic 4D hypercube + interior cosmic stars/infinity lattice cleanly."""
    if return_lattice:
        tau = 2.0 * math.pi
        t = (phase % 1.0) * tau
        r_spin = _rot_plane(0, 2, t) @ _rot_plane(0, 1, 0.42 + 0.18 * math.sin(t))
        r_tilt = _rot_plane(1, 2, 0.48)
        mat = (r_tilt @ r_spin).T
        src = np.vstack([INF_VERTS_4D, COSMIC_STARS_4D])
        xy, z3, w = _apply_4d_perspective(src @ mat, d4=4.5, d3=5.5)
    else:
        t_q = (phase % 1.0) * (math.pi * 0.5)
        r_iso = _rot_plane(0, 3, t_q) @ _rot_plane(1, 2, t_q)
        r_view = _rot_plane(0, 2, 0.56) @ _rot_plane(0, 1, 0.14)
        mat = (r_view @ r_iso).T
        src = np.vstack([VERTS_4D, COSMIC_STARS_4D])
        xy, z3, w = _apply_4d_perspective(src @ mat, d4=3.55, d3=5.35)
    pts = xy * (size * scale_frac) + np.array([[size * 0.5, size * 0.5]], dtype=np.float64)
    nv = len(INF_VERTS_4D) if return_lattice else 16
    return pts[:nv], z3[:nv], w[:nv], pts[nv:], z3[nv:], w[nv:]


def project_tesseract_free_fast(
    cx: float,
    cy: float,
    scale: float,
    rot_xw: float,
    rot_yz: float,
    rot_xz: float = 0.48,
    rot_xy: float = 0.18,
    d4: float = 2.65,
    d3: float = 4.10,
) -> list[tuple[float, float, float, float]]:
    """Fast scalar 4D->3D->2D projection returning (x, y, depth, w) for 16 vertices."""
    cxw, sxw = math.cos(rot_xw), math.sin(rot_xw)
    cyz, syz = math.cos(rot_yz), math.sin(rot_yz)
    cxz, sxz = math.cos(rot_xz), math.sin(rot_xz)
    cxy, sxy = math.cos(rot_xy), math.sin(rot_xy)

    out: list[tuple[float, float, float, float]] = []
    for i in range(16):
        x0 = 1.0 if (i & 1) else -1.0
        y0 = 1.0 if (i & 2) else -1.0
        z0 = 1.0 if (i & 4) else -1.0
        w0 = 1.0 if (i & 8) else -1.0

        # Double-isoclinic 4D XW + YZ rotation
        x1 = x0 * cxw - w0 * sxw
        w1 = x0 * sxw + w0 * cxw
        y1 = y0 * cyz - z0 * syz
        z1 = y0 * syz + z0 * cyz

        # 3D isometric tilt (XZ + XY)
        x2 = x1 * cxz - z1 * sxz
        z2 = x1 * sxz + z1 * cxz
        x3 = x2 * cxy - y1 * sxy
        y3 = x2 * sxy + y1 * cxy

        sw = d4 / max(0.65, d4 - w1)
        vx, vy, vz = x3 * sw, y3 * sw, z2 * sw
        sz = d3 / max(0.85, d3 - vz)
        out.append((cx + vx * sz * scale, cy + vy * sz * scale, 0.58 * w1 + 0.42 * vz, w1))
    return out


def draw_wireframe_tesseract(
    adapter,
    cx: float,
    cy: float,
    scale: float,
    rot_xw: float,
    rot_yz: float,
    rot_xz: float,
    col_near: tuple[int, int, int],
    col_far: tuple[int, int, int],
    alpha: int,
    edge_width: float = 1.25,
    ink_alpha: int = 0,
) -> list[tuple[float, float, float, float]]:
    """Render depth-sorted 4D wireframe hypercube onto a GDI+/PIL adapter."""
    if alpha < 8 or scale <= 0.5:
        return []
    verts = project_tesseract_free_fast(cx, cy, scale, rot_xw, rot_yz, rot_xz=rot_xz)
    edges_sorted = sorted(EDGES_4D, key=lambda e: 0.5 * (verts[e[0]][2] + verts[e[1]][2]))
    for i, j in edges_sorted:
        va, vb = verts[i], verts[j]
        dm = 0.5 * (va[2] + vb[2])
        u = max(0.0, min(1.0, (dm + 1.45) / 2.9))
        wm = 0.5 * (va[3] + vb[3])
        wu = max(0.0, min(1.0, (wm + 1.2) / 2.4))
        a_e = int(alpha * (0.48 + 0.52 * u))
        if a_e < 6:
            continue
        w_e = max(0.85, edge_width * (0.72 + 0.52 * u))
        if ink_alpha > 4:
            adapter.line(va[0], va[1], vb[0], vb[1], 4, 9, 24, int(ink_alpha * (0.45 + 0.55 * u)), w_e + 1.0)
        cr = int(col_far[0] * (1.0 - wu) + col_near[0] * wu)
        cg = int(col_far[1] * (1.0 - wu) + col_near[1] * wu)
        cb = int(col_far[2] * (1.0 - wu) + col_near[2] * wu)
        adapter.line(va[0], va[1], vb[0], vb[1], cr, cg, cb, a_e, w_e)
    return verts
