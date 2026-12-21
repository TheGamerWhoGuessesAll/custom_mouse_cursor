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


def _build_infinity_lattice() -> tuple[np.ndarray, list[tuple[int, int, int]], list[tuple[tuple[int, int, int, int], int]]]:
    """Build dense 4D Infinity-Mirror Hypercube lattice + internal mirror chamber quads."""
    verts_list: list[np.ndarray] = [VERTS_4D.copy()]  # Tier 0: indices 0..15 (primary outer crystal shell)
    edges: list[tuple[int, int, int]] = [(i, j, 0) for i, j in EDGES_4D]
    chamber_quads: list[tuple[tuple[int, int, int, int], int]] = []
    offset = 16

    def _add_4d_shell(scale: float, tier: int, add_quads: bool = False) -> int:
        nonlocal offset
        start = offset
        verts_list.append(VERTS_4D * scale)
        for i, j in EDGES_4D:
            edges.append((offset + i, offset + j, tier))
        if add_quads:
            for a, b, c, d in FACES_4D:
                chamber_quads.append(((offset + a, offset + b, offset + c, offset + d), tier))
        offset += 16
        return start

    cube3d_v = np.array(
        [[1.0 if (i & (1 << b)) else -1.0 for b in range(3)] + [0.0] for i in range(8)],
        dtype=np.float64,
    )
    cube3d_e = [(i, j) for i in range(8) for j in range(i + 1, 8) if bin(i ^ j).count("1") == 1]
    cube3d_f = [
        (0, 1, 3, 2), (4, 5, 7, 6),
        (0, 1, 5, 4), (2, 3, 7, 6),
        (0, 2, 6, 4), (1, 3, 7, 5),
    ]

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
            for a, b, c, d in cube3d_f:
                chamber_quads.append(((offset + a, offset + b, offset + c, offset + d), tier))
        offset += 8
        return start

    # Concentric Central Infinity Nest: Hero Shell (0.38) -> Rose-Gold Mirror Cell (0.21) -> Core Jewel (0.10)
    hero_start = _add_4d_shell(0.38, 1, add_quads=True)
    rose_start = _add_4d_shell(0.21, 2, add_quads=True)
    _add_3d_chamber(0.0, 0.0, 0.0, 0.0, 0.10, 3, w_span=0.025)

    # Outer miter anchors inside primary vertices so corner cubes connect structurally (no floating boxes!)
    verts_list.append(VERTS_4D * 0.94)
    outer_anchor = offset
    offset += 16

    # 16 Connected Corner-Pocket Mirror Cascades (4 nested generations inside EVERY 4D corner!)
    for k in range(16):
        vx, vy, vz, vw = VERTS_4D[k]
        c_gen1 = _add_3d_chamber(0.70 * vx, 0.70 * vy, 0.70 * vz, 0.70 * vw, 0.205, 4, w_span=0.075, add_quads=True)
        _add_3d_chamber(0.76 * vx, 0.76 * vy, 0.76 * vz, 0.76 * vw, 0.112, 5, w_span=0.04)
        _add_3d_chamber(0.80 * vx, 0.80 * vy, 0.80 * vz, 0.80 * vw, 0.054, 5, w_span=0.02)
        _add_3d_chamber(0.82 * vx, 0.82 * vy, 0.82 * vz, 0.82 * vw, 0.026, 8, w_span=0.01)
        # Connect outer crystal corner strut cleanly into outer corner of Gen-1 mirror cube & inward toward Hero corner!
        corner_idx = (1 if vx > 0 else 0) | (2 if vy > 0 else 0) | (4 if vz > 0 else 0)
        edges.append((outer_anchor + k, c_gen1 + corner_idx, 7))
        edges.append((c_gen1 + (corner_idx ^ 7), hero_start + k, 7))
        edges.append((hero_start + k, rose_start + k, 7))

    # 12 Trapezoidal Frustum Side-Window Virtual Mirror Cascades (near & deep W chambers)
    for ax in range(3):
        for sg in (-1.0, 1.0):
            c_near = [0.0, 0.0, 0.0]
            c_deep = [0.0, 0.0, 0.0]
            c_near[ax] = 0.65 * sg
            c_deep[ax] = 0.78 * sg
            _add_3d_chamber(c_near[0], c_near[1], c_near[2], 0.44, 0.155, 6, w_span=0.05)
            _add_3d_chamber(c_deep[0], c_deep[1], c_deep[2], -0.24, 0.088, 5, w_span=0.03)

    # 6 Concentric Receding Infinity-Mirror Tunnel Frames across every glass face (true 3D/4D parallax depth!)
    for f in FACES_4D:
        f_verts = VERTS_4D[list(f)]
        f_ctr = f_verts.mean(axis=0, keepdims=True)
        for s_step, t_step in ((0.89, 6), (0.78, 6), (0.66, 5), (0.54, 5), (0.42, 8), (0.31, 8)):
            inward = 1.0 - (1.0 - s_step) * 0.85
            verts_list.append(f_ctr * inward + (f_verts - f_ctr) * s_step)
            for idx_e in range(4):
                edges.append((offset + idx_e, offset + ((idx_e + 1) & 3), t_step))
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
    r_perp = _rot_plane(1, 2, 0.20 + 0.08 * math.sin(t * 2.0)) @ _rot_plane(0, 1, t)
    r4 = _BASIS_DIAG @ r_perp @ _BASIS_DIAG.T
    mat = r4.T @ _CAM_LOCKED.T
    if return_lattice:
        src = np.vstack([INF_VERTS_4D, COSMIC_STARS_4D])
    elif return_stars:
        src = np.vstack([VERTS_4D, COSMIC_STARS_4D])
    else:
        src = VERTS_4D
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
    t_q = (phase % 1.0) * (math.pi * 0.5)
    r_iso = _rot_plane(0, 3, t_q) @ _rot_plane(1, 2, t_q)
    r_view = _rot_plane(0, 2, 0.56) @ _rot_plane(0, 1, 0.14)
    mat = (r_view @ r_iso).T
    src = np.vstack([INF_VERTS_4D if return_lattice else VERTS_4D, COSMIC_STARS_4D])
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
