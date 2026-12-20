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


_CAM_LOCKED = _build_locked_cam(np.array([0.52, 0.52, 0.22, -0.64]))


def project_tesseract_locked(
    phase: float,
    size: int,
    hx64: float = 16.0,
    hy64: float = 18.0,
    px_scale_frac: float = 0.115,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project real 4D hypercube with V0=(-1,-1,-1,-1) pinned to cursor hotspot & true W-inversion."""
    tau = 2.0 * math.pi
    t = (phase % 1.0) * tau
    # Rotate E2<->E3 (4D W-axis cycling) + harmonic E1-E3 / E1-E2 precession -> cells actively invert through 4D W!
    r_perp = (
        _rot_plane(1, 2, t)
        @ _rot_plane(0, 2, 0.36 * math.sin(t))
        @ _rot_plane(0, 1, 0.36 * math.cos(t))
    )
    r4 = _BASIS_DIAG @ r_perp @ _BASIS_DIAG.T
    vc = (VERTS_4D @ r4.T) @ _CAM_LOCKED.T

    d4, d3 = 2.75, 4.15
    w = vc[:, 3]
    sw = d4 / np.maximum(0.65, d4 - w)
    v3 = vc[:, :3] * sw[:, None]
    z3 = v3[:, 2]
    sz = d3 / np.maximum(0.85, d3 - z3)
    xy = v3[:, :2] * sz[:, None]

    sc = size / 64.0
    tip_px = np.array([hx64 * sc, hy64 * sc], dtype=np.float64)
    pts = (xy - xy[0:1]) * (size * px_scale_frac) + tip_px[None, :]
    return pts, z3, w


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
