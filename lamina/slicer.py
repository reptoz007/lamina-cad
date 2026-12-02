"""LAMINA slicer — triangle-plane intersection, robust segment chaining, scanline & implicit slicing."""
from __future__ import annotations

import math
import time
from collections import defaultdict
from typing import Callable, Optional

import numpy as np

from lamina.types import (
    Axis, Bounds, Contour, MeshData, Point2, Slice, SliceJob, SolidMeta,
    mesh_bounds, plane_bounds, to_uv, axis_w, world_from_plane, shortest_axis,
    slice_dw,
)

ISO_EPS = 1e-9


# ---------------------------------------------------------------------------
# 1. Triangle-Plane Intersection (strict float64)
# ---------------------------------------------------------------------------

def intersect_triangle(
    ax: float, ay: float, az: float,
    bx: float, by: float, bz: float,
    cx: float, cy: float, cz: float,
    axis: Axis, w: float,
) -> list[tuple[Point2, Point2]]:
    """Intersect triangle ABC with plane axis=w using Simulation of Simplicity (half-open w + 1e-7).
    Guarantees consistent closed manifold loops even when the cut hits horizontal CAD faces or vertices.
    """
    w_eff = float(w) + 1e-7
    da = axis_w(axis, ax, ay, az) - w_eff
    db = axis_w(axis, bx, by, bz) - w_eff
    dc = axis_w(axis, cx, cy, cz) - w_eff

    sa = da > 0.0
    sb = db > 0.0
    sc = dc > 0.0
    if sa == sb == sc:
        return []

    hits: list[Point2] = []
    for d0, d1, s0, s1, x0, y0, z0, x1, y1, z1 in (
        (da, db, sa, sb, ax, ay, az, bx, by, bz),
        (db, dc, sb, sc, bx, by, bz, cx, cy, cz),
        (dc, da, sc, sa, cx, cy, cz, ax, ay, az),
    ):
        if s0 != s1:
            t = (0.0 - d0) / (d1 - d0)
            if t < 0.0:
                t = 0.0
            elif t > 1.0:
                t = 1.0
            hits.append(to_uv(
                axis,
                x0 + (x1 - x0) * t,
                y0 + (y1 - y0) * t,
                z0 + (z1 - z0) * t,
            ))

    if len(hits) == 2:
        if abs(hits[0].u - hits[1].u) < 1e-9 and abs(hits[0].v - hits[1].v) < 1e-9:
            return []
        return [(hits[0], hits[1])]
    return []


# ---------------------------------------------------------------------------
# 2. Segment Chaining & Canonical Nesting Orientation
# ---------------------------------------------------------------------------

def _quant_key(p: Point2, q: float = 2e4) -> tuple[int, int]:
    return (round(p.u * q), round(p.v * q))


def _seg_key(ka: tuple[int, int], kb: tuple[int, int]) -> tuple[tuple[int, int], tuple[int, int]]:
    return (ka, kb) if ka < kb else (kb, ka)


def signed_area(pts: list[Point2]) -> float:
    """Shoelace formula for signed polygon area (+ = CCW, - = CW)."""
    a = 0.0
    n = len(pts)
    for i in range(n):
        p, q = pts[i], pts[(i + 1) % n]
        a += p.u * q.v - q.u * p.v
    return a * 0.5


def point_in_poly(u: float, v: float, pts: list[Point2]) -> bool:
    """Even-odd ray cast test for a single closed polygon."""
    inside = False
    n = len(pts)
    j = n - 1
    for i in range(n):
        pi, pj = pts[i], pts[j]
        if (pi.v > v) != (pj.v > v):
            den = pj.v - pi.v
            if abs(den) > 1e-18:
                x_int = (pj.u - pi.u) * (v - pi.v) / den + pi.u
                if u < x_int:
                    inside = not inside
        j = i
    return inside


def _interior_point_of_contour(pts: list[Point2]) -> tuple[float, float]:
    """Return a point strictly inside polygon pts via widest horizontal scanline."""
    if len(pts) < 3:
        return (pts[0].u, pts[0].v)
    ys = sorted({round(p.v, 8) for p in pts})
    if len(ys) >= 2:
        intervals = sorted(
            ((ys[k + 1] - ys[k], 0.5 * (ys[k] + ys[k + 1])) for k in range(len(ys) - 1)),
            reverse=True,
        )
        n = len(pts)
        for gap, y_scan in intervals[:6]:
            if gap <= 1e-10:
                continue
            xs: list[float] = []
            j = n - 1
            for i in range(n):
                u0, v0 = pts[i].u, pts[i].v
                u1, v1 = pts[j].u, pts[j].v
                if (v0 <= y_scan < v1) or (v1 <= y_scan < v0):
                    xs.append(u0 + (y_scan - v0) / (v1 - v0) * (u1 - u0))
                j = i
            if len(xs) >= 2 and (len(xs) & 1) == 0:
                xs.sort()
                if xs[1] - xs[0] > 1e-9:
                    return (0.5 * (xs[0] + xs[1]), y_scan)
    return (0.5 * (pts[0].u + pts[1].u), 0.5 * (pts[0].v + pts[1].v))


def _orient_contours(contours: list[Contour]) -> list[Contour]:
    """Orient contours canonically by nesting depth: outer CCW (+area), holes CW (-area)."""
    if not contours:
        return []
    n = len(contours)
    samples = [_interior_point_of_contour(c.points) for c in contours]

    order = sorted(range(n), key=lambda idx: abs(contours[idx].area), reverse=True)
    result: list[Contour] = []
    for pos, idx in enumerate(order):
        c = contours[idx]
        su, sv = samples[idx]
        depth = 0
        for prev_idx in order[:pos]:
            if point_in_poly(su, sv, contours[prev_idx].points):
                depth += 1
        want_ccw = (depth % 2 == 0)
        pts = list(c.points)
        area = c.area
        if want_ccw and area < 0:
            pts.reverse()
            area = -area
        elif (not want_ccw) and area > 0:
            pts.reverse()
            area = -area
        result.append(Contour(points=pts, closed=True, area=area))
    return result


def chain_segments(
    segments: list[tuple[Point2, Point2]],
    weld_tol: float = 5e-3,
) -> list[Contour]:
    """Chain unordered segments into cleanly closed, canonically oriented Contour loops."""
    if not segments:
        return []

    seen_segs: set[tuple[tuple[int, int], tuple[int, int]]] = set()
    uniq_segs: list[tuple[Point2, Point2, tuple[int, int], tuple[int, int]]] = []
    adj: dict[tuple[int, int], list[tuple[tuple[int, int], Point2]]] = defaultdict(list)

    for a, b in segments:
        ka, kb = _quant_key(a), _quant_key(b)
        if ka == kb:
            continue
        sk = _seg_key(ka, kb)
        if sk in seen_segs:
            continue
        seen_segs.add(sk)
        uniq_segs.append((a, b, ka, kb))
        adj[ka].append((kb, b))
        adj[kb].append((ka, a))

    if not uniq_segs:
        return []

    used: set[tuple[tuple[int, int], tuple[int, int]]] = set()
    raw_chains: list[tuple[list[Point2], list[tuple[int, int]], bool]] = []

    def _pick_next(
        cur_pt: Point2, cur_k: tuple[int, int], prev_pt: Optional[Point2], prev_k: Optional[tuple[int, int]]
    ) -> Optional[tuple[tuple[int, int], Point2]]:
        cands = []
        for nb_k, nb_pt in adj[cur_k]:
            if nb_k == prev_k:
                continue
            ek = _seg_key(cur_k, nb_k)
            if ek in used:
                continue
            cands.append((nb_k, nb_pt))
        if not cands:
            return None
        if len(cands) == 1 or prev_pt is None:
            return cands[0]
        dx0 = cur_pt.u - prev_pt.u
        dy0 = cur_pt.v - prev_pt.v
        l0 = math.hypot(dx0, dy0) or 1.0
        # Incoming unit direction (-dx0, -dy0) from cur back toward prev
        in_x, in_y = -dx0 / l0, -dy0 / l0
        # Prefer tightest turn (wall-hugging) to split degree-4 figure-8 kisses cleanly
        best = cands[0]
        best_ang = 1e9
        for nb_k, nb_pt in cands:
            dx1 = nb_pt.u - cur_pt.u
            dy1 = nb_pt.v - cur_pt.v
            l1 = math.hypot(dx1, dy1) or 1.0
            out_x, out_y = dx1 / l1, dy1 / l1
            # CCW angle from incoming vector to outgoing vector in [0, 2*pi)
            ang = math.atan2(in_x * out_y - in_y * out_x, in_x * out_x + in_y * out_y)
            if ang <= 0.0:
                ang += 2.0 * math.pi
            if ang < best_ang:
                best_ang = ang
                best = (nb_k, nb_pt)
        return best

    for a0, b0, ka0, kb0 in uniq_segs:
        sk0 = _seg_key(ka0, kb0)
        if sk0 in used:
            continue
        used.add(sk0)
        pts = [a0, b0]
        keys = [ka0, kb0]

        closed = False
        while True:
            nxt = _pick_next(pts[-1], keys[-1], pts[-2], keys[-2])
            if nxt is None:
                break
            nb_k, nb_pt = nxt
            used.add(_seg_key(keys[-1], nb_k))
            if nb_k == keys[0]:
                closed = True
                break
            pts.append(nb_pt)
            keys.append(nb_k)

        if not closed:
            prefix_pts: list[Point2] = []
            prefix_keys: list[tuple[int, int]] = []
            cur_p, cur_k = pts[0], keys[0]
            prev_p, prev_k = pts[1], keys[1]
            while True:
                nxt = _pick_next(cur_p, cur_k, prev_p, prev_k)
                if nxt is None:
                    break
                nb_k, nb_pt = nxt
                used.add(_seg_key(cur_k, nb_k))
                if nb_k == keys[-1]:
                    closed = True
                    break
                prefix_pts.append(nb_pt)
                prefix_keys.append(nb_k)
                prev_p, prev_k = cur_p, cur_k
                cur_p, cur_k = nb_pt, nb_k
            if prefix_pts:
                prefix_pts.reverse()
                prefix_keys.reverse()
                pts = prefix_pts + pts
                keys = prefix_keys + keys

        raw_chains.append((pts, keys, closed))

    closed_loops: list[list[Point2]] = []
    open_chains: list[list[Point2]] = []
    for pts, _, is_closed in raw_chains:
        if is_closed:
            if len(pts) >= 3:
                closed_loops.append(pts)
        else:
            if len(pts) >= 3 and math.hypot(pts[0].u - pts[-1].u, pts[0].v - pts[-1].v) <= weld_tol:
                closed_loops.append(pts)
            elif len(pts) >= 2:
                open_chains.append(pts)

    changed = True
    while changed and open_chains:
        changed = False
        i = 0
        while i < len(open_chains):
            a = open_chains[i]
            if len(a) >= 3 and math.hypot(a[0].u - a[-1].u, a[0].v - a[-1].v) <= weld_tol:
                closed_loops.append(a)
                open_chains.pop(i)
                changed = True
                continue
            best_j = -1
            best_mode = ""
            best_d = weld_tol
            for j in range(i + 1, len(open_chains)):
                b = open_chains[j]
                dists = (
                    ("ee", math.hypot(a[-1].u - b[0].u, a[-1].v - b[0].v)),
                    ("er", math.hypot(a[-1].u - b[-1].u, a[-1].v - b[-1].v)),
                    ("se", math.hypot(a[0].u - b[-1].u, a[0].v - b[-1].v)),
                    ("sr", math.hypot(a[0].u - b[0].u, a[0].v - b[0].v)),
                )
                for mode, d in dists:
                    if d <= best_d:
                        best_d = d
                        best_j = j
                        best_mode = mode
            if best_j >= 0:
                b = open_chains.pop(best_j)
                if best_mode == "ee":
                    merged = a + b[1:]
                elif best_mode == "er":
                    merged = a + list(reversed(b[:-1]))
                elif best_mode == "se":
                    merged = b + a[1:]
                else:
                    merged = list(reversed(b[1:])) + a
                open_chains[i] = merged
                changed = True
                continue
            i += 1

    contours: list[Contour] = []
    for pts in closed_loops:
        if len(pts) >= 3:
            area = signed_area(pts)
            if abs(area) > 1e-10:
                contours.append(Contour(points=pts, closed=True, area=area))

    for pts in open_chains:
        if len(pts) >= 3:
            gap = math.hypot(pts[0].u - pts[-1].u, pts[0].v - pts[-1].v)
            if gap <= 0.25:
                area = signed_area(pts)
                if abs(area) > 1e-10:
                    contours.append(Contour(points=pts, closed=True, area=area))

    return _orient_contours(contours)


# ---------------------------------------------------------------------------
# 3. Scanline Even-Odd Rasterizer
# ---------------------------------------------------------------------------

def rasterize_edges(
    edges: list[tuple[Point2, Point2]],
    grid: int, u0: float, v0: float, u1: float, v1: float,
) -> tuple[np.ndarray, int, float]:
    """Scanline even-odd fill. Returns (occ, occupied_count, area)."""
    du = (u1 - u0) / grid
    dv = (v1 - v0) / grid
    occ = np.zeros(grid * grid, dtype=np.uint8)

    if du <= 0 or dv <= 0 or not edges:
        return occ, 0, 0.0

    seen: set = set()
    unique: list[tuple[Point2, Point2]] = []
    for a, b in edges:
        ka, kb = _quant_key(a), _quant_key(b)
        if ka == kb:
            continue
        ek = _seg_key(ka, kb)
        if ek not in seen:
            seen.add(ek)
            unique.append((a, b))

    crossings: list[list[float]] = [[] for _ in range(grid)]
    inv_dv = 1.0 / dv
    for a, b in unique:
        va, vb = a.v, b.v
        if va == vb:
            continue
        vmin, vmax = (va, vb) if va < vb else (vb, va)
        j0 = max(0, int(math.floor((vmin - v0) * inv_dv)))
        j1 = min(grid - 1, int(math.floor((vmax - v0) * inv_dv)))
        dva_b = vb - va
        dua_b = b.u - a.u
        for j in range(j0, j1 + 1):
            v_scan = v0 + (j + 0.5) * dv
            if v_scan < vmin or v_scan >= vmax:
                continue
            t = (v_scan - va) / dva_b
            crossings[j].append(a.u + t * dua_b)

    inv_du = 1.0 / du
    occ_2d = occ.reshape(grid, grid)
    for j in range(grid):
        xs = crossings[j]
        if len(xs) < 2:
            continue
        xs.sort()
        row = occ_2d[j]
        for k in range(0, len(xs) - 1, 2):
            uL, uR = xs[k], xs[k + 1]
            if uR <= uL:
                continue
            i0 = max(0, int(math.ceil((uL - u0) * inv_du - 0.5 - 1e-12)))
            i1 = min(grid, int(math.ceil((uR - u0) * inv_du - 0.5 - 1e-12)))
            if i1 > i0:
                row[i0:i1] = 1

    occupied = int(np.count_nonzero(occ))
    area = occupied * du * dv
    return occ, occupied, area


def rasterize_contours(
    contours: list[Contour],
    grid: int, u0: float, v0: float, u1: float, v1: float,
) -> tuple[np.ndarray, int, float]:
    """Rasterize closed Contour loops using even-odd scanline fill."""
    edges: list[tuple[Point2, Point2]] = []
    for c in contours:
        pts = c.points
        n = len(pts)
        for i in range(n):
            edges.append((pts[i], pts[(i + 1) % n]))
    return rasterize_edges(edges, grid, u0, v0, u1, v1)


# ---------------------------------------------------------------------------
# 4. Single Slice (with optional active-triangle index filter)
# ---------------------------------------------------------------------------

def slice_plane(
    mesh: MeshData, axis: Axis, w: float, grid: int, pb: dict[str, float],
    active_tris: Optional[np.ndarray] = None,
) -> Slice:
    """Intersect active triangles with the cutting plane at depth w."""
    pos = mesh.positions.reshape(-1, 3)
    idx = mesh.indices.reshape(-1, 3)
    if active_tris is not None:
        idx = idx[active_tris]

    segments: list[tuple[Point2, Point2]] = []
    for row in idx:
        a = pos[int(row[0])]
        b = pos[int(row[1])]
        c = pos[int(row[2])]
        segs = intersect_triangle(
            float(a[0]), float(a[1]), float(a[2]),
            float(b[0]), float(b[1]), float(b[2]),
            float(c[0]), float(c[1]), float(c[2]),
            axis, w,
        )
        if segs:
            segments.extend(segs)

    contours = chain_segments(segments)
    occ, occupied, area = rasterize_edges(
        segments, grid, pb['u0'], pb['v0'], pb['u1'], pb['v1'],
    )
    return Slice(
        w=float(w), occ=occ, grid=grid,
        u0=pb['u0'], v0=pb['v0'], u1=pb['u1'], v1=pb['v1'],
        area=float(area), occupied=int(occupied), contours=contours,
    )


# ---------------------------------------------------------------------------
# 5. Full Mesh Slice Job (Fast W-Interval Indexed)
# ---------------------------------------------------------------------------

def detect_feature_planes(
    mesh: MeshData, axis: Axis, w0: float, w1: float,
    min_gap: Optional[float] = None, rel_area_thresh: float = 0.0001,
) -> list[float]:
    """Detect horizontal planar B-Rep step faces along `axis` inside [w0, w1].

    Returns a sorted list of break planes starting with w0 and ending with w1 so
    no adaptive slice straddles a flat shoulder, step, or boss face.
    """
    span = max(float(w1 - w0), 1e-9)
    if min_gap is None:
        min_gap = max(0.025 if span > 1.0 else 0.002 * span, span * 0.001)

    pos = mesh.positions.reshape(-1, 3).astype(np.float64)
    idx = mesh.indices.reshape(-1, 3)
    if len(idx) == 0:
        return [float(w0), float(w1)]

    ax_i = 0 if axis == 'x' else (1 if axis == 'y' else 2)
    v0 = pos[idx[:, 0]]
    v1 = pos[idx[:, 1]]
    v2 = pos[idx[:, 2]]
    cross = np.cross(v1 - v0, v2 - v0)
    area2 = np.linalg.norm(cross, axis=1)
    nz = np.abs(cross[:, ax_i]) / np.maximum(area2, 1e-18)

    w_tri = np.stack((v0[:, ax_i], v1[:, ax_i], v2[:, ax_i]), axis=1)
    w_span = w_tri.max(axis=1) - w_tri.min(axis=1)
    flat_mask = (nz > 0.995) & (area2 > 1e-12) & (w_span < max(1e-4, span * 1e-5))
    if not np.any(flat_mask):
        return [float(w0), float(w1)]

    flat_areas = 0.5 * area2[flat_mask]
    flat_ws = w_tri[flat_mask].mean(axis=1)
    total_flat = float(flat_areas.sum())
    if total_flat <= 0.0:
        return [float(w0), float(w1)]

    # Cluster nearby flat facets (within 1e-3 * max(1, span*0.01)) weighted by area
    cluster_tol = max(1e-3, span * 1e-4)
    order = np.argsort(flat_ws)
    sorted_w = flat_ws[order]
    sorted_a = flat_areas[order]

    clusters: list[tuple[float, float]] = []
    cur_aw = float(sorted_a[0] * sorted_w[0])
    cur_a = float(sorted_a[0])
    cur_w = float(sorted_w[0])
    for w_val, a_val in zip(sorted_w[1:], sorted_a[1:]):
        wv = float(w_val)
        av = float(a_val)
        if abs(wv - cur_w) <= cluster_tol:
            cur_aw += av * wv
            cur_a += av
            cur_w = cur_aw / cur_a
        else:
            clusters.append((cur_w, cur_a))
            cur_aw = av * wv
            cur_a = av
            cur_w = wv
    clusters.append((cur_w, cur_a))

    min_area = total_flat * rel_area_thresh
    interior: list[tuple[float, float]] = []
    for cw, ca in clusters:
        if ca < min_area:
            continue
        if cw <= w0 + min_gap or cw >= w1 - min_gap:
            continue
        interior.append((cw, ca))

    # Enforce min_gap between interior planes, keeping higher-area plane on collision
    kept: list[tuple[float, float]] = []
    for cw, ca in interior:
        if kept and (cw - kept[-1][0]) < min_gap:
            if ca > kept[-1][1]:
                kept[-1] = (cw, ca)
        else:
            kept.append((cw, ca))

    planes = [float(w0)] + [float(cw) for cw, _ in kept] + [float(w1)]
    return planes


def _allocate_interval_layers(planes: list[float], target_layers: int) -> list[int]:
    """Allocate >= 1 sub-slices per [planes[k], planes[k+1]] via largest-remainder."""
    n_iv = len(planes) - 1
    if n_iv <= 0:
        return []
    total_budget = max(int(target_layers), n_iv)
    lengths = [max(planes[k + 1] - planes[k], 1e-9) for k in range(n_iv)]
    total_len = sum(lengths)
    extra = total_budget - n_iv
    counts = [1] * n_iv
    if extra > 0 and total_len > 0.0:
        quotas = [extra * (ln / total_len) for ln in lengths]
        floors = [int(math.floor(q)) for q in quotas]
        for k in range(n_iv):
            counts[k] += floors[k]
        rem = extra - sum(floors)
        if rem > 0:
            by_frac = sorted(
                range(n_iv), key=lambda k: (quotas[k] - floors[k], lengths[k]), reverse=True
            )
            for k in by_frac[:rem]:
                counts[k] += 1
    return counts


def slice_mesh(
    mesh: MeshData, meta: SolidMeta,
    layers: int = 96, grid: int = 160, axis: Optional[Axis] = None,
    adaptive: bool = True,
    on_progress: Optional[Callable[[int, int], None]] = None,
) -> SliceJob:
    """Slice a mesh into layers. Returns a SliceJob with occupancy + oriented contours."""
    raw_bounds = mesh_bounds(mesh)
    if axis is None:
        axis = meta.axis or shortest_axis(raw_bounds)

    longest = max(
        raw_bounds.max[0] - raw_bounds.min[0],
        raw_bounds.max[1] - raw_bounds.min[1],
        raw_bounds.max[2] - raw_bounds.min[2],
        1e-6,
    )
    pad = max(longest * 0.008, 0.15 if meta.units == 'mm' else 0.01)
    bmin = list(raw_bounds.min)
    bmax = list(raw_bounds.max)
    ax_i = 0 if axis == 'x' else (1 if axis == 'y' else 2)
    for k in range(3):
        if k != ax_i:
            bmin[k] -= pad
            bmax[k] += pad
    bounds = Bounds(
        min=(float(bmin[0]), float(bmin[1]), float(bmin[2])),
        max=(float(bmax[0]), float(bmax[1]), float(bmax[2])),
    )

    pb = plane_bounds(axis, bounds)
    if adaptive:
        planes = detect_feature_planes(mesh, axis, pb['w0'], pb['w1'])
        iv_counts = _allocate_interval_layers(planes, layers)
    else:
        planes = [float(pb['w0']), float(pb['w1'])]
        iv_counts = [int(layers)]

    slice_intervals: list[tuple[float, float]] = []
    for k, cnt in enumerate(iv_counts):
        a = planes[k]
        b = planes[k + 1]
        h = (b - a) / cnt
        for j in range(cnt):
            wb = a + j * h
            wt = b if j == cnt - 1 else (a + (j + 1) * h)
            slice_intervals.append((float(wb), float(wt)))

    actual_layers = len(slice_intervals)
    dw = (pb['w1'] - pb['w0']) / max(actual_layers, 1)

    pos = mesh.positions.reshape(-1, 3).astype(np.float64)
    idx = mesh.indices.reshape(-1, 3)
    if len(idx) > 0:
        w_coords = pos[:, ax_i]
        w_tri = w_coords[idx]
        w_min = w_tri.min(axis=1)
        w_max = w_tri.max(axis=1)
    else:
        w_min = np.empty(0, dtype=np.float64)
        w_max = np.empty(0, dtype=np.float64)

    slices: list[Slice] = []
    t0 = time.perf_counter()

    for i, (wb, wt) in enumerate(slice_intervals):
        w = 0.5 * (wb + wt)
        if len(idx) > 0:
            active = np.flatnonzero((w_min <= w + 1e-6) & (w_max >= w - 1e-6))
        else:
            active = None
        sl = slice_plane(mesh, axis, w, grid, pb, active_tris=active)
        sl.w_bot = wb
        sl.w_top = wt
        slices.append(sl)
        if on_progress and (i & 3) == 3:
            on_progress(i + 1, actual_layers)

    volume = sum(sl.area * slice_dw(sl, dw) for sl in slices)
    contour_vol = sum(sum(c.area for c in sl.contours) * slice_dw(sl, dw) for sl in slices)
    occupied_voxels = sum(sl.occupied for sl in slices)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    if on_progress:
        on_progress(actual_layers, actual_layers)

    return SliceJob(
        solid_id=meta.id, axis=axis, layers=actual_layers, grid=grid,
        bounds=bounds, dw=float(dw), slices=slices, volume=float(volume),
        occupied_voxels=int(occupied_voxels), elapsed_ms=float(elapsed_ms),
        units=meta.units, contour_volume=float(abs(contour_vol)),
    )


# ---------------------------------------------------------------------------
# 6. Implicit Solid Slicing (Marching Squares on Vectorized Scalar Field)
# ---------------------------------------------------------------------------

def _marching_squares(
    values: np.ndarray, n: int, u0: float, v0: float, du: float, dv: float,
) -> list[Contour]:
    """Extract contours from a (n+1, n+1) scalar field at ISO=0."""
    segments: list[tuple[Point2, Point2]] = []

    def _interp(ua: float, va: float, fa: float, ub: float, vb: float, fb: float) -> Point2:
        den = fb - fa
        t = (0.0 - fa) / (den if abs(den) > 1e-12 else 1e-12)
        return Point2(ua + (ub - ua) * t, va + (vb - va) * t)

    f00 = values[:-1, :-1]
    f10 = values[:-1, 1:]
    f11 = values[1:, 1:]
    f01 = values[1:, :-1]
    case = (
        (f00 < 0.0).astype(np.uint8)
        | ((f10 < 0.0).astype(np.uint8) << 1)
        | ((f11 < 0.0).astype(np.uint8) << 2)
        | ((f01 < 0.0).astype(np.uint8) << 3)
    )
    active_j, active_i = np.nonzero((case != 0) & (case != 15))

    for j_np, i_np in zip(active_j, active_i):
        j = int(j_np)
        i = int(i_np)
        c = int(case[j, i])
        va = v0 + j * dv
        vb = va + dv
        ua = u0 + i * du
        ub = ua + du
        a00 = float(f00[j, i])
        a10 = float(f10[j, i])
        a11 = float(f11[j, i])
        a01 = float(f01[j, i])

        e0 = lambda: _interp(ua, va, a00, ub, va, a10)
        e1 = lambda: _interp(ub, va, a10, ub, vb, a11)
        e2 = lambda: _interp(ub, vb, a11, ua, vb, a01)
        e3 = lambda: _interp(ua, vb, a01, ua, va, a00)

        if c in (1, 14):
            segments.append((e3(), e0()))
        elif c in (2, 13):
            segments.append((e0(), e1()))
        elif c in (3, 12):
            segments.append((e3(), e1()))
        elif c in (4, 11):
            segments.append((e1(), e2()))
        elif c in (6, 9):
            segments.append((e0(), e2()))
        elif c in (7, 8):
            segments.append((e3(), e2()))
        elif c == 5:
            avg = 0.25 * (a00 + a10 + a11 + a01)
            if avg < 0.0:
                segments.append((e3(), e2()))
                segments.append((e0(), e1()))
            else:
                segments.append((e3(), e0()))
                segments.append((e1(), e2()))
        elif c == 10:
            avg = 0.25 * (a00 + a10 + a11 + a01)
            if avg < 0.0:
                segments.append((e0(), e3()))
                segments.append((e1(), e2()))
            else:
                segments.append((e0(), e1()))
                segments.append((e2(), e3()))

    return chain_segments(segments)


def slice_implicit_solid(
    implicit_fn: Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray],
    bounds: Bounds,
    meta: SolidMeta,
    layers: int = 48,
    grid: int = 80,
    axis: Optional[Axis] = None,
    on_progress: Optional[Callable[[int, int], None]] = None,
) -> SliceJob:
    """Slice an analytical vectorized SDF f(x, y, z) <= 0 into a SliceJob."""
    if axis is None:
        axis = meta.axis or shortest_axis(bounds)

    pb = plane_bounds(axis, bounds)
    dw = (pb['w1'] - pb['w0']) / layers
    du = (pb['u1'] - pb['u0']) / grid
    dv = (pb['v1'] - pb['v0']) / grid

    us = pb['u0'] + np.arange(grid + 1, dtype=np.float64) * du
    vs = pb['v0'] + np.arange(grid + 1, dtype=np.float64) * dv
    UU, VV = np.meshgrid(us, vs)

    ucs = pb['u0'] + (np.arange(grid, dtype=np.float64) + 0.5) * du
    vcs = pb['v0'] + (np.arange(grid, dtype=np.float64) + 0.5) * dv
    UC, VC = np.meshgrid(ucs, vcs)

    slices: list[Slice] = []
    t0 = time.perf_counter()

    def _eval(u_arr: np.ndarray, v_arr: np.ndarray, w_val: float) -> np.ndarray:
        ww = np.full_like(u_arr, w_val)
        if axis == 'x':
            return implicit_fn(ww, u_arr, v_arr)
        if axis == 'y':
            return implicit_fn(u_arr, ww, v_arr)
        return implicit_fn(u_arr, v_arr, ww)

    for k in range(layers):
        wb = pb['w0'] + k * dw
        wt = pb['w1'] if k == layers - 1 else (pb['w0'] + (k + 1) * dw)
        w = 0.5 * (wb + wt)
        vals = _eval(UU, VV, w)
        cvals = _eval(UC, VC, w)
        occ_2d = (cvals <= 0.0).astype(np.uint8)
        occ = occ_2d.ravel()
        occupied = int(np.count_nonzero(occ))
        area = occupied * du * dv
        contours = _marching_squares(vals, grid, pb['u0'], pb['v0'], du, dv)
        slices.append(Slice(
            w=float(w), occ=occ, grid=grid,
            u0=pb['u0'], v0=pb['v0'], u1=pb['u1'], v1=pb['v1'],
            area=float(area), occupied=occupied, contours=contours,
            w_bot=float(wb), w_top=float(wt),
        ))
        if on_progress and (k & 7) == 7:
            on_progress(k + 1, layers)

    volume = sum(sl.area * slice_dw(sl, dw) for sl in slices)
    contour_vol = sum(sum(c.area for c in sl.contours) * slice_dw(sl, dw) for sl in slices)
    occupied_voxels = sum(sl.occupied for sl in slices)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    if on_progress:
        on_progress(layers, layers)

    return SliceJob(
        solid_id=meta.id, axis=axis, layers=layers, grid=grid,
        bounds=bounds, dw=float(dw), slices=slices, volume=float(volume),
        occupied_voxels=int(occupied_voxels), elapsed_ms=float(elapsed_ms),
        units=meta.units, contour_volume=float(abs(contour_vol)),
    )


# ---------------------------------------------------------------------------
# 7. Recommended Parameters & Helpers
# ---------------------------------------------------------------------------

def recommended_opts(meta: SolidMeta, bounds: Bounds, px_per_feature: float = 2.5) -> dict:
    """Calculate optimal grid and layer count based on min_feature and bounds."""
    axis = meta.axis or shortest_axis(bounds)
    pb = plane_bounds(axis, bounds)
    plane_w = max(pb['u1'] - pb['u0'], pb['v1'] - pb['v0'])
    depth = pb['w1'] - pb['w0']
    feat = max(1e-6, meta.min_feature or plane_w / 12.0)

    grid = int(math.ceil(plane_w / (feat / px_per_feature)))
    grid = max(48, min(512, grid))

    layer_dw = max(feat / 2.4, depth / 96.0)
    layers = max(32, min(512, int(math.ceil(depth / layer_dw))))

    return {'grid': grid, 'layers': layers, 'axis': axis}
