"""LAMINA contour processing — cleaning, adaptive corner-preserving simplification, and polygon-with-holes triangulation."""
from __future__ import annotations

import math
from typing import Optional

from lamina.types import Point2, Contour, SliceJob, slice_bounds_w
from lamina.slicer import point_in_poly


def clean_loop(pts: list[Point2], min_dist: float) -> list[Point2]:
    """Drop consecutive duplicates and micro-edges while preserving corners."""
    if len(pts) < 3:
        return pts
    out: list[Point2] = []
    for p in pts:
        if not out or math.hypot(p.u - out[-1].u, p.v - out[-1].v) >= min_dist:
            out.append(p)
    if len(out) >= 3:
        a, b = out[0], out[-1]
        if math.hypot(a.u - b.u, a.v - b.v) < min_dist:
            out.pop()
    return out if len(out) >= 3 else pts


def _rotate_to_extremum(pts: list[Point2]) -> list[Point2]:
    """Rotate closed loop so index 0 is farthest from centroid (invariant seam for DP)."""
    if len(pts) < 4:
        return pts
    cu = sum(p.u for p in pts) / len(pts)
    cv = sum(p.v for p in pts) / len(pts)
    best_i = max(range(len(pts)), key=lambda i: (pts[i].u - cu) ** 2 + (pts[i].v - cv) ** 2)
    return pts[best_i:] + pts[:best_i]


def simplify_contour(pts: list[Point2], eps: float) -> list[Point2]:
    """Closed-loop invariant Douglas–Peucker simplification. Preserves sharp vane/tooth corners."""
    if len(pts) <= 4 or eps <= 0:
        return pts
    pts = _rotate_to_extremum(pts)
    n = len(pts)
    # Find vertex farthest from pts[0] to split closed ring into two open halves
    p0 = pts[0]
    opp = max(range(1, n), key=lambda i: (pts[i].u - p0.u) ** 2 + (pts[i].v - p0.v) ** 2)
    keep = [False] * n
    keep[0] = True
    keep[opp] = True
    eps2 = eps * eps

    def _dp(i0: int, i1: int, wrap_end: bool):
        stack = [(i0, i1)]
        while stack:
            i, j = stack.pop()
            if j - i <= 1:
                continue
            a = pts[i]
            b = pts[0] if (wrap_end and j == n) else pts[j]
            vx, vy = b.u - a.u, b.v - a.v
            len2 = vx * vx + vy * vy or 1e-18
            max_d2 = -1.0
            max_k = i
            for k in range(i + 1, j):
                p = pts[k]
                t = ((p.u - a.u) * vx + (p.v - a.v) * vy) / len2
                if t < 0.0:
                    t = 0.0
                elif t > 1.0:
                    t = 1.0
                dx = a.u + vx * t - p.u
                dy = a.v + vy * t - p.v
                d2 = dx * dx + dy * dy
                if d2 > max_d2:
                    max_d2 = d2
                    max_k = k
            if max_d2 > eps2:
                keep[max_k] = True
                stack.append((i, max_k))
                stack.append((max_k, j))

    _dp(0, opp, False)
    _dp(opp, n, True)

    out = [pts[i] for i in range(n) if keep[i]]
    return out if len(out) >= 3 else pts


def signed_area(pts: list[Point2]) -> float:
    """Shoelace formula for signed polygon area (+ = CCW, - = CW)."""
    a = 0.0
    n = len(pts)
    for i in range(n):
        p, q = pts[i], pts[(i + 1) % n]
        a += p.u * q.v - q.u * p.v
    return a * 0.5


def simplify_job_contours(
    job: SliceJob,
    max_pts: int = 240,
    eps_override: Optional[float] = None,
) -> list[list[Contour]]:
    """Batch simplify all contours using adaptive corner-preserving Douglas–Peucker."""
    if not job.slices:
        return []

    sl0 = job.slices[0]
    span = max(sl0.u1 - sl0.u0, sl0.v1 - sl0.v0)
    cell = (sl0.u1 - sl0.u0) / max(1, job.grid)
    min_dist = max(span / 4000.0, 0.015 if job.units == 'mm' else 0.001)
    base_eps = eps_override if eps_override is not None else max(span / 2500.0, min(cell * 0.22, 0.05 if job.units == 'mm' else 0.005))
    min_area = max(1e-8, 0.15 * cell * cell)

    result: list[list[Contour]] = []
    for sl in job.slices:
        slice_contours: list[Contour] = []
        for c in sl.contours:
            pts = clean_loop(c.points, min_dist)
            eps = base_eps
            pts_s = simplify_contour(pts, eps)
            # Adaptive DP if still above max_pts — avoids chopping sharp corners by uniform striding
            steps = 0
            while len(pts_s) > max_pts and steps < 14:
                eps *= 1.35
                pts_s = simplify_contour(pts, eps)
                steps += 1
            if len(pts_s) > max_pts:
                step = max(1, math.ceil(len(pts_s) / max_pts))
                dec = [pts_s[i] for i in range(0, len(pts_s), step)]
                pts_s = dec if len(dec) >= 3 else pts_s

            pts_s = clean_loop(pts_s, min_dist)
            area = signed_area(pts_s)
            # Preserve original winding sign
            if c.area > 0 and area < 0:
                pts_s.reverse()
                area = -area
            elif c.area < 0 and area > 0:
                pts_s.reverse()
                area = -area
            if abs(area) > min_area:
                slice_contours.append(Contour(points=pts_s, closed=True, area=area))
        result.append(slice_contours)

    return result


# ---------------------------------------------------------------------------
# Polygon with Holes Triangulation (Hole Bridging + Ear Clipping)
# ---------------------------------------------------------------------------

def _cross2(ax: float, ay: float, bx: float, by: float, cx: float, cy: float) -> float:
    return (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)


def _point_in_tri(px: float, py: float, ax: float, ay: float, bx: float, by: float, cx: float, cy: float) -> bool:
    c1 = _cross2(ax, ay, bx, by, px, py)
    c2 = _cross2(bx, by, cx, cy, px, py)
    c3 = _cross2(cx, cy, ax, ay, px, py)
    return c1 >= -1e-12 and c2 >= -1e-12 and c3 >= -1e-12


def _ensure_ccw(pts: list[tuple[float, float]]) -> list[tuple[float, float]]:
    a = 0.0
    n = len(pts)
    for i in range(n):
        x0, y0 = pts[i]
        x1, y1 = pts[(i + 1) % n]
        a += x0 * y1 - x1 * y0
    return list(pts) if a >= 0 else list(reversed(pts))


def _ensure_cw(pts: list[tuple[float, float]]) -> list[tuple[float, float]]:
    a = 0.0
    n = len(pts)
    for i in range(n):
        x0, y0 = pts[i]
        x1, y1 = pts[(i + 1) % n]
        a += x0 * y1 - x1 * y0
    return list(pts) if a <= 0 else list(reversed(pts))


def _bridge_holes(
    outer: list[tuple[float, float]],
    holes: list[list[tuple[float, float]]],
) -> list[tuple[float, float]]:
    """Merge CW holes into a CCW outer boundary via mutually visible bridge edges."""
    poly = _ensure_ccw(outer)
    if not holes:
        return poly

    cw_holes = [_ensure_cw(h) for h in holes if len(h) >= 3]
    # Sort holes descending by max-u vertex
    cw_holes.sort(key=lambda h: max(p[0] for p in h), reverse=True)

    for hole in cw_holes:
        hm_idx = max(range(len(hole)), key=lambda i: (hole[i][0], hole[i][1]))
        mx, my = hole[hm_idx]

        # Ray +x from (mx, my) to intersect poly edges
        best_x = float('inf')
        best_edge_i = -1
        best_p_idx = -1
        n = len(poly)
        for i in range(n):
            ax, ay = poly[i]
            bx, by = poly[(i + 1) % n]
            if (ay <= my < by) or (by <= my < ay):
                t = (my - ay) / (by - ay)
                ix = ax + t * (bx - ax)
                if ix >= mx - 1e-12 and ix < best_x:
                    best_x = ix
                    best_edge_i = i
                    best_p_idx = i if ax >= bx else (i + 1) % n
            elif abs(ay - my) < 1e-12 and ax >= mx - 1e-12 and ax < best_x:
                best_x = ax
                best_edge_i = i
                best_p_idx = i

        if best_p_idx < 0:
            # Fallback: nearest vertex on outer polygon
            best_p_idx = min(range(n), key=lambda i: (poly[i][0] - mx) ** 2 + (poly[i][1] - my) ** 2)
        else:
            px, py = poly[best_p_idx]
            # Check reflex vertices of poly inside triangle (M, I, P)
            ix, iy = best_x, my
            if abs(px - ix) > 1e-12 or abs(py - iy) > 1e-12:
                best_ang = float('inf')
                cand = best_p_idx
                for i in range(n):
                    vx, vy = poly[i]
                    if vx < mx - 1e-12:
                        continue
                    if i == best_p_idx:
                        continue
                    # Orient triangle (M, I, P) CCW for point-in-tri test
                    if _cross2(mx, my, ix, iy, px, py) >= 0:
                        inside = _point_in_tri(vx, vy, mx, my, ix, iy, px, py)
                    else:
                        inside = _point_in_tri(vx, vy, mx, my, px, py, ix, iy)
                    if inside:
                        ang = abs(math.atan2(vy - my, vx - mx))
                        d2 = (vx - mx) ** 2 + (vy - my) ** 2
                        if ang < best_ang or (abs(ang - best_ang) < 1e-9 and d2 < (poly[cand][0] - mx) ** 2 + (poly[cand][1] - my) ** 2):
                            best_ang = ang
                            cand = i
                best_p_idx = cand

        # Splice hole at best_p_idx -> hole[hm_idx..hm_idx] -> best_p_idx
        rotated_hole = hole[hm_idx:] + hole[:hm_idx]
        poly = (
            poly[: best_p_idx + 1]
            + rotated_hole
            + [rotated_hole[0], poly[best_p_idx]]
            + poly[best_p_idx + 1 :]
        )
    return poly


def ear_clip(pts: list[tuple[float, float]]) -> list[tuple[tuple[float, float], tuple[float, float], tuple[float, float]]]:
    """Ear-clip a simple (possibly hole-bridged) CCW 2D polygon into triangles."""
    if len(pts) < 3:
        return []
    # Remove immediate consecutive duplicates
    clean: list[tuple[float, float]] = []
    for p in pts:
        if not clean or abs(p[0] - clean[-1][0]) > 1e-11 or abs(p[1] - clean[-1][1]) > 1e-11:
            clean.append(p)
    if len(clean) >= 2 and abs(clean[0][0] - clean[-1][0]) <= 1e-11 and abs(clean[0][1] - clean[-1][1]) <= 1e-11:
        clean.pop()
    if len(clean) < 3:
        return []

    tris: list[tuple[tuple[float, float], tuple[float, float], tuple[float, float]]] = []
    idx = list(range(len(clean)))

    guard = len(idx) * len(idx) + 10
    while len(idx) > 3 and guard > 0:
        guard -= 1
        ear_found = False
        m = len(idx)
        for k in range(m):
            ip = idx[(k - 1) % m]
            ic = idx[k]
            inxt = idx[(k + 1) % m]
            ax, ay = clean[ip]
            bx, by = clean[ic]
            cx, cy = clean[inxt]
            cross = _cross2(ax, ay, bx, by, cx, cy)
            if cross <= 1e-12:
                continue
            # Ensure no other polygon vertex sits inside triangle (A, B, C)
            blocked = False
            for o in idx:
                if o == ip or o == ic or o == inxt:
                    continue
                ox, oy = clean[o]
                # Skip exact coinciding bridge duplicate vertices
                if (abs(ox - ax) < 1e-11 and abs(oy - ay) < 1e-11) or \
                   (abs(ox - bx) < 1e-11 and abs(oy - by) < 1e-11) or \
                   (abs(ox - cx) < 1e-11 and abs(oy - cy) < 1e-11):
                    continue
                if _point_in_tri(ox, oy, ax, ay, bx, by, cx, cy):
                    blocked = True
                    break
            if not blocked:
                tris.append((clean[ip], clean[ic], clean[inxt]))
                idx.pop(k)
                ear_found = True
                break
        if not ear_found:
            # Degenerate sliver/collinear fallback: clip minimal positive-area vertex
            clipped = False
            m = len(idx)
            for k in range(m):
                ip, ic, inxt = idx[(k - 1) % m], idx[k], idx[(k + 1) % m]
                if abs(_cross2(*clean[ip], *clean[ic], *clean[inxt])) > 1e-12:
                    tris.append((clean[ip], clean[ic], clean[inxt]))
                idx.pop(k)
                clipped = True
                break
            if not clipped:
                break

    if len(idx) == 3:
        a, b, c = clean[idx[0]], clean[idx[1]], clean[idx[2]]
        if abs(_cross2(a[0], a[1], b[0], b[1], c[0], c[1])) > 1e-12:
            tris.append((a, b, c))
    return tris


def triangulate_slice_2d(contours: list[Contour]) -> list[tuple[tuple[float, float], tuple[float, float], tuple[float, float]]]:
    """Group nested slice contours into (outer, holes) regions and triangulate all solid areas."""
    if not contours:
        return []
    n = len(contours)
    order = sorted(range(n), key=lambda i: abs(contours[i].area), reverse=True)
    samples = []
    for c in contours:
        p0, p1 = c.points[0], c.points[1]
        samples.append((0.5 * (p0.u + p1.u), 0.5 * (p0.v + p1.v)))

    depths = [0] * n
    parents = [-1] * n
    for pos, idx in enumerate(order):
        su, sv = samples[idx]
        d = 0
        direct_parent = -1
        for prev_idx in order[:pos]:
            if point_in_poly(su, sv, contours[prev_idx].points):
                d += 1
                direct_parent = prev_idx
        depths[idx] = d
        parents[idx] = direct_parent

    holes_by_parent: dict[int, list[list[tuple[float, float]]]] = {}
    outers: list[int] = []
    for idx in order:
        if depths[idx] % 2 == 0:
            outers.append(idx)
        else:
            p = parents[idx]
            if p >= 0:
                holes_by_parent.setdefault(p, []).append([(pt.u, pt.v) for pt in contours[idx].points])

    all_tris: list[tuple[tuple[float, float], tuple[float, float], tuple[float, float]]] = []
    for oi in outers:
        outer_pts = [(pt.u, pt.v) for pt in contours[oi].points]
        holes = holes_by_parent.get(oi, [])
        merged = _bridge_holes(outer_pts, holes)
        all_tris.extend(ear_clip(merged))
    return all_tris


# ---------------------------------------------------------------------------
# Prismatic Slab Coalescing
# ---------------------------------------------------------------------------

def _contour_sig(c: Contour) -> tuple[float, int, float, float, float, float, float, float]:
    pts = c.points
    us = [p.u for p in pts]
    vs = [p.v for p in pts]
    cu = sum(us) / len(us)
    cv = sum(vs) / len(vs)
    sign = 1 if c.area >= 0.0 else -1
    return (abs(c.area), sign, cu, cv, min(us), max(us), min(vs), max(vs))


def _max_pt_to_poly_dist(src: list[Point2], dst: list[Point2], tol: float) -> bool:
    """Return True if every vertex of `src` lies within `tol` of an edge of `dst`."""
    tol2 = tol * tol
    m = len(dst)
    for p in src:
        pu, pv = p.u, p.v
        best2 = float('inf')
        for j in range(m):
            a = dst[j]
            b = dst[(j + 1) % m]
            dx = b.u - a.u
            dy = b.v - a.v
            den = dx * dx + dy * dy
            if den <= 1e-18:
                d2 = (pu - a.u) ** 2 + (pv - a.v) ** 2
            else:
                t = ((pu - a.u) * dx + (pv - a.v) * dy) / den
                if t < 0.0:
                    t = 0.0
                elif t > 1.0:
                    t = 1.0
                qx = a.u + t * dx
                qy = a.v + t * dy
                d2 = (pu - qx) ** 2 + (pv - qy) ** 2
            if d2 <= tol2:
                best2 = d2
                break
            if d2 < best2:
                best2 = d2
        if best2 > tol2:
            return False
    return True


def _contours_match_prismatic(
    a: list[Contour], b: list[Contour], area_rtol: float, tol_uv: float,
) -> bool:
    if not a or len(a) != len(b):
        return False
    sa = sorted(((_contour_sig(c), c) for c in a), key=lambda x: (-x[0][0], x[0][2], x[0][3]))
    sb = sorted(((_contour_sig(c), c) for c in b), key=lambda x: (-x[0][0], x[0][2], x[0][3]))
    for (sig_a, ca), (sig_b, cb) in zip(sa, sb):
        aa, sgna, cua, cva, u0a, u1a, v0a, v1a = sig_a
        ab, sgnb, cub, cvb, u0b, u1b, v0b, v1b = sig_b
        if sgna != sgnb:
            return False
        if abs(aa - ab) > max(area_rtol * max(aa, ab), 1e-4):
            return False
        if math.hypot(cua - cub, cva - cvb) > tol_uv:
            return False
        if (abs(u0a - u0b) > tol_uv or abs(u1a - u1b) > tol_uv or
                abs(v0a - v0b) > tol_uv or abs(v1a - v1b) > tol_uv):
            return False
        if not _max_pt_to_poly_dist(ca.points, cb.points, tol_uv):
            return False
        if not _max_pt_to_poly_dist(cb.points, ca.points, tol_uv):
            return False
    return True


def coalesce_contour_slabs(
    job: SliceJob,
    contours: list[list[Contour]],
    area_rtol: float = 0.002,
    tol_uv: Optional[float] = None,
) -> list[tuple[float, float, list[Contour]]]:
    """Merge consecutive touching prismatic slices with matching cross-section contours.

    Returns a list of (w_bot, w_top, contours) slabs spanning the solid accurately
    without redundant stacked extrusions on vertical walls or constant-section ribs.
    """
    if not job.slices or not contours:
        return []
    sl0 = job.slices[0]
    span = max(sl0.u1 - sl0.u0, sl0.v1 - sl0.v0, 1e-6)
    if tol_uv is None:
        tol_uv = max(span * 0.0015, 0.02 if job.units == 'mm' else 0.001)
    touch_tol = max(1e-5, abs(job.dw) * 1e-3)

    slabs: list[tuple[float, float, list[Contour]]] = []
    for sl, ctrs in zip(job.slices, contours):
        wb, wt = slice_bounds_w(sl, job.dw)
        if not ctrs or wt <= wb + 1e-9:
            continue
        if slabs:
            prev_wb, prev_wt, prev_ctrs = slabs[-1]
            if (abs(wb - prev_wt) <= touch_tol and
                    _contours_match_prismatic(prev_ctrs, ctrs, area_rtol, tol_uv)):
                slabs[-1] = (prev_wb, wt, prev_ctrs)
                continue
        slabs.append((wb, wt, ctrs))
    return slabs
