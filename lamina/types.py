"""LAMINA core data structures and geometry helpers."""
from __future__ import annotations

import dataclasses
from typing import Literal, Optional
import numpy as np

Axis = Literal['x', 'y', 'z']
Verdict = Literal['PASS', 'WARN', 'FAIL']
DesignsCaptured = Literal['yes', 'partial', 'no']


@dataclasses.dataclass
class Vec3:
    x: float
    y: float
    z: float


@dataclasses.dataclass
class Point2:
    u: float
    v: float


@dataclasses.dataclass
class Contour:
    points: list[Point2]
    closed: bool
    area: float  # signed area: positive = CCW outer, negative = CW hole


@dataclasses.dataclass
class Slice:
    w: float          # position along cutting axis (slice midpoint)
    occ: np.ndarray   # Uint8 flat grid*grid occupancy bitmap
    grid: int
    u0: float
    v0: float
    u1: float
    v1: float
    area: float
    occupied: int
    contours: list[Contour]
    w_bot: Optional[float] = None
    w_top: Optional[float] = None


def slice_bounds_w(sl: Slice, default_dw: float) -> tuple[float, float]:
    """Return (w_bot, w_top) along the slicing axis for this slice."""
    if sl.w_bot is not None and sl.w_top is not None:
        return (float(sl.w_bot), float(sl.w_top))
    half = 0.5 * float(default_dw)
    return (float(sl.w) - half, float(sl.w) + half)


def slice_dw(sl: Slice, default_dw: float) -> float:
    """Return exact thickness of this slice along the slicing axis."""
    wb, wt = slice_bounds_w(sl, default_dw)
    return max(0.0, wt - wb)


@dataclasses.dataclass
class MeshData:
    positions: np.ndarray  # Float64 (or Float32), flat shape (N*3,)
    indices: np.ndarray    # Uint32, flat shape (M*3,)

    @property
    def n_vertices(self) -> int:
        return len(self.positions) // 3

    @property
    def n_triangles(self) -> int:
        return len(self.indices) // 3


@dataclasses.dataclass
class Bounds:
    min: tuple[float, float, float]
    max: tuple[float, float, float]


@dataclasses.dataclass
class SolidMeta:
    id: str
    name: str
    blurb: str
    units: Literal['mm', 'unit'] = 'mm'
    axis: Optional[Axis] = None
    min_feature: Optional[float] = None
    kind: str = 'cad'
    exact_volume: Optional[float] = None
    exact_area: Optional[float] = None
    expected_max_contours: Optional[int] = None


@dataclasses.dataclass
class SliceJob:
    solid_id: str
    axis: Axis
    layers: int
    grid: int
    bounds: Bounds
    dw: float
    slices: list[Slice]
    volume: float
    occupied_voxels: int
    elapsed_ms: float
    units: Literal['mm', 'unit'] = 'mm'
    contour_volume: float = 0.0
    script_contours: Optional[list[list[Contour]]] = None


@dataclasses.dataclass
class CompareReport:
    samples: int
    mean_mm: float
    rms_mm: float
    p95_mm: float
    max_mm: float
    capture: float       # fraction of original surface within threshold
    voxel_mm: float
    volume_original: float
    volume_rebuild: float
    volume_error: float
    units: Literal['mm', 'unit']
    verdict: Verdict
    note: str
    rev_mean_mm: float = 0.0
    rev_rms_mm: float = 0.0
    rev_p95_mm: float = 0.0
    rev_max_mm: float = 0.0
    rev_capture: float = 0.0
    iou: float = 0.0
    script_volume: float = 0.0
    script_volume_error: float = 0.0
    open_contours: int = 0
    voxel_p95_mm: float = 0.0
    voxel_capture: float = 0.0


@dataclasses.dataclass
class Diagnose:
    designs_captured: DesignsCaptured
    iou: float
    volume_error: float
    min_contours: int
    max_contours: int
    hole_contours: int
    nyquist: Optional[float]
    occupied_voxels: int
    mid_slice_index: int
    note: str


def mesh_bounds(mesh: MeshData) -> Bounds:
    """Calculate the 64-bit float bounding box of a mesh."""
    if len(mesh.positions) == 0:
        return Bounds((0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
    pos = mesh.positions.reshape(-1, 3)
    min_vals = pos.min(axis=0)
    max_vals = pos.max(axis=0)
    return Bounds(
        (float(min_vals[0]), float(min_vals[1]), float(min_vals[2])),
        (float(max_vals[0]), float(max_vals[1]), float(max_vals[2])),
    )


def mesh_volume(mesh: MeshData) -> float:
    """Calculate absolute volume of a mesh via divergence theorem (centroid-shifted for accuracy)."""
    if len(mesh.indices) == 0:
        return 0.0
    pos = mesh.positions.reshape(-1, 3).astype(np.float64)
    center = pos.mean(axis=0)
    pos_c = pos - center
    idx = mesh.indices.reshape(-1, 3)
    p0 = pos_c[idx[:, 0]]
    p1 = pos_c[idx[:, 1]]
    p2 = pos_c[idx[:, 2]]
    vol = np.sum(np.sum(p0 * np.cross(p1, p2), axis=1)) / 6.0
    return float(abs(vol))


def trusted_mesh_volume(mesh: MeshData) -> Optional[float]:
    """Return volume if the mesh has consistent half-edge winding, else None."""
    if len(mesh.indices) == 0:
        return None
    pos = mesh.positions.reshape(-1, 3).astype(np.float64)
    idx = mesh.indices.reshape(-1, 3)

    span = float(np.max(pos.max(axis=0) - pos.min(axis=0))) or 1.0
    scale = 1e4 / max(1.0, span * 0.01)
    qverts = np.round(pos * scale).astype(np.int64)
    qmin = qverts.min(axis=0)
    qrel = qverts - qmin
    if qrel.max() < 1_000_000:
        vkeys = qrel[:, 0] * 1_000_000_000_000 + qrel[:, 1] * 1_000_000 + qrel[:, 2]
        t_keys = vkeys[idx]
        e0 = np.stack([t_keys[:, 0], t_keys[:, 1]], axis=1)
        e1 = np.stack([t_keys[:, 1], t_keys[:, 2]], axis=1)
        e2 = np.stack([t_keys[:, 2], t_keys[:, 0]], axis=1)
        edges = np.concatenate([e0, e1, e2], axis=0)
        valid = edges[:, 0] != edges[:, 1]
        edges = edges[valid]
        if len(edges) > 0:
            lo = np.minimum(edges[:, 0], edges[:, 1])
            hi = np.maximum(edges[:, 0], edges[:, 1])
            fwd = edges[:, 0] < edges[:, 1]
            order = np.lexsort((hi, lo))
            lo_s = lo[order]
            hi_s = hi[order]
            fwd_s = fwd[order]
            same = (lo_s[:-1] == lo_s[1:]) & (hi_s[:-1] == hi_s[1:])
            if np.any(same):
                matched_opp = same & (fwd_s[:-1] != fwd_s[1:])
                consistency = float(np.sum(matched_opp)) / float(np.sum(same))
                if consistency < 0.75:
                    return None
    return mesh_volume(mesh)


def plane_bounds(axis: Axis, bounds: Bounds) -> dict[str, float]:
    """Get plane bounding limits and cutting limits as native floats."""
    if axis == 'x':
        return {
            'u0': float(bounds.min[1]), 'v0': float(bounds.min[2]),
            'u1': float(bounds.max[1]), 'v1': float(bounds.max[2]),
            'w0': float(bounds.min[0]), 'w1': float(bounds.max[0]),
        }
    elif axis == 'y':
        return {
            'u0': float(bounds.min[0]), 'v0': float(bounds.min[2]),
            'u1': float(bounds.max[0]), 'v1': float(bounds.max[2]),
            'w0': float(bounds.min[1]), 'w1': float(bounds.max[1]),
        }
    else:
        return {
            'u0': float(bounds.min[0]), 'v0': float(bounds.min[1]),
            'u1': float(bounds.max[0]), 'v1': float(bounds.max[1]),
            'w0': float(bounds.min[2]), 'w1': float(bounds.max[2]),
        }


def world_from_plane(axis: Axis, u: float, v: float, w: float) -> tuple[float, float, float]:
    """Convert plane coordinates (u, v, w) to world coordinates (x, y, z)."""
    if axis == 'x':
        return (w, u, v)
    elif axis == 'y':
        return (u, w, v)
    else:
        return (u, v, w)


def to_uv(axis: Axis, x: float, y: float, z: float) -> Point2:
    """Convert world coordinates to plane UV coordinates."""
    if axis == 'x':
        return Point2(y, z)
    elif axis == 'y':
        return Point2(x, z)
    else:
        return Point2(x, y)


def axis_w(axis: Axis, x: float, y: float, z: float) -> float:
    """Extract the slicing axis component from world coordinates."""
    if axis == 'x':
        return x
    elif axis == 'y':
        return y
    else:
        return z


def shortest_axis(bounds: Bounds) -> Axis:
    """Return the axis with the shortest dimension."""
    dx = float(bounds.max[0] - bounds.min[0])
    dy = float(bounds.max[1] - bounds.min[1])
    dz = float(bounds.max[2] - bounds.min[2])
    if dz <= dx and dz <= dy:
        return 'z'
    if dy <= dx:
        return 'y'
    return 'x'
