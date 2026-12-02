"""LAMINA benchmark shapes — 15 vectorized complicated analytical/ornate/high-genus solids + synthetic CAD B-rep."""
from __future__ import annotations

import dataclasses
import math
from typing import Callable, Optional
import numpy as np

from lamina.types import Bounds, SolidMeta

PI = math.pi
TAU = PI * 2.0


@dataclasses.dataclass
class ImplicitSolid:
    meta: SolidMeta
    bounds: Bounds
    implicit_fn: Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray]


def _bounds(r: float, y: Optional[float] = None) -> Bounds:
    yv = r if y is None else y
    return Bounds((-r, -yv, -r), (r, yv, r))


def _sphere() -> ImplicitSolid:
    r = 1.0
    return ImplicitSolid(
        meta=SolidMeta(
            id="sphere", name="Sphere", blurb="Control solid. Smooth genus-0.",
            units="unit", axis="y", min_feature=2.0, kind="smooth",
            exact_volume=(4.0 / 3.0) * PI * r**3, expected_max_contours=1,
        ),
        bounds=_bounds(1.05),
        implicit_fn=lambda x, y, z: np.sqrt(x * x + y * y + z * z) - r,
    )


def _torus() -> ImplicitSolid:
    R, r = 0.78, 0.30
    return ImplicitSolid(
        meta=SolidMeta(
            id="torus", name="Torus", blurb="Genus-1 donut. Slices split & keep inner hole.",
            units="unit", axis="y", min_feature=0.48, kind="holes",
            exact_volume=2.0 * PI * PI * R * r * r, expected_max_contours=2,
        ),
        bounds=_bounds(R + r + 0.06, r + 0.06),
        implicit_fn=lambda x, y, z: np.sqrt((np.sqrt(x * x + z * z) - R) ** 2 + y * y) - r,
    )


def _genus2() -> ImplicitSolid:
    R, r, sep = 0.52, 0.20, 0.52
    def fn(x, y, z):
        q1 = np.sqrt((x + sep) ** 2 + z * z) - R
        q2 = np.sqrt((x - sep) ** 2 + z * z) - R
        return np.minimum(np.sqrt(q1 * q1 + y * y) - r, np.sqrt(q2 * q2 + y * y) - r)
    return ImplicitSolid(
        meta=SolidMeta(
            id="genus2", name="Double torus", blurb="Two fused rings (genus 2). Must keep both holes.",
            units="unit", axis="y", min_feature=0.32, kind="holes", expected_max_contours=2,
        ),
        bounds=_bounds(R + r + sep + 0.06, r + 0.06),
        implicit_fn=fn,
    )


def _superellipsoid() -> ImplicitSolid:
    n = 6
    vol = (8.0 * 0.927719**3) / 0.886227
    return ImplicitSolid(
        meta=SolidMeta(
            id="superellipsoid", name="Superellipsoid", blurb="L6 rounded cube. Hard-corner test.",
            units="unit", axis="y", min_feature=0.40, kind="sharp",
            exact_volume=vol, expected_max_contours=1,
        ),
        bounds=_bounds(1.08),
        implicit_fn=lambda x, y, z: np.abs(x) ** n + np.abs(y) ** n + np.abs(z) ** n - 1.0,
    )


def _gear() -> ImplicitSolid:
    thick = 0.20
    def fn(x, y, z):
        zf = np.abs(y) - thick
        rad = np.hypot(x, z)
        th = np.arctan2(z, x)
        wave = np.cos(16.0 * th)
        tooth = np.where(wave > 0.18, 0.14 * np.minimum(1.0, np.maximum(0.0, (wave - 0.18) / 0.82)) ** 0.7, 0.0)
        outer = 0.70 + tooth
        radial = np.maximum(rad - outer, 0.20 - rad)
        return np.maximum(radial, zf)
    return ImplicitSolid(
        meta=SolidMeta(
            id="gear", name="Spur gear", blurb="16 teeth + hub bore.",
            units="unit", axis="y", min_feature=0.09, kind="sharp", expected_max_contours=2,
        ),
        bounds=_bounds(0.92, thick + 0.06),
        implicit_fn=fn,
    )


def _vase() -> ImplicitSolid:
    h = 1.15
    def fn(x, y, z):
        t = np.clip((y + h) / (2.0 * h), 0.0, 1.0)
        prof = 0.24 + 0.17 * (np.sin(PI * t) ** 0.75) + 0.045 * np.sin(2.0 * PI * t)
        prof = np.where(t > 0.84, 0.16 + 0.10 * (1.0 - t) / 0.16, prof)
        prof = np.where(t < 0.10, 0.34 - t * 0.8, prof)
        th = np.arctan2(z, x)
        flutes = 1.0 + 0.11 * np.sin(8.0 * th) * np.sin(PI * t)
        band = np.where((t > 0.56) & (t < 0.68), 1.0 + 0.07 * np.sin(28.0 * th), 1.0)
        r = prof * flutes * band
        return np.maximum(np.hypot(x, z) - r, np.abs(y) - h)
    return ImplicitSolid(
        meta=SolidMeta(
            id="vase", name="Fluted vase", blurb="Lathe profile + 8 flutes + 28-fold carved band.",
            units="unit", axis="y", min_feature=0.035, kind="ornate", expected_max_contours=1,
        ),
        bounds=_bounds(0.55, h + 0.04),
        implicit_fn=fn,
    )


def _ornament() -> ImplicitSolid:
    def fn(x, y, z):
        r = np.sqrt(x * x + y * y + z * z)
        rsafe = np.maximum(r, 1e-9)
        theta = np.arctan2(z, x)
        phi = np.arccos(np.clip(y / rsafe, -1.0, 1.0))
        rad = (
            0.82
            + 0.11 * np.sin(6.0 * theta) * np.sin(5.0 * phi)
            + 0.07 * np.cos(12.0 * theta) * np.sin(8.0 * phi)
            + 0.045 * np.sin(4.0 * theta + 3.0 * phi)
            + 0.03 * np.cos(16.0 * phi)
            + 0.025 * np.sin(10.0 * theta) * np.cos(6.0 * phi)
        )
        return np.where(r < 1e-9, -1.0, r - rad)
    return ImplicitSolid(
        meta=SolidMeta(
            id="ornament", name="Relief ornament", blurb="Spherical harmonic relief (6/12/16-fold).",
            units="unit", axis="y", min_feature=0.06, kind="ornate", expected_max_contours=1,
        ),
        bounds=_bounds(1.12),
        implicit_fn=fn,
    )


def _gyroid() -> ImplicitSolid:
    k = PI / 1.02
    t = 0.34
    box = 1.02
    def fn(x, y, z):
        g = np.sin(k * x) * np.cos(k * y) + np.sin(k * y) * np.cos(k * z) + np.sin(k * z) * np.cos(k * x)
        sheet = np.abs(g) - t
        cube = np.maximum(np.abs(x), np.maximum(np.abs(y), np.abs(z))) - box
        return np.maximum(sheet, cube)
    return ImplicitSolid(
        meta=SolidMeta(
            id="gyroid", name="Gyroid sponge", blurb="Triply periodic minimal surface, thickened, high genus.",
            units="unit", axis="y", min_feature=0.16, kind="high-genus", expected_max_contours=4,
        ),
        bounds=_bounds(box + 0.04),
        implicit_fn=fn,
    )


_TREFOIL_TS = np.linspace(0.0, TAU, 160, endpoint=False)
_TREFOIL_PTS = np.column_stack([
    (np.sin(_TREFOIL_TS) + 2.0 * np.sin(2.0 * _TREFOIL_TS)) / 3.15,
    np.sin(3.0 * _TREFOIL_TS) / 3.15,
    (np.cos(_TREFOIL_TS) - 2.0 * np.cos(2.0 * _TREFOIL_TS)) / 3.15,
])  # (160, 3)


def _trefoil() -> ImplicitSolid:
    rad = 0.20
    def fn(x, y, z):
        pts = np.stack([x, y, z], axis=-1)[..., None, :]  # (..., 1, 3)
        diff = pts - _TREFOIL_PTS
        d2 = np.min(np.sum(diff * diff, axis=-1), axis=-1)
        return np.sqrt(d2) - rad
    return ImplicitSolid(
        meta=SolidMeta(
            id="trefoil", name="Trefoil tube", blurb="Knotted tube. Slices branch & merge.",
            units="unit", axis="y", min_feature=0.40, kind="knotted", expected_max_contours=2,
        ),
        bounds=_bounds(1.12),
        implicit_fn=fn,
    )


def _mandala() -> ImplicitSolid:
    thick = 0.14
    w12 = [(0.68 * math.cos(i / 12 * TAU), 0.68 * math.sin(i / 12 * TAU)) for i in range(12)]
    w8 = [(0.40 * math.cos(i / 8 * TAU + PI / 8), 0.40 * math.sin(i / 8 * TAU + PI / 8)) for i in range(8)]
    def fn(x, y, z):
        th = np.arctan2(z, x)
        r = np.hypot(x, z)
        f = r - (1.0 + 0.035 * np.sin(16.0 * th))
        f = np.maximum(f, 0.17 - r)
        for cx, cz in w12:
            f = np.maximum(f, 0.105 - np.hypot(x - cx, z - cz))
        for cx, cz in w8:
            f = np.maximum(f, 0.07 - np.hypot(x - cx, z - cz))
        return np.maximum(f, np.abs(y) - thick)
    return ImplicitSolid(
        meta=SolidMeta(
            id="mandala", name="Rose window", blurb="12+8 lights, hub, 16-fold rim.",
            units="unit", axis="y", min_feature=0.14, kind="ornate", expected_max_contours=18,
        ),
        bounds=_bounds(1.08, thick + 0.05),
        implicit_fn=fn,
    )


def _cathedral() -> ImplicitSolid:
    thick = 0.12
    petals = [(0.62 * math.cos(i / 8 * TAU), 0.62 * math.sin(i / 8 * TAU)) for i in range(8)]
    inner = [(0.34 * math.cos(i / 8 * TAU + PI / 8), 0.34 * math.sin(i / 8 * TAU + PI / 8)) for i in range(8)]
    rim = [(0.88 * math.cos(i / 16 * TAU + PI / 16), 0.88 * math.sin(i / 16 * TAU + PI / 16)) for i in range(16)]
    def fn(x, y, z):
        th = np.arctan2(z, x)
        r = np.hypot(x, z)
        f = r - (1.0 + 0.025 * np.sin(32.0 * th))
        f = np.maximum(f, 0.11 - r)
        for cx, cz in petals:
            f = np.maximum(f, 0.13 - np.hypot(x - cx, z - cz))
        for cx, cz in inner:
            f = np.maximum(f, 0.075 - np.hypot(x - cx, z - cz))
        for cx, cz in rim:
            f = np.maximum(f, 0.048 - np.hypot(x - cx, z - cz))
        return np.maximum(f, np.abs(y) - thick)
    return ImplicitSolid(
        meta=SolidMeta(
            id="cathedral", name="Gothic rose", blurb="8 petals + 8 inner + 16 rim lights + hub.",
            units="unit", axis="y", min_feature=0.09, kind="ornate", expected_max_contours=16,
        ),
        bounds=_bounds(1.08, thick + 0.05),
        implicit_fn=fn,
    )


def _sd_star8(x: np.ndarray, z: np.ndarray, r: float) -> np.ndarray:
    c = 0.7071067811865476
    a = np.maximum(np.abs(x), np.abs(z)) - r * 0.72
    b = np.maximum(np.abs(x * c + z * c), np.abs(-x * c + z * c)) - r * 0.72
    return np.minimum(a, b)


def _stardisk() -> ImplicitSolid:
    thick = 0.13
    ring = [(0.62 * math.cos(i / 8 * TAU), 0.62 * math.sin(i / 8 * TAU)) for i in range(8)]
    def fn(x, y, z):
        f = np.hypot(x, z) - 1.0
        f = np.maximum(f, -_sd_star8(x, z, 0.28))
        for cx, cz in ring:
            f = np.maximum(f, -_sd_star8(x - cx, z - cz, 0.16))
        return np.maximum(f, np.abs(y) - thick)
    return ImplicitSolid(
        meta=SolidMeta(
            id="stardisk", name="Star disk", blurb="Central 8-point star + 8 surrounding stars.",
            units="unit", axis="y", min_feature=0.10, kind="ornate", expected_max_contours=8,
        ),
        bounds=_bounds(1.08, thick + 0.05),
        implicit_fn=fn,
    )


def _honeycomb() -> ImplicitSolid:
    thick = 0.11
    pitch = 0.28
    hole_r = 0.10
    hx = pitch * math.sqrt(3.0)
    hz = pitch
    def fn(x, y, z):
        f = np.hypot(x, z) - 1.0
        i0 = np.round(x / hx)
        j0 = np.round(z / hz)
        hole = np.full_like(x, -1e9)
        for di in (-2, -1, 0, 1, 2):
            for dj in (-2, -1, 0, 1, 2):
                ii = i0 + di
                jj = j0 + dj
                cx = ii * hx
                cz = jj * hz + (np.abs(ii) % 2) * (hz * 0.5)
                hole = np.maximum(hole, hole_r - np.hypot(x - cx, z - cz))
        f = np.maximum(f, hole)
        return np.maximum(f, np.abs(y) - thick)
    return ImplicitSolid(
        meta=SolidMeta(
            id="honeycomb", name="Honeycomb", blurb="Hex lattice of circular cells in a disk.",
            units="unit", axis="y", min_feature=0.12, kind="high-genus", expected_max_contours=12,
        ),
        bounds=_bounds(1.08, thick + 0.05),
        implicit_fn=fn,
    )


_GOLDEN = PI * (3.0 - math.sqrt(5.0))
_FIB_Y = np.array([1.0 - (i / 19.0) * 2.0 for i in range(20)])
_FIB_RAD = np.sqrt(np.maximum(0.0, 1.0 - _FIB_Y * _FIB_Y))
_FIB_TH = _GOLDEN * np.arange(20)
_FIB_WINDOWS = np.column_stack([np.cos(_FIB_TH) * _FIB_RAD, _FIB_Y, np.sin(_FIB_TH) * _FIB_RAD])


def _filigree() -> ImplicitSolid:
    R, wall, hole = 0.86, 0.10, 0.145
    pts_w = _FIB_WINDOWS * R
    def fn(x, y, z):
        r = np.sqrt(x * x + y * y + z * z)
        shell = np.abs(r - R) - wall
        pts = np.stack([x, y, z], axis=-1)[..., None, :]
        d_holes = np.min(np.linalg.norm(pts - pts_w, axis=-1), axis=-1)
        return np.maximum(shell, hole - d_holes)
    return ImplicitSolid(
        meta=SolidMeta(
            id="filigree", name="Filigree shell", blurb="Thin spherical cage with 20 Fibonacci windows.",
            units="unit", axis="y", min_feature=0.18, kind="high-genus", expected_max_contours=4,
        ),
        bounds=_bounds(R + wall + 0.06),
        implicit_fn=fn,
    )


def _lattice() -> ImplicitSolid:
    pitch, rad, box = 0.70, 0.11, 1.05
    axes = (-pitch, 0.0, pitch)
    def fn(x, y, z):
        d = np.full_like(x, 1e9)
        for a in axes:
            for b in axes:
                d = np.minimum(d, np.hypot(y - a, z - b) - rad)
                d = np.minimum(d, np.hypot(x - a, z - b) - rad)
                d = np.minimum(d, np.hypot(x - a, y - b) - rad)
        cube = np.maximum(np.abs(x), np.maximum(np.abs(y), np.abs(z))) - box
        return np.maximum(d, cube)
    return ImplicitSolid(
        meta=SolidMeta(
            id="lattice", name="Strut lattice", blurb="3x3x3 rod grid. High genus.",
            units="unit", axis="y", min_feature=0.22, kind="high-genus", expected_max_contours=4,
        ),
        bounds=_bounds(box + 0.04),
        implicit_fn=fn,
    )


SOLIDS: list[ImplicitSolid] = [
    _sphere(), _torus(), _genus2(), _superellipsoid(), _gear(),
    _vase(), _ornament(), _gyroid(), _trefoil(), _mandala(),
    _cathedral(), _stardisk(), _honeycomb(), _filigree(), _lattice(),
]

COMPLICATED: list[ImplicitSolid] = [
    s for s in SOLIDS
    if s.meta.kind in ("ornate", "high-genus", "knotted", "sharp", "holes")
]

SOLID_MAP: dict[str, ImplicitSolid] = {s.meta.id: s for s in SOLIDS}


def get_solid(solid_id: str) -> Optional[ImplicitSolid]:
    return SOLID_MAP.get(solid_id)
