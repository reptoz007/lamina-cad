"""LAMINA automated test suite across complicated mathematical surfaces & real CAD B-rep files."""
from __future__ import annotations

import dataclasses
import os
from typing import Optional

import numpy as np

from lamina.shapes import COMPLICATED, SOLIDS, ImplicitSolid, get_solid
from lamina.slicer import recommended_opts, slice_implicit_solid, slice_mesh
from lamina.step_loader import load_step, tessellate_shape
from lamina.compare import compare_solid, contour_range, diagnose_job, build_script_mesh, verify_fusion_brep
from lamina.fusion_gen import generate_fusion
from lamina.python_gen import generate_python
from lamina.types import Bounds, SolidMeta, Verdict, axis_w, mesh_bounds


@dataclasses.dataclass
class TestResult:
    solid_id: str
    name: str
    kind: str
    layers: int
    grid: int
    axis: str
    volume: float
    reference: float
    ref_source: str
    volume_error: float
    iou: float
    min_contours: int
    max_contours: int
    occupied_voxels: int
    elapsed_ms: float
    verdict: Verdict
    designs_captured: str
    nyquist: Optional[float]
    topology_ok: bool
    open_contours: int
    note: str


def monte_carlo_volume(solid: ImplicitSolid, samples: int = 60000) -> float:
    b = solid.bounds
    rng = np.random.RandomState(0x9e3779b9 ^ len(solid.meta.id))
    xs = rng.uniform(b.min[0], b.max[0], samples)
    ys = rng.uniform(b.min[1], b.max[1], samples)
    zs = rng.uniform(b.min[2], b.max[2], samples)
    inside = np.count_nonzero(solid.implicit_fn(xs, ys, zs) <= 0.0)
    box = (b.max[0] - b.min[0]) * (b.max[1] - b.min[1]) * (b.max[2] - b.min[2])
    return float(box * (inside / samples))


def occupancy_iou_implicit(solid: ImplicitSolid, job, n: int = 36) -> float:
    b = solid.bounds
    xs = b.min[0] + (np.arange(n) + 0.5) / n * (b.max[0] - b.min[0])
    ys = b.min[1] + (np.arange(n) + 0.5) / n * (b.max[1] - b.min[1])
    zs = b.min[2] + (np.arange(n) + 0.5) / n * (b.max[2] - b.min[2])
    XX, YY, ZZ = np.meshgrid(xs, ys, zs, indexing='ij')
    a = solid.implicit_fn(XX, YY, ZZ) <= 0.0

    # Vectorized occupancy lookup in job
    pb_w0 = b.min[0] if job.axis == 'x' else (b.min[1] if job.axis == 'y' else b.min[2])
    pb_w1 = b.max[0] if job.axis == 'x' else (b.max[1] if job.axis == 'y' else b.max[2])
    W = XX if job.axis == 'x' else (YY if job.axis == 'y' else ZZ)
    U = YY if job.axis == 'x' else XX
    V = YY if job.axis == 'z' else ZZ

    sl0 = job.slices[0]
    k_idx = np.clip(((W - pb_w0) / (pb_w1 - pb_w0 or 1.0) * len(job.slices)).astype(np.int32), 0, len(job.slices) - 1)
    i_idx = ((U - sl0.u0) / (sl0.u1 - sl0.u0 or 1.0) * job.grid).astype(np.int32)
    j_idx = ((V - sl0.v0) / (sl0.v1 - sl0.v0 or 1.0) * job.grid).astype(np.int32)
    in_b = (i_idx >= 0) & (j_idx >= 0) & (i_idx < job.grid) & (j_idx < job.grid)
    b_occ = np.zeros_like(a)
    occ_vol = np.stack([sl.occ.reshape(job.grid, job.grid) for sl in job.slices], axis=0)
    b_occ[in_b] = occ_vol[k_idx[in_b], j_idx[in_b], i_idx[in_b]] != 0

    both = int(np.count_nonzero(a & b_occ))
    either = int(np.count_nonzero(a | b_occ))
    return 1.0 if either == 0 else float(both) / float(either)


def _verdict_of(err: float, iou: float, topology_ok: bool, open_c: int) -> Verdict:
    if open_c > 0 or ((not topology_ok) and iou < 0.80):
        return 'FAIL'
    if err < 0.08 and iou > 0.85 and topology_ok:
        return 'PASS'
    if err < 0.18 and iou > 0.70:
        return 'WARN'
    return 'FAIL'


def run_implicit_case(solid: ImplicitSolid, layers: Optional[int] = None, grid: Optional[int] = None) -> TestResult:
    opts = recommended_opts(solid.meta, solid.bounds, px_per_feature=2.5)
    # Match balanced resolution up to 192 grid / 72 layers for fast CLI suite runs
    g = grid if grid is not None else max(96, min(192, opts['grid']))
    l = layers if layers is not None else max(48, min(72, opts['layers']))

    job = slice_implicit_solid(solid.implicit_fn, solid.bounds, solid.meta, layers=l, grid=g, axis=solid.meta.axis)
    ref = solid.meta.exact_volume if solid.meta.exact_volume is not None else monte_carlo_volume(solid)
    ref_src = "analytical" if solid.meta.exact_volume is not None else "monte-carlo"
    vol_err = abs(job.volume - ref) / abs(ref) if ref > 1e-12 else 0.0
    iou = occupancy_iou_implicit(solid, job, n=36)
    diag = diagnose_job(solid.meta, job, iou, vol_err)
    open_c = sum(1 for sl in job.slices for c in sl.contours if not c.closed)
    topo_ok = solid.meta.expected_max_contours is None or diag.max_contours >= solid.meta.expected_max_contours
    verdict = _verdict_of(vol_err, iou, topo_ok, open_c)

    # Verify script generators run cleanly & parse as valid Python AST
    import ast
    fscript, _ = generate_fusion(solid.meta, job)
    pscript, _, _ = generate_python(solid.meta, job)
    ast.parse(fscript)
    ast.parse(pscript)

    return TestResult(
        solid_id=solid.meta.id,
        name=solid.meta.name,
        kind=solid.meta.kind,
        layers=job.layers,
        grid=job.grid,
        axis=job.axis,
        volume=job.volume,
        reference=ref,
        ref_source=ref_src,
        volume_error=vol_err,
        iou=iou,
        min_contours=diag.min_contours,
        max_contours=diag.max_contours,
        occupied_voxels=job.occupied_voxels,
        elapsed_ms=job.elapsed_ms,
        verdict=verdict,
        designs_captured=diag.designs_captured,
        nyquist=diag.nyquist,
        topology_ok=topo_ok,
        open_contours=open_c,
        note=diag.note,
    )


def run_synthetic_cad_cases() -> list[TestResult]:
    """Build & test complex CadQuery B-rep shapes (multi-vane impeller / twisted flange) through full STEP pipeline."""
    import cadquery as cq
    results: list[TestResult] = []

    # Complex B-rep test 1: 12-vane slotted impeller with filleted hub & through holes
    try:
        imp = (
            cq.Workplane("XY")
            .circle(25.0).extrude(4.0)
            .faces(">Z").workplane().circle(12.0).extrude(10.0)
            .faces("<Z").workplane().circle(5.0).cutThruAll()
        )
        # Add 12 radial vanes embedded cleanly 2mm inside r=12 hub (no tangent pinch ambiguity)
        vanes = cq.Workplane("XY").workplane(offset=4.0)
        for i in range(12):
            ang = i * 30.0
            vanes = vanes.union(
                cq.Workplane("XY").workplane(offset=4.0)
                .transformed(rotate=(0, 0, ang))
                .center(17.0, 0.0)
                .rect(14.0, 1.8)
                .extrude(8.0)
            )
        imp = imp.union(vanes)
        # Add 6 bolt holes cleanly placed between vanes
        import math
        hole_pts = [
            (17.5 * math.cos(math.radians(i * 60.0 + 15.0)), 17.5 * math.sin(math.radians(i * 60.0 + 15.0)))
            for i in range(6)
        ]
        imp = imp.faces("<Z").workplane().pushPoints(hole_pts).circle(1.5).cutThruAll()

        shape = imp.val().wrapped
        from OCP.GProp import GProp_GProps
        from OCP.BRepGProp import BRepGProp
        vp = GProp_GProps()
        BRepGProp.VolumeProperties_s(shape, vp)
        exact_v = float(abs(vp.Mass()))

        mesh = tessellate_shape(shape, 0.05, 0.25)
        meta = SolidMeta(
            id="cad_impeller_12vane", name="12-Vane B-Rep Impeller",
            blurb="Synthetic CadQuery 12-vane impeller with hub & 6 bolt holes.",
            units="mm", axis="z", min_feature=1.5, kind="cad-brep",
            exact_volume=exact_v, expected_max_contours=8,
        )
        opts = recommended_opts(meta, mesh_bounds(mesh))
        job = slice_mesh(mesh, meta, layers=opts['layers'], grid=opts['grid'], axis=opts['axis'])
        smesh = build_script_mesh(job)
        rep = compare_solid(mesh, meta, job, samples=2500, script_mesh=smesh)
        diag = diagnose_job(meta, job, rep.iou, rep.script_volume_error)
        topo_ok = diag.max_contours >= 8
        results.append(TestResult(
            solid_id=meta.id, name=meta.name, kind=meta.kind,
            layers=job.layers, grid=job.grid, axis=job.axis,
            volume=rep.script_volume, reference=rep.volume_original, ref_source="brep",
            volume_error=rep.script_volume_error, iou=rep.iou,
            min_contours=diag.min_contours, max_contours=diag.max_contours,
            occupied_voxels=job.occupied_voxels, elapsed_ms=job.elapsed_ms,
            verdict=rep.verdict, designs_captured=diag.designs_captured,
            nyquist=diag.nyquist, topology_ok=topo_ok, open_contours=rep.open_contours,
            note=f"fwd_p95={rep.p95_mm:.3f}mm rev_p95={rep.rev_p95_mm:.3f}mm | {diag.note}",
        ))
    except Exception as e:
        results.append(TestResult(
            solid_id="cad_impeller_12vane", name="12-Vane B-Rep Impeller", kind="cad-brep",
            layers=0, grid=0, axis="z", volume=0, reference=0, ref_source="err",
            volume_error=1.0, iou=0.0, min_contours=0, max_contours=0, occupied_voxels=0,
            elapsed_ms=0, verdict="FAIL", designs_captured="no", nyquist=None,
            topology_ok=False, open_contours=0, note=str(e),
        ))
    return results


def run_suite(which: str = "complicated", step_path: Optional[str] = None) -> list[TestResult]:
    """Run complicated surface benchmark suite + CAD B-rep cases."""
    results: list[TestResult] = []
    if which == "all":
        targets = SOLIDS
    elif which == "complicated":
        targets = COMPLICATED
    else:
        one = get_solid(which)
        if one is None:
            raise ValueError(f"Unknown test solid '{which}'. Available: {', '.join(s.meta.id for s in SOLIDS)}")
        targets = [one]

    for s in targets:
        results.append(run_implicit_case(s))

    if which in ("all", "complicated"):
        results.extend(run_synthetic_cad_cases())
        if step_path and os.path.exists(step_path):
            mesh, meta = load_step(step_path)
            opts = recommended_opts(meta, mesh_bounds(mesh))
            job = slice_mesh(mesh, meta, layers=opts['layers'], grid=opts['grid'], axis=opts['axis'])
            smesh = build_script_mesh(job)
            rep = compare_solid(mesh, meta, job, samples=2500, script_mesh=smesh)
            diag = diagnose_job(meta, job, rep.iou, rep.script_volume_error)
            results.append(TestResult(
                solid_id=meta.id, name=meta.name, kind="cad-step",
                layers=job.layers, grid=job.grid, axis=job.axis,
                volume=rep.script_volume, reference=rep.volume_original, ref_source="brep",
                volume_error=rep.script_volume_error, iou=rep.iou,
                min_contours=diag.min_contours, max_contours=diag.max_contours,
                occupied_voxels=job.occupied_voxels, elapsed_ms=job.elapsed_ms,
                verdict=rep.verdict, designs_captured=diag.designs_captured,
                nyquist=diag.nyquist, topology_ok=(rep.open_contours == 0),
                open_contours=rep.open_contours,
                note=f"fwd_p95={rep.p95_mm:.3f}mm rev_p95={rep.rev_p95_mm:.3f}mm | {diag.note}",
            ))

    return results
