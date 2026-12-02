#!/usr/bin/env python3
"""LAMINA CLI — Cut a 3D STEP/CAD model into 2D laminae, re-engineer it for Fusion 360 & Python STL, render & verify.

Usage:
    python lamina_cli.py info    diffuser.step
    python lamina_cli.py slice   diffuser.step --output lamina_output
    python lamina_cli.py verify  diffuser.step --output lamina_output
    python lamina_cli.py compare diffuser.step --layers 96 --grid 336
    python lamina_cli.py test    complicated
    python lamina_cli.py atomize diffuser.step --res 1000
"""
import argparse
import math
import os
import sys
import time
import warnings

warnings.filterwarnings("ignore", message="networkx backend defined more than once.*")

# Ensure workspace root is on sys.path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Force UTF-8 output on Windows consoles
if sys.platform == 'win32':
    try:
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
        sys.stderr.reconfigure(encoding='utf-8', errors='replace')
    except Exception:
        pass

from lamina.types import Bounds, mesh_bounds, mesh_volume, plane_bounds, trusted_mesh_volume
from lamina.step_loader import load_step
from lamina.contour import coalesce_contour_slabs
from lamina.slicer import (
    ISO_EPS, intersect_triangle, rasterize_edges, recommended_opts, slice_mesh,
)
from lamina.compare import (
    build_script_mesh, compare_solid, contour_range, diagnose_job,
    verify_fusion_brep, verify_python_stl_script, voxel_size,
)
from lamina.fusion_gen import fusion_filename, generate_fusion
from lamina.python_gen import generate_python, python_filename, svg_filename
from lamina.render import (
    render_comparison_png, render_png_filename, render_viewer_html, viewer_html_filename,
)
from lamina.test_suite import run_suite


# ────────────────────────────────────────────────
# Pretty-printing helpers
# ────────────────────────────────────────────────

def _banner():
    print()
    print("LAMINA — 3D→2D→3D CAD Decomposition & Re-engineering CLI")
    print("─" * 56)


def _progress(i: int, n: int):
    w = 30
    filled = int(w * i / max(1, n))
    bar = "█" * filled + "░" * (w - filled)
    print(f"\r  [{bar}] {i}/{n}", end="", flush=True)
    if i >= n:
        print()


def _ok(msg: str):
    print(f"  ✔ {msg}")


def _warn(msg: str):
    print(f"  ⚠ {msg}")


def _fail(msg: str):
    print(f"  ✖ {msg}")


# ────────────────────────────────────────────────
# Commands
# ────────────────────────────────────────────────

def cmd_info(args) -> int:
    _banner()
    print("\n[1/1] Loading CAD/Mesh file…")
    try:
        mesh, meta = load_step(args.step_file, linear_deflection=args.tolerance)
    except Exception as e:
        _fail(f"Failed to load: {e}")
        return 1

    bounds = mesh_bounds(mesh)
    vol = meta.exact_volume or trusted_mesh_volume(mesh) or mesh_volume(mesh)

    print(f"  File:      {os.path.basename(args.step_file)}")
    print(f"  Triangles: {mesh.n_triangles:,}")
    print(f"  Vertices:  {mesh.n_vertices:,}")
    print(f"  Bounds:    X[{bounds.min[0]:.2f}, {bounds.max[0]:.2f}]"
          f"  Y[{bounds.min[1]:.2f}, {bounds.max[1]:.2f}]"
          f"  Z[{bounds.min[2]:.2f}, {bounds.max[2]:.2f}]")
    vol_src = "exact B-Rep" if meta.exact_volume else "mesh"
    print(f"  Volume:    {vol:,.2f} {meta.units}³ ({vol_src})")
    if meta.exact_area:
        print(f"  Area:      {meta.exact_area:,.2f} {meta.units}²")
    print(f"  Min feat:  {meta.min_feature or 0:.2f} {meta.units}")
    print(f"  Axis:      {meta.axis} (auto-detected shortest)")

    opts = recommended_opts(meta, bounds)
    print(f"\n  Recommended: --grid {opts['grid']} --layers {opts['layers']} --axis {opts['axis']}")
    return 0


def _run_pipeline(args, compare_only: bool = False, verify_scripts: bool = False) -> int:
    _banner()
    t0 = time.perf_counter()

    # ── 1. Load ──
    print("\n[1/7] Loading CAD/Mesh file…")
    try:
        mesh, meta = load_step(args.step_file, linear_deflection=args.tolerance)
    except Exception as e:
        _fail(f"Failed to load: {e}")
        return 1

    bounds = mesh_bounds(mesh)
    vol = meta.exact_volume or trusted_mesh_volume(mesh) or mesh_volume(mesh)
    opts = recommended_opts(meta, bounds)

    axis = args.axis or opts['axis']
    layers = args.layers or opts['layers']
    grid = args.grid or opts['grid']
    if args.min_feature:
        meta.min_feature = args.min_feature

    print(f"  File:      {os.path.basename(args.step_file)}")
    print(f"  Triangles: {mesh.n_triangles:,}")
    print(f"  Bounds:    X[{bounds.min[0]:.2f}, {bounds.max[0]:.2f}]"
          f"  Y[{bounds.min[1]:.2f}, {bounds.max[1]:.2f}]"
          f"  Z[{bounds.min[2]:.2f}, {bounds.max[2]:.2f}]")
    print(f"  Volume:    {vol:,.2f} {meta.units}³ ({'exact B-Rep' if meta.exact_volume else 'mesh'})")
    print(f"  Min feat:  {meta.min_feature or 0:.2f} {meta.units}")
    print(f"  Axis:      {axis}")

    # ── 2. Slice ──
    adaptive = not getattr(args, "uniform", False)
    mode_lbl = "adaptive feature-aligned" if adaptive else "uniform"
    print(f"\n[2/7] Slicing {layers} layers × {grid} grid on {axis.upper()} axis ({mode_lbl})…")
    try:
        job = slice_mesh(
            mesh, meta, layers=layers, grid=grid, axis=axis,
            adaptive=adaptive, on_progress=_progress,
        )
    except Exception as e:
        _fail(f"Slicing failed: {e}")
        import traceback; traceback.print_exc()
        return 1

    cr = contour_range(job)
    vox = voxel_size(job)
    print(f"  Volume (Cavalieri): {job.volume:,.2f} {meta.units}³")
    print(f"  Volume (Contours):  {job.contour_volume:,.2f} {meta.units}³")
    print(f"  Grid cells cut:     {job.layers * grid * grid:,} ({job.occupied_voxels:,} solid)")
    print(f"  Voxel size:         {vox:.3f} {meta.units}  (mean dw={job.dw:.3f})")
    print(f"  Contours:           min={cr['min']} max={cr['max']} holes={cr['holes']}")
    print(f"  Elapsed:            {job.elapsed_ms/1000:.2f}s")

    out_dir = args.output
    if not compare_only or getattr(args, "render", False):
        os.makedirs(out_dir, exist_ok=True)

    # ── 3. Fusion 360 script ──
    fname = os.path.join(out_dir, fusion_filename(meta.id))
    pname = os.path.join(out_dir, python_filename(meta.id))
    if not compare_only:
        print("\n[3/7] Generating Fusion 360 script…")
        try:
            fscript, _ = generate_fusion(meta, job)
            with open(fname, 'w', encoding='utf-8') as f:
                f.write(fscript)
            sz = os.path.getsize(fname)
            n_slabs = len(coalesce_contour_slabs(job, job.script_contours or []))
            _ok(f"{fusion_filename(meta.id)} ({sz/1024:.1f} KB, {n_slabs} coalesced laminae from {job.layers} slices)")
        except Exception as e:
            _fail(f"Fusion script: {e}")
            import traceback; traceback.print_exc()
    else:
        print("\n[3/7] Skipping Fusion script (compare-only mode)")

    # ── 4. Python STL script ──
    if not compare_only:
        print("\n[4/7] Generating standalone Python reconstruction script…")
        try:
            pscript, _, mid_svg = generate_python(meta, job)
            with open(pname, 'w', encoding='utf-8') as f:
                f.write(pscript)
            _ok(f"{python_filename(meta.id)} ({os.path.getsize(pname)/1024:.1f} KB)")

            svgname = os.path.join(out_dir, svg_filename(meta.id))
            with open(svgname, 'w', encoding='utf-8') as f:
                f.write(mid_svg)
            _ok(f"{svg_filename(meta.id)}")
        except Exception as e:
            _fail(f"Python script: {e}")
            import traceback; traceback.print_exc()
    else:
        print("\n[4/7] Skipping Python script (compare-only mode)")

    # ── 5. Bidirectional Compare (Actual vs Script Model) ──
    print("\n[5/7] Comparing Actual CAD vs Script-Created 3D Model…")
    report = None
    script_mesh = None
    try:
        script_mesh = build_script_mesh(job)
        report = compare_solid(mesh, meta, job, samples=3000, script_mesh=script_mesh)
        print(f"  Script tris:  {script_mesh.n_triangles:,}  (open contours: {report.open_contours})")
        print(f"  Fwd (Orig→Script):  mean={report.mean_mm:.3f}  rms={report.rms_mm:.3f}  p95={report.p95_mm:.3f} {meta.units}  cap={report.capture*100:.1f}%")
        print(f"  Rev (Script→Orig):  mean={report.rev_mean_mm:.3f}  rms={report.rev_rms_mm:.3f}  p95={report.rev_p95_mm:.3f} {meta.units}  cap={report.rev_capture*100:.1f}%")
        cav_delta = (report.volume_rebuild - report.volume_original) / report.volume_original * 100.0 if report.volume_original else 0.0
        scr_delta = (report.script_volume - report.volume_original) / report.volume_original * 100.0 if report.volume_original else 0.0
        print(f"  3D IoU:       {report.iou:.3f}")
        print(f"  Volume:       orig={report.volume_original:,.1f}  cavalieri={report.volume_rebuild:,.1f} ({cav_delta:+.2f}%)  script={report.script_volume:,.1f} ({scr_delta:+.2f}%)")
        if report.verdict == 'PASS':
            _ok(f"Verdict: PASS — {report.note}")
        elif report.verdict == 'WARN':
            _warn(f"Verdict: WARN — {report.note}")
        else:
            _fail(f"Verdict: FAIL — {report.note}")
    except Exception as e:
        _fail(f"Comparison: {e}")
        import traceback; traceback.print_exc()

    # ── 6. Render Comparison PNG + Interactive HTML Viewer ──
    do_render = (not compare_only) or getattr(args, "render", False)
    if do_render and report is not None and script_mesh is not None:
        print("\n[6/7] Rendering Actual vs Script-Created comparison visuals…")
        try:
            png_path = os.path.join(out_dir, render_png_filename(meta.id))
            if render_comparison_png(png_path, meta, mesh, script_mesh, job, report):
                _ok(f"{render_png_filename(meta.id)} (4-panel shaded Z-buffer + heatmap + 2D slice)")
            html_path = os.path.join(out_dir, viewer_html_filename(meta.id))
            render_viewer_html(html_path, meta, mesh, script_mesh, job, report)
            _ok(f"{viewer_html_filename(meta.id)} (offline interactive 3D comparison viewer)")
        except Exception as e:
            _warn(f"Render warning: {e}")
    else:
        print("\n[6/7] Skipping render visuals")

    # ── 7. Diagnostics (+ optional live Script Execution & CAD B-Rep Sim) ──
    print("\n[7/7] Diagnostics…")
    try:
        ve = report.script_volume_error if report else 0.0
        iou_val = report.iou if report else 0.0
        diag = diagnose_job(meta, job, iou=iou_val, volume_error=ve)
        dc = diag.designs_captured
        icon = "✔" if dc == 'yes' else ("⚠" if dc == 'partial' else "✖")
        print(f"  Designs:  {icon} {dc.upper()}")
        if diag.nyquist is not None:
            print(f"  Nyquist:  {diag.nyquist:.1f} px (need ≥2)")
        print(f"  Note:     {diag.note}")
    except Exception as e:
        _fail(f"Diagnostics: {e}")
        import traceback; traceback.print_exc()

    if verify_scripts and not compare_only:
        print("\n[Verify] Executing generated scripts & simulating Fusion 360 B-Rep…")
        try:
            stl_test = os.path.join(out_dir, f"{meta.id}_verified.stl")
            py_res = verify_python_stl_script(pname, mesh, stl_test)
            _ok(
                f"Python STL executed: {py_res['stl_triangles']:,} tris, "
                f"vol={py_res['stl_volume']:,.1f} {meta.units}³, "
                f"fwd_p95={py_res['fwd_p95_mm']:.3f}, rev_p95={py_res['rev_p95_mm']:.3f}"
            )
        except Exception as e:
            _fail(f"Python script execution failed: {e}")
        try:
            fus_res = verify_fusion_brep(fname, mesh, orig_volume=vol)
            if fus_res.get("ok"):
                fus_delta = (fus_res['brep_volume'] - vol) / vol * 100.0 if vol else 0.0
                _ok(
                    f"Fusion B-Rep simulated: {fus_res['slabs_built']} slabs, "
                    f"base_solids={fus_res['n_solids']}, valid={fus_res['brep_valid']}, "
                    f"vol={fus_res['brep_volume']:,.1f} {meta.units}³ ({fus_delta:+.2f}%), "
                    f"fwd_p95={fus_res['fwd_p95_mm']:.3f}"
                )
            else:
                _fail(f"Fusion B-Rep sim failed: {fus_res}")
        except Exception as e:
            _fail(f"Fusion B-Rep sim error: {e}")

    elapsed = time.perf_counter() - t0
    print(f"\nDone in {elapsed:.1f}s! Files in {out_dir}/")
    if not compare_only:
        print(f"  • {fusion_filename(meta.id)}   — paste into Fusion 360 Scripts & Add-Ins")
        print(f"  • {python_filename(meta.id)} — standalone stdlib Python (smooth STL + volume)")
        print(f"  • {svg_filename(meta.id)}      — mid-slice 2D CAD cross-section")
        print(f"  • {render_png_filename(meta.id)}  — 4-panel shaded Actual vs Script render")
        print(f"  • {viewer_html_filename(meta.id)}  — offline interactive 3D comparison viewer")
    return 0


def cmd_test(args) -> int:
    _banner()
    which = args.target
    step_sample = args.step_file if args.step_file else (
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "diffuser.step")
    )
    print(f"\nRunning complicated-surfaces suite: target='{which}'…\n")
    try:
        results = run_suite(which, step_path=step_sample)
    except Exception as e:
        _fail(str(e))
        return 1

    hdr = f"  {'ID':20s} {'Class':11s} {'Cut':9s} {'VolErr':7s} {'IoU':6s} {'Contours':9s} {'Nyq':6s} {'Designs':8s} {'Verdict':7s}"
    print(hdr)
    print("  " + "─" * (len(hdr) - 2))
    for r in results:
        nyq_s = f"{r.nyquist:4.1f}" if r.nyquist is not None else "  —"
        print(
            f"  {r.solid_id:20s} {r.kind:11s} {f'{r.layers}x{r.grid}':9s} "
            f"{r.volume_error*100:6.2f}% {r.iou:6.3f} "
            f"{f'{r.min_contours}-{r.max_contours}':9s} {nyq_s:6s} "
            f"{r.designs_captured.upper():8s} {r.verdict:7s}"
        )

    n_pass = sum(1 for r in results if r.verdict == 'PASS')
    n_warn = sum(1 for r in results if r.verdict == 'WARN')
    n_fail = sum(1 for r in results if r.verdict == 'FAIL')
    print(f"\n  Summary: {n_pass} PASS / {n_warn} WARN / {n_fail} FAIL  (total {len(results)})")
    for r in results:
        if r.verdict != 'PASS':
            print(f"    • {r.solid_id}: {r.note}")
    return 0 if n_fail == 0 else 1


def cmd_atomize(args) -> int:
    """Streaming high-resolution N^3 (millions to billions of cells) Riemann/Cavalieri volume census."""
    _banner()
    res = max(32, int(args.res))
    print(f"\n[1/2] Loading {os.path.basename(args.step_file)}…")
    mesh, meta = load_step(args.step_file, linear_deflection=args.tolerance)
    bounds = mesh_bounds(mesh)
    axis = args.axis or meta.axis or 'z'
    ax_i = 0 if axis == 'x' else (1 if axis == 'y' else 2)

    pb = plane_bounds(axis, bounds)
    dw = (pb['w1'] - pb['w0']) / res
    longest = max(pb['u1'] - pb['u0'], pb['v1'] - pb['v0'], 1e-6)
    pad = longest * 0.005
    u0, u1 = pb['u0'] - pad, pb['u1'] + pad
    v0, v1 = pb['v0'] - pad, pb['v1'] + pad
    du = (u1 - u0) / res
    dv = (v1 - v0) / res

    import numpy as np
    pos = mesh.positions.reshape(-1, 3).astype(np.float64)
    idx = mesh.indices.reshape(-1, 3)
    w_tri = pos[:, ax_i][idx]
    w_min = w_tri.min(axis=1)
    w_max = w_tri.max(axis=1)

    total_cells = res * res * res
    print(f"\n[2/2] Streaming Riemann / Cavalieri atomization: {res}³ = {total_cells:,} pieces on {axis.upper()} axis…")
    t0 = time.perf_counter()
    occ_total = 0
    for k in range(res):
        w = pb['w0'] + (k + 0.5) * dw
        active = np.flatnonzero((w_min <= w + ISO_EPS) & (w_max >= w - ISO_EPS))
        segs = []
        for ti in active:
            r = idx[int(ti)]
            a, b, c = pos[int(r[0])], pos[int(r[1])], pos[int(r[2])]
            s = intersect_triangle(
                float(a[0]), float(a[1]), float(a[2]),
                float(b[0]), float(b[1]), float(b[2]),
                float(c[0]), float(c[1]), float(c[2]),
                axis, w,
            )
            if s:
                segs.extend(s)
        if segs:
            _, occ_k, _ = rasterize_edges(segs, res, u0, v0, u1, v1)
            occ_total += occ_k
        if (k & 31) == 31 or k == res - 1:
            _progress(k + 1, res)

    vol_est = occ_total * du * dv * dw
    vol_ref = meta.exact_volume or mesh_volume(mesh)
    err = abs(vol_est - vol_ref) / vol_ref if vol_ref > 0 else 0.0
    dt = time.perf_counter() - t0
    print(f"  Grid cells evaluated: {total_cells:,}")
    print(f"  Solid sub-pieces:     {occ_total:,}")
    print(f"  Integrated volume:    {vol_est:,.3f} {meta.units}³  (exact: {vol_ref:,.3f}, err: {err*100:.4f}%)")
    print(f"  Elapsed:              {dt:.2f}s")
    return 0


def cmd_web(args) -> int:
    from lamina_web import run_server

    run_server(
        host=args.host,
        port=args.port,
        open_browser=not args.no_browser,
    )
    return 0


# ────────────────────────────────────────────────
# Argument parser
# ────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(
        prog="lamina_cli",
        description="LAMINA CLI — Cut a 3D CAD model into 2D laminae, generate Fusion 360 & STL scripts, render & verify.",
    )
    sub = ap.add_subparsers(dest="command")

    # ── info ──
    p = sub.add_parser("info", help="Print geometry info without slicing")
    p.add_argument("step_file", help="Path to STEP/IGES/BREP/STL/OBJ file")
    p.add_argument("--tolerance", type=float, default=0.05,
                   help="Tessellation linear deflection (mm, default 0.05)")

    # ── slice / verify / compare ──
    for name, hlp, co, ver in [
        ("slice", "Full pipeline: load → slice → scripts → compare → render", False, False),
        ("verify", "Full pipeline + execute Python STL & simulate Fusion 360 B-Rep", False, True),
        ("compare", "Load, slice, compare only (no script generation)", True, False),
    ]:
        p = sub.add_parser(name, help=hlp)
        p.add_argument("step_file", help="Path to STEP/IGES/BREP/STL/OBJ file")
        p.add_argument("--layers", type=int, help="Number of layers (default: auto)")
        p.add_argument("--grid", type=int, help="Grid resolution (default: auto)")
        p.add_argument("--axis", choices=['x', 'y', 'z'], help="Slice axis (default: auto)")
        p.add_argument("--output", default="./lamina_output", help="Output directory")
        p.add_argument("--min-feature", type=float, help="Override min feature size (mm)")
        p.add_argument("--tolerance", type=float, default=0.05,
                       help="Tessellation linear deflection (mm, default 0.05)")
        p.add_argument("--uniform", action="store_true",
                       help="Disable adaptive feature-plane alignment and use uniform slice spacing")
        if co:
            p.add_argument("--render", action="store_true", help="Also emit comparison PNG/HTML")
        p.set_defaults(_compare_only=co, _verify=ver)

    # ── test ──
    pt = sub.add_parser("test", help="Run complicated-surfaces & CAD benchmark suite")
    pt.add_argument("target", nargs="?", default="complicated",
                    help="all | complicated | <solid_id> (e.g. gyroid, cathedral, mandala)")
    pt.add_argument("--step-file", help="Optional STEP file to include in benchmark")

    # ── atomize ──
    pa = sub.add_parser("atomize", help="Streaming N^3 voxel/Cavalieri census (millions to billions of pieces)")
    pa.add_argument("step_file", help="Path to STEP/IGES/BREP/STL/OBJ file")
    pa.add_argument("--res", type=int, default=400, help="Resolution N for N×N×N census (e.g. 1000 = 1B)")
    pa.add_argument("--axis", choices=['x', 'y', 'z'], help="Slice axis")
    pa.add_argument("--tolerance", type=float, default=0.05, help="Tessellation deflection (mm)")

    # ── web ──
    pw = sub.add_parser("web", help="Launch local drag-and-drop LAMINA web UI")
    pw.add_argument("--host", default="127.0.0.1", help="Bind address (default 127.0.0.1)")
    pw.add_argument("--port", type=int, default=8000, help="HTTP port (default 8000)")
    pw.add_argument("--no-browser", action="store_true", help="Do not auto-open the browser")

    args = ap.parse_args()
    if not args.command:
        ap.print_help()
        sys.exit(0)

    if args.command == "info":
        sys.exit(cmd_info(args))
    elif args.command in ("slice", "verify", "compare"):
        sys.exit(_run_pipeline(args, compare_only=args._compare_only, verify_scripts=args._verify))
    elif args.command == "test":
        sys.exit(cmd_test(args))
    elif args.command == "atomize":
        sys.exit(cmd_atomize(args))
    elif args.command == "web":
        sys.exit(cmd_web(args))


if __name__ == "__main__":
    main()
