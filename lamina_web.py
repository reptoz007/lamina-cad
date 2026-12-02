"""LAMINA Web Server — FastAPI drag-and-drop interface for 3D→2D→3D CAD decomposition."""
from __future__ import annotations

import math
import os
import re
import sys
import threading
import time
import traceback
import uuid
import webbrowser
from pathlib import Path
from typing import Any, Optional

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, JSONResponse

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from lamina.compare import (  # noqa: E402
    build_script_mesh,
    compare_solid,
    contour_range,
    diagnose_job,
    verify_fusion_brep,
    verify_python_stl_script,
    voxel_size,
)
from lamina.contour import coalesce_contour_slabs  # noqa: E402
from lamina.fusion_gen import fusion_filename, generate_fusion  # noqa: E402
from lamina.python_gen import generate_python, python_filename, svg_filename  # noqa: E402
from lamina.render import (  # noqa: E402
    render_comparison_png,
    render_png_filename,
    render_viewer_html,
    viewer_html_filename,
)
from lamina.slicer import recommended_opts, slice_mesh  # noqa: E402
from lamina.step_loader import load_step  # noqa: E402
from lamina.types import mesh_bounds, mesh_volume, trusted_mesh_volume  # noqa: E402

WEB_DIR = BASE_DIR / "web"
JOBS_DIR = BASE_DIR / "lamina_web_jobs"

ALLOWED_EXTS = {".step", ".stp", ".iges", ".igs", ".brep", ".brp", ".stl", ".obj"}

PIPELINE_LOCK = threading.Lock()
JOBS_LOCK = threading.Lock()
JOBS: dict[str, dict[str, Any]] = {}

app = FastAPI(title="LAMINA Web", version="1.0.0")


def _clean_filename(raw_name: str) -> str:
    base = os.path.basename(raw_name or "model.step").strip()
    base = re.sub(r"[^A-Za-z0-9._-]+", "_", base)
    return base or "model.step"


def _parse_bool(val: Any, default: bool) -> bool:
    if val is None or val == "":
        return default
    if isinstance(val, bool):
        return val
    s = str(val).strip().lower()
    if s in ("1", "true", "yes", "on"):
        return True
    if s in ("0", "false", "no", "off"):
        return False
    return default


def _parse_opt_int(val: Any, name: str, lo: int, hi: int) -> Optional[int]:
    if val is None or str(val).strip() == "":
        return None
    try:
        num = int(str(val).strip())
    except ValueError:
        raise HTTPException(status_code=400, detail=f"Invalid integer for {name}: {val!r}")
    if num < lo or num > hi:
        raise HTTPException(status_code=400, detail=f"{name} must be between {lo} and {hi}")
    return num


def _parse_opts(
    axis: Optional[str] = None,
    layers: Any = None,
    grid: Any = None,
    tolerance: Any = 0.05,
    uniform: Any = False,
    verify: Any = True,
) -> dict[str, Any]:
    ax = (axis or "").strip().lower()
    if ax in ("", "auto", "none"):
        parsed_axis = None
    elif ax in ("x", "y", "z"):
        parsed_axis = ax
    else:
        raise HTTPException(status_code=400, detail=f"Invalid axis {axis!r}; expected auto, x, y, or z")

    parsed_layers = _parse_opt_int(layers, "layers", 4, 2000)
    parsed_grid = _parse_opt_int(grid, "grid", 16, 2000)

    try:
        tol = float(tolerance) if (tolerance is not None and str(tolerance).strip() != "") else 0.05
    except ValueError:
        raise HTTPException(status_code=400, detail=f"Invalid tolerance: {tolerance!r}")
    if not (0.002 <= tol <= 5.0):
        raise HTTPException(status_code=400, detail="tolerance must be between 0.002 and 5.0 mm")

    return {
        "axis": parsed_axis,
        "layers": parsed_layers,
        "grid": parsed_grid,
        "tolerance": tol,
        "uniform": _parse_bool(uniform, False),
        "verify": _parse_bool(verify, True),
    }


def _update_job(job_id: str, **fields: Any) -> None:
    with JOBS_LOCK:
        if job_id in JOBS:
            JOBS[job_id].update(fields)


def _append_log(job_id: str, line: str) -> None:
    with JOBS_LOCK:
        if job_id in JOBS:
            JOBS[job_id]["logs"].append(line)


def _finite_or_none(v: Optional[float]) -> Optional[float]:
    if v is None or not math.isfinite(float(v)):
        return None
    return float(v)


def _run_job(job_id: str, input_path: Path, job_dir: Path, opts: dict[str, Any]) -> None:
    try:
        _update_job(job_id, status="running", progress=3, stage="Waiting for pipeline lock…")
        with PIPELINE_LOCK:
            t0 = time.perf_counter()
            job_dir.mkdir(parents=True, exist_ok=True)

            # [1/7] Load CAD/Mesh
            _update_job(job_id, progress=8, stage="[1/7] Loading CAD/Mesh file…")
            _append_log(job_id, f"[1/7] Loading {input_path.name} (tol={opts['tolerance']:.3f} mm)…")
            mesh, meta = load_step(str(input_path), linear_deflection=opts["tolerance"])
            bounds = mesh_bounds(mesh)
            vol = meta.exact_volume or trusted_mesh_volume(mesh) or mesh_volume(mesh)
            rec = recommended_opts(meta, bounds)

            axis = opts["axis"] or rec["axis"]
            layers = opts["layers"] or rec["layers"]
            grid = opts["grid"] or rec["grid"]
            adaptive = not opts["uniform"]
            _append_log(
                job_id,
                f"  Loaded {mesh.n_triangles:,} tris | vol={vol:,.2f} {meta.units}^3 | "
                f"axis={axis.upper()} layers={layers} grid={grid}",
            )

            # [2/7] Slice
            mode_lbl = "adaptive feature-aligned" if adaptive else "uniform"
            _update_job(job_id, progress=16, stage=f"[2/7] Slicing {layers}x{grid} ({mode_lbl})…")
            _append_log(job_id, f"[2/7] Slicing {layers} layers x {grid} grid on {axis.upper()} ({mode_lbl})…")

            def _on_prog(done: int, total: int) -> None:
                frac = done / max(1, total)
                _update_job(job_id, progress=int(16 + frac * 30))

            job = slice_mesh(
                mesh, meta, layers=layers, grid=grid, axis=axis,
                adaptive=adaptive, on_progress=_on_prog,
            )
            cr = contour_range(job)
            vox = voxel_size(job)
            _append_log(
                job_id,
                f"  Cavalieri={job.volume:,.2f} | Contours={job.contour_volume:,.2f} {meta.units}^3 | "
                f"contours={cr['min']}..{cr['max']} holes={cr['holes']} ({job.elapsed_ms/1000:.2f}s)",
            )

            # [3/7] Fusion 360 script
            _update_job(job_id, progress=52, stage="[3/7] Generating Autodesk Fusion 360 script…")
            _append_log(job_id, "[3/7] Generating Fusion 360 script…")
            fname_only = fusion_filename(meta.id)
            fpath = job_dir / fname_only
            fscript, _ = generate_fusion(meta, job)
            fpath.write_text(fscript, encoding="utf-8")
            n_slabs = len(coalesce_contour_slabs(job, job.script_contours or []))
            _append_log(
                job_id,
                f"  Wrote {fname_only} ({fpath.stat().st_size/1024:.1f} KB, {n_slabs} coalesced laminae from {job.layers} slices)",
            )

            # [4/7] Standalone Python STL script + Mid SVG
            _update_job(job_id, progress=62, stage="[4/7] Generating Python STL script & mid-slice SVG…")
            _append_log(job_id, "[4/7] Generating standalone Python script & SVG…")
            pname_only = python_filename(meta.id)
            ppath = job_dir / pname_only
            pscript, _, mid_svg = generate_python(meta, job)
            ppath.write_text(pscript, encoding="utf-8")

            svg_only = svg_filename(meta.id)
            svg_path = job_dir / svg_only
            svg_path.write_text(mid_svg, encoding="utf-8")
            _append_log(job_id, f"  Wrote {pname_only} ({ppath.stat().st_size/1024:.1f} KB) + {svg_only}")

            # [5/7] Bidirectional Compare
            _update_job(job_id, progress=72, stage="[5/7] Comparing Actual CAD vs Script-Created Model…")
            _append_log(job_id, "[5/7] Bidirectional surface & volume comparison…")
            script_mesh = build_script_mesh(job)
            report = compare_solid(mesh, meta, job, samples=3000, script_mesh=script_mesh)
            _append_log(
                job_id,
                f"  Verdict: {report.verdict} — {report.note}",
            )

            # [6/7] Render comparison PNG & interactive HTML viewer
            _update_job(job_id, progress=82, stage="[6/7] Rendering 4-panel comparison & 3D HTML viewer…")
            _append_log(job_id, "[6/7] Rendering comparison PNG & interactive 3D HTML viewer…")
            png_only = render_png_filename(meta.id)
            png_path = job_dir / png_only
            render_comparison_png(str(png_path), meta, mesh, script_mesh, job, report)

            html_only = viewer_html_filename(meta.id)
            html_path = job_dir / html_only
            render_viewer_html(str(html_path), meta, mesh, script_mesh, job, report)
            _append_log(job_id, f"  Rendered {png_only} + {html_only}")

            # [7/7] Diagnostics (+ optional script execution & OCP B-Rep simulation)
            _update_job(job_id, progress=89, stage="[7/7] Diagnostics & Verification…")
            diag = diagnose_job(meta, job, iou=report.iou, volume_error=report.script_volume_error)
            _append_log(job_id, f"[7/7] Diagnostics: {diag.note}")

            verify_data: Optional[dict[str, Any]] = None
            stl_only: Optional[str] = None
            if opts["verify"]:
                _update_job(job_id, progress=92, stage="[Verify] Executing Python STL & simulating Fusion B-Rep…")
                _append_log(job_id, "[Verify] Executing generated Python STL & simulating Fusion 360 B-Rep…")
                stl_only = f"{meta.id}_verified.stl"
                stl_path = job_dir / stl_only
                py_res = verify_python_stl_script(str(ppath), mesh, str(stl_path))
                _append_log(
                    job_id,
                    f"  Python STL: {py_res['stl_triangles']:,} tris, vol={py_res['stl_volume']:,.1f}, "
                    f"fwd_p95={py_res['fwd_p95_mm']:.3f}, rev_p95={py_res['rev_p95_mm']:.3f}",
                )
                fus_res = verify_fusion_brep(str(fpath), mesh, orig_volume=vol)
                _append_log(
                    job_id,
                    f"  Fusion B-Rep: {fus_res.get('slabs_built', 0)} slabs, valid={fus_res.get('brep_valid')}, "
                    f"vol={fus_res.get('brep_volume', 0.0):,.1f}, fwd_p95={fus_res.get('fwd_p95_mm', 0.0):.3f}",
                )
                verify_data = {
                    "python_stl": {
                        "triangles": int(py_res["stl_triangles"]),
                        "vertices": int(py_res["stl_vertices"]),
                        "volume": _finite_or_none(py_res["stl_volume"]),
                        "is_watertight": bool(py_res["is_watertight"]),
                        "fwd_p95_mm": _finite_or_none(py_res["fwd_p95_mm"]),
                        "rev_p95_mm": _finite_or_none(py_res["rev_p95_mm"]),
                    },
                    "fusion_brep": {
                        "ok": bool(fus_res.get("ok")),
                        "slabs_built": int(fus_res.get("slabs_built", 0)),
                        "slices_built": int(fus_res.get("slices_built", 0)),
                        "failed_faces": int(fus_res.get("failed_faces", 0)),
                        "invalid_slabs": int(fus_res.get("invalid_slabs", 0)),
                        "fuse_window_ok": bool(fus_res.get("fuse_window_ok", False)),
                        "n_solids": int(fus_res.get("n_solids", 0)),
                        "brep_valid": bool(fus_res.get("brep_valid", False)),
                        "brep_volume": _finite_or_none(fus_res.get("brep_volume")),
                        "volume_error": _finite_or_none(fus_res.get("volume_error")),
                        "fwd_p95_mm": _finite_or_none(fus_res.get("fwd_p95_mm")),
                        "rev_p95_mm": _finite_or_none(fus_res.get("rev_p95_mm")),
                    },
                }

            elapsed_total = time.perf_counter() - t0
            _append_log(job_id, f"Done in {elapsed_total:.1f}s!")

            files_map: dict[str, str] = {
                "fusion_py": f"/api/jobs/{job_id}/files/{fname_only}",
                "python_py": f"/api/jobs/{job_id}/files/{pname_only}",
                "mid_svg": f"/api/jobs/{job_id}/files/{svg_only}",
                "compare_png": f"/api/jobs/{job_id}/files/{png_only}",
                "viewer_html": f"/api/jobs/{job_id}/files/{html_only}",
            }
            names_map: dict[str, str] = {
                "fusion_py": fname_only,
                "python_py": pname_only,
                "mid_svg": svg_only,
                "compare_png": png_only,
                "viewer_html": html_only,
            }
            if stl_only and (job_dir / stl_only).exists():
                files_map["stl"] = f"/api/jobs/{job_id}/files/{stl_only}"
                names_map["stl"] = stl_only

            result = {
                "elapsed_s": round(elapsed_total, 2),
                "meta": {
                    "id": meta.id,
                    "name": meta.name,
                    "units": meta.units,
                    "kind": meta.kind,
                    "triangles": int(mesh.n_triangles),
                    "min_feature": _finite_or_none(meta.min_feature),
                    "bounds_min": [round(float(x), 3) for x in bounds.min],
                    "bounds_max": [round(float(x), 3) for x in bounds.max],
                    "exact_volume": _finite_or_none(vol),
                    "volume_source": "exact B-Rep" if meta.exact_volume else "mesh",
                },
                "slicing": {
                    "axis": job.axis,
                    "adaptive": adaptive,
                    "layers": int(job.layers),
                    "coalesced_laminae": int(n_slabs),
                    "grid": int(job.grid),
                    "mean_dw": _finite_or_none(job.dw),
                    "voxel_size": _finite_or_none(vox),
                    "cavalieri_volume": _finite_or_none(job.volume),
                    "contour_volume": _finite_or_none(job.contour_volume),
                    "occupied_voxels": int(job.occupied_voxels),
                    "min_contours": int(cr["min"]),
                    "max_contours": int(cr["max"]),
                    "holes": int(cr["holes"]),
                },
                "compare": {
                    "verdict": report.verdict,
                    "note": report.note,
                    "script_triangles": int(script_mesh.n_triangles),
                    "open_contours": int(report.open_contours),
                    "iou": _finite_or_none(report.iou),
                    "volume_original": _finite_or_none(report.volume_original),
                    "volume_rebuild": _finite_or_none(report.volume_rebuild),
                    "volume_error": _finite_or_none(report.volume_error),
                    "script_volume": _finite_or_none(report.script_volume),
                    "script_volume_error": _finite_or_none(report.script_volume_error),
                    "fwd_mean_mm": _finite_or_none(report.mean_mm),
                    "fwd_rms_mm": _finite_or_none(report.rms_mm),
                    "fwd_p95_mm": _finite_or_none(report.p95_mm),
                    "fwd_capture": _finite_or_none(report.capture),
                    "rev_mean_mm": _finite_or_none(report.rev_mean_mm),
                    "rev_rms_mm": _finite_or_none(report.rev_rms_mm),
                    "rev_p95_mm": _finite_or_none(report.rev_p95_mm),
                    "rev_capture": _finite_or_none(report.rev_capture),
                },
                "diagnostics": {
                    "designs_captured": diag.designs_captured,
                    "nyquist": _finite_or_none(diag.nyquist),
                    "note": diag.note,
                },
                "verify": verify_data,
                "files": files_map,
                "filenames": names_map,
            }

            _update_job(
                job_id,
                status="done",
                progress=100,
                stage="Completed",
                result=result,
                error=None,
            )
    except Exception as exc:
        err_msg = f"{type(exc).__name__}: {exc}"
        _append_log(job_id, f"ERROR: {err_msg}")
        _append_log(job_id, traceback.format_exc())
        _update_job(job_id, status="error", stage="Failed", error=err_msg)


@app.get("/")
def index():
    index_path = WEB_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=500, detail="Frontend web/index.html missing")
    return FileResponse(str(index_path), media_type="text/html")


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "version": "1.0.0",
        "formats": sorted(ALLOWED_EXTS),
    }


@app.post("/api/jobs")
async def create_job(
    file: UploadFile = File(...),
    axis: str = Form("auto"),
    layers: str = Form(""),
    grid: str = Form(""),
    tolerance: str = Form("0.05"),
    uniform: str = Form("false"),
    verify: str = Form("true"),
):
    safe_name = _clean_filename(file.filename or "upload.step")
    ext = os.path.splitext(safe_name)[1].lower()
    if ext not in ALLOWED_EXTS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file extension {ext!r}. Allowed: {', '.join(sorted(ALLOWED_EXTS))}",
        )
    opts = _parse_opts(
        axis=axis, layers=layers, grid=grid,
        tolerance=tolerance, uniform=uniform, verify=verify,
    )

    JOBS_DIR.mkdir(parents=True, exist_ok=True)
    job_id = uuid.uuid4().hex[:12]
    job_dir = JOBS_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    dst_path = job_dir / safe_name

    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded file is empty")
    dst_path.write_bytes(content)

    with JOBS_LOCK:
        JOBS[job_id] = {
            "job_id": job_id,
            "filename": safe_name,
            "status": "queued",
            "progress": 0,
            "stage": "Queued",
            "logs": [f"Uploaded {safe_name} ({len(content)/1024:.1f} KB)"],
            "created_at": time.time(),
            "options": opts,
            "result": None,
            "error": None,
        }

    t = threading.Thread(
        target=_run_job,
        args=(job_id, dst_path, job_dir, opts),
        name=f"lamina-job-{job_id}",
        daemon=True,
    )
    t.start()
    return {"job_id": job_id}


@app.get("/api/jobs")
def list_jobs():
    with JOBS_LOCK:
        items = []
        for j in JOBS.values():
            res = j.get("result") or {}
            cmp = res.get("compare") or {}
            items.append({
                "job_id": j["job_id"],
                "filename": j["filename"],
                "status": j["status"],
                "progress": j["progress"],
                "verdict": cmp.get("verdict"),
                "created_at": j["created_at"],
            })
        items.sort(key=lambda x: x["created_at"], reverse=True)
        return {"jobs": items[:25]}


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str):
    if not re.fullmatch(r"[A-Za-z0-9_-]{4,32}", job_id):
        raise HTTPException(status_code=400, detail="Invalid job ID")
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found")
        return JSONResponse({
            "job_id": job["job_id"],
            "filename": job["filename"],
            "status": job["status"],
            "progress": job["progress"],
            "stage": job["stage"],
            "logs": list(job["logs"]),
            "created_at": job["created_at"],
            "options": dict(job["options"]),
            "result": job["result"],
            "error": job["error"],
        })


@app.get("/api/jobs/{job_id}/files/{filename}")
def get_job_file(
    job_id: str,
    filename: str,
    download: int = Query(0),
):
    if not re.fullmatch(r"[A-Za-z0-9_-]{4,32}", job_id):
        raise HTTPException(status_code=400, detail="Invalid job ID")
    if (
        not filename
        or "/" in filename
        or "\\" in filename
        or ".." in filename
        or filename != os.path.basename(filename)
    ):
        raise HTTPException(status_code=400, detail="Invalid filename")

    job_dir = (JOBS_DIR / job_id).resolve()
    target = (job_dir / filename).resolve()
    try:
        target.relative_to(job_dir)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid file path")

    if not target.is_file():
        raise HTTPException(status_code=404, detail="File not found")

    ext = target.suffix.lower()
    media = None
    if ext == ".png":
        media = "image/png"
    elif ext == ".svg":
        media = "image/svg+xml"
    elif ext == ".html":
        media = "text/html; charset=utf-8"
    elif ext == ".py":
        media = "text/plain; charset=utf-8"
    elif ext == ".stl":
        media = "application/octet-stream"

    if download:
        return FileResponse(str(target), filename=filename, media_type=media or "application/octet-stream")
    return FileResponse(str(target), media_type=media)


def run_server(host: str = "127.0.0.1", port: int = 8000, open_browser: bool = True) -> None:
    import uvicorn

    url_host = "127.0.0.1" if host in ("0.0.0.0", "::") else host
    url = f"http://{url_host}:{port}"
    print(f"LAMINA Web UI starting at {url}")
    if open_browser:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    uvicorn.run(app, host=host, port=port, log_level="info")


if __name__ == "__main__":
    run_server()
