"""LAMINA rendering engine — Z-buffered shaded 3D comparison PNG + offline interactive HTML viewer."""
from __future__ import annotations

import json
import math
import os
from typing import Optional

import numpy as np

from lamina.types import Bounds, CompareReport, MeshData, SliceJob, SolidMeta, mesh_bounds, world_from_plane
from lamina.compare import mesh_surface_distances, mid_slice_index


def render_png_filename(solid_id: str) -> str:
    return f"LAMINA_{solid_id}_Compare.png"


def viewer_html_filename(solid_id: str) -> str:
    return f"LAMINA_{solid_id}_Viewer.html"


# ---------------------------------------------------------------------------
# Fast Vectorized Z-Buffered 3D Mesh Rasterizer (Zero Painter-Sort Glitches)
# ---------------------------------------------------------------------------

def _look_at_basis(eye: np.ndarray, target: np.ndarray, up: np.ndarray) -> np.ndarray:
    f = target - eye
    f /= (np.linalg.norm(f) or 1.0)
    r = np.cross(f, up)
    r /= (np.linalg.norm(r) or 1.0)
    u = np.cross(r, f)
    return np.stack([r, u, -f], axis=0)  # rows: right, up, -forward


def _rasterize_mesh_zbuf(
    mesh: MeshData,
    center: np.ndarray,
    radius: float,
    width: int = 560,
    height: int = 560,
    base_rgb: tuple[float, float, float] = (0.76, 0.83, 0.75),
    tri_rgb: Optional[np.ndarray] = None,
    bg_rgb: tuple[float, float, float] = (0.045, 0.055, 0.07),
    elev_deg: float = 28.0,
    azim_deg: float = 38.0,
) -> np.ndarray:
    """Render an orthographic shaded 3D mesh with exact per-pixel Z-buffering."""
    img = np.empty((height, width, 3), dtype=np.float32)
    img[:, :] = bg_rgb
    if mesh.n_triangles == 0:
        return (np.clip(img, 0, 1) * 255).astype(np.uint8)

    pos = mesh.positions.reshape(-1, 3).astype(np.float64) - center
    idx = mesh.indices.reshape(-1, 3)

    az = math.radians(azim_deg)
    el = math.radians(elev_deg)
    eye = np.array([
        math.cos(el) * math.cos(az),
        math.cos(el) * math.sin(az),
        math.sin(el),
    ], dtype=np.float64)
    # Use Z-up unless viewing almost straight down Z
    up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    R = _look_at_basis(eye, np.zeros(3), up)  # (3, 3)

    cam_v = pos @ R.T  # X=right, Y=up, Z=-depth (larger Z = closer to camera)
    # Fit nicely inside viewport with margin
    scale = 0.43 * min(width, height) / max(radius, 1e-6)
    sx = cam_v[:, 0] * scale + width * 0.5
    sy = -cam_v[:, 1] * scale + height * 0.5  # image y goes down
    sz = cam_v[:, 2]

    a = cam_v[idx[:, 0]]
    b = cam_v[idx[:, 1]]
    c = cam_v[idx[:, 2]]

    # Face normals in camera space
    nrm = np.cross(b - a, c - a)
    nlen = np.linalg.norm(nrm, axis=1, keepdims=True)
    valid = (nlen[:, 0] > 1e-12)
    nrm_u = np.zeros_like(nrm)
    nrm_u[valid] = nrm[valid] / nlen[valid]

    # Two-sided Lambertian + slight specular + rim light
    l1 = np.array([0.45, 0.65, 0.60], dtype=np.float64)
    l1 /= np.linalg.norm(l1)
    l2 = np.array([-0.60, -0.25, 0.35], dtype=np.float64)
    l2 /= np.linalg.norm(l2)

    ndotl1 = np.abs(nrm_u @ l1)
    ndotl2 = np.abs(nrm_u @ l2)
    # Half-vector specular
    hvec = l1 + np.array([0.0, 0.0, 1.0])
    hvec /= np.linalg.norm(hvec)
    spec = (np.abs(nrm_u @ hvec) ** 24) * 0.18
    shade = np.clip(0.24 + 0.62 * ndotl1 + 0.22 * ndotl2 + spec, 0.0, 1.15).astype(np.float32)

    if tri_rgb is None:
        colors = np.tile(np.array(base_rgb, dtype=np.float32), (len(idx), 1)) * shade[:, None]
    else:
        colors = tri_rgb.astype(np.float32) * shade[:, None]
    colors = np.clip(colors, 0.0, 1.0)

    ax, ay, az_p = sx[idx[:, 0]], sy[idx[:, 0]], sz[idx[:, 0]]
    bx, by, bz_p = sx[idx[:, 1]], sy[idx[:, 1]], sz[idx[:, 1]]
    cx, cy, cz_p = sx[idx[:, 2]], sy[idx[:, 2]], sz[idx[:, 2]]

    # Screen-space signed area
    area2 = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
    vis = valid & (np.abs(area2) > 0.02)

    vis_ids = np.flatnonzero(vis)
    if len(vis_ids) == 0:
        return (np.clip(img, 0, 1) * 255).astype(np.uint8)

    # Bounding boxes clipped to image
    minx = np.maximum(0, np.floor(np.minimum(np.minimum(ax[vis_ids], bx[vis_ids]), cx[vis_ids])).astype(np.int32))
    maxx = np.minimum(width - 1, np.ceil(np.maximum(np.maximum(ax[vis_ids], bx[vis_ids]), cx[vis_ids])).astype(np.int32))
    miny = np.maximum(0, np.floor(np.minimum(np.minimum(ay[vis_ids], by[vis_ids]), cy[vis_ids])).astype(np.int32))
    maxy = np.minimum(height - 1, np.ceil(np.maximum(np.maximum(ay[vis_ids], by[vis_ids]), cy[vis_ids])).astype(np.int32))

    zbuf = np.full((height, width), -1e18, dtype=np.float64)

    for k in range(len(vis_ids)):
        ti = int(vis_ids[k])
        x0, x1 = int(minx[k]), int(maxx[k])
        y0, y1 = int(miny[k]), int(maxy[k])
        if x1 < x0 or y1 < y0:
            continue

        x0_t, y0_t = float(ax[ti]), float(ay[ti])
        x1_t, y1_t = float(bx[ti]), float(by[ti])
        x2_t, y2_t = float(cx[ti]), float(cy[ti])
        inv_a = 1.0 / float(area2[ti])
        z0_t, z1_t, z2_t = float(az_p[ti]), float(bz_p[ti]), float(cz_p[ti])
        col = colors[ti]

        # Fast single-pixel center test for sub-pixel triangles
        if x0 == x1 and y0 == y1:
            px, py = x0 + 0.5, y0 + 0.5
            w0 = ((x1_t - px) * (y2_t - py) - (y1_t - py) * (x2_t - px)) * inv_a
            w1 = ((x2_t - px) * (y0_t - py) - (y2_t - py) * (x0_t - px)) * inv_a
            w2 = 1.0 - w0 - w1
            if w0 >= -1e-4 and w1 >= -1e-4 and w2 >= -1e-4:
                zp = w0 * z0_t + w1 * z1_t + w2 * z2_t
                if zp > zbuf[y0, x0]:
                    zbuf[y0, x0] = zp
                    img[y0, x0] = col
            continue

        xs = np.arange(x0, x1 + 1, dtype=np.float64)[None, :] + 0.5
        ys = np.arange(y0, y1 + 1, dtype=np.float64)[:, None] + 0.5
        w0 = ((x1_t - xs) * (y2_t - ys) - (y1_t - ys) * (x2_t - xs)) * inv_a
        w1 = ((x2_t - xs) * (y0_t - ys) - (y2_t - ys) * (x0_t - xs)) * inv_a
        w2 = 1.0 - w0 - w1
        inside = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
        if not np.any(inside):
            continue
        zp = w0 * z0_t + w1 * z1_t + w2 * z2_t
        sub_z = zbuf[y0 : y1 + 1, x0 : x1 + 1]
        upd = inside & (zp > sub_z)
        if np.any(upd):
            sub_z[upd] = zp[upd]
            sub_img = img[y0 : y1 + 1, x0 : x1 + 1]
            sub_img[upd] = col

    return (np.clip(img, 0, 1) * 255).astype(np.uint8)


def _error_heatmap_colors(orig_mesh: MeshData, script_mesh: MeshData, vmax: float) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-triangle RGB error heatmap for orig_mesh against script_mesh."""
    pos = orig_mesh.positions.reshape(-1, 3).astype(np.float64)
    idx = orig_mesh.indices.reshape(-1, 3)
    centroids = (pos[idx[:, 0]] + pos[idx[:, 1]] + pos[idx[:, 2]]) / 3.0
    dists = mesh_surface_distances(centroids, script_mesh, k=16)

    t = np.clip(dists / max(vmax, 1e-6), 0.0, 1.0)
    # Perceptual sage-green (0) -> warm gold (0.5) -> bright coral-red (1.0)
    rgb = np.empty((len(t), 3), dtype=np.float32)
    low = t < 0.5
    tl = t[low] * 2.0
    th = (t[~low] - 0.5) * 2.0
    rgb[low, 0] = 0.30 + 0.65 * tl
    rgb[low, 1] = 0.85 - 0.10 * tl
    rgb[low, 2] = 0.55 - 0.35 * tl
    rgb[~low, 0] = 0.95
    rgb[~low, 1] = 0.75 - 0.55 * th
    rgb[~low, 2] = 0.20 - 0.05 * th
    return rgb, dists


# ---------------------------------------------------------------------------
# 4-Panel Engineering Comparison Sheet PNG (Matplotlib + Z-Buffer)
# ---------------------------------------------------------------------------

def render_comparison_png(
    out_path: str,
    meta: SolidMeta,
    orig_mesh: MeshData,
    script_mesh: MeshData,
    job: SliceJob,
    report: CompareReport,
) -> bool:
    """Render a 4-panel high-resolution comparison sheet to PNG. Returns True if written."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.colors import LinearSegmentedColormap
        from matplotlib.cm import ScalarMappable
    except ImportError:
        return False

    b = mesh_bounds(orig_mesh)
    center = np.array([
        0.5 * (b.min[0] + b.max[0]),
        0.5 * (b.min[1] + b.max[1]),
        0.5 * (b.min[2] + b.max[2]),
    ], dtype=np.float64)
    radius = 0.5 * math.sqrt(
        (b.max[0] - b.min[0]) ** 2 + (b.max[1] - b.min[1]) ** 2 + (b.max[2] - b.min[2]) ** 2
    )

    vmax = max(report.p95_mm * 2.2, report.voxel_mm * 2.0, 0.25)
    tri_rgb, _ = _error_heatmap_colors(orig_mesh, script_mesh, vmax=vmax)

    img_orig = _rasterize_mesh_zbuf(orig_mesh, center, radius, base_rgb=(0.74, 0.84, 0.74))
    img_script = _rasterize_mesh_zbuf(script_mesh, center, radius, base_rgb=(0.86, 0.74, 0.58))
    img_heat = _rasterize_mesh_zbuf(orig_mesh, center, radius, tri_rgb=tri_rgb)

    plt.rcParams.update({
        "figure.facecolor": "#0c0f14",
        "axes.facecolor": "#0c0f14",
        "text.color": "#e6edf3",
        "axes.labelcolor": "#9fb0c0",
        "xtick.color": "#7d8b99",
        "ytick.color": "#7d8b99",
        "axes.edgecolor": "#262d38",
    })

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 10.5), dpi=150)
    fig.subplots_adjust(left=0.04, right=0.96, top=0.89, bottom=0.06, wspace=0.14, hspace=0.18)

    u_lbl = "mm" if job.units == "mm" else "u"
    verdict_col = "#4ade80" if report.verdict == "PASS" else ("#facc15" if report.verdict == "WARN" else "#f87171")
    fig.suptitle(
        f"LAMINA Verification — {meta.name}  ({job.layers}×{job.grid}² on {job.axis.upper()} axis)   |   Verdict: {report.verdict}",
        fontsize=14, fontweight="bold", color="#f0f6fc", y=0.96,
    )
    scr_delta = (report.script_volume - report.volume_original) / report.volume_original * 100.0 if report.volume_original else 0.0
    fig.text(
        0.5, 0.922,
        f"Orig Vol: {report.volume_original:,.1f} {u_lbl}³   ·   Script Vol: {report.script_volume:,.1f} {u_lbl}³ ({scr_delta:+.2f}%)   ·   "
        f"Fwd p95: {report.p95_mm:.3f} {u_lbl}   ·   Rev p95: {report.rev_p95_mm:.3f} {u_lbl}   ·   IoU: {report.iou:.3f}   ·   Open Loops: {report.open_contours}",
        ha="center", fontsize=9.8, color=verdict_col, family="monospace",
    )

    # Panel 1: Actual Model
    ax0 = axes[0, 0]
    ax0.imshow(img_orig)
    ax0.set_title(f"1. Actual CAD Model ({orig_mesh.n_triangles:,} tris)", fontsize=11, pad=8)
    ax0.axis("off")

    # Panel 2: Script-Created Model
    ax1 = axes[0, 1]
    ax1.imshow(img_script)
    ax1.set_title(f"2. Script-Created 3D Model ({script_mesh.n_triangles:,} tris)", fontsize=11, pad=8)
    ax1.axis("off")

    # Panel 3: Error Heatmap
    ax2 = axes[1, 0]
    ax2.imshow(img_heat)
    ax2.set_title(f"3. Surface Deviation Heatmap (p95={report.p95_mm:.3f} {u_lbl}, Capture={report.capture*100:.1f}%)", fontsize=11, pad=8)
    ax2.axis("off")
    cmap = LinearSegmentedColormap.from_list("lamina_err", [(0.30, 0.85, 0.55), (0.95, 0.75, 0.20), (0.95, 0.20, 0.15)])
    sm = ScalarMappable(cmap=cmap)
    sm.set_clim(0.0, vmax)
    cbar = fig.colorbar(sm, ax=ax2, fraction=0.042, pad=0.02)
    cbar.set_label(f"Error ({u_lbl})", color="#b8c4d0", fontsize=9)
    cbar.ax.tick_params(colors="#9fb0c0", labelsize=8)

    # Panel 4: Mid-Slice 2D Cross Section (Actual vs Script Simplified)
    ax3 = axes[1, 1]
    mid_i = mid_slice_index(job)
    if job.slices:
        sl = job.slices[mid_i]
        for c in sl.contours:
            us = [p.u for p in c.points] + [c.points[0].u]
            vs = [p.v for p in c.points] + [c.points[0].v]
            ax3.plot(us, vs, color="#6ee7b7", linewidth=1.6, alpha=0.85, label="Actual slice" if c is sl.contours[0] else None)
        sc_list = job.script_contours[mid_i] if job.script_contours and mid_i < len(job.script_contours) else []
        for idx_c, c in enumerate(sc_list):
            us = [p.u for p in c.points] + [c.points[0].u]
            vs = [p.v for p in c.points] + [c.points[0].v]
            ax3.plot(us, vs, color="#fbbf24", linewidth=1.0, linestyle="--", alpha=0.95, label="Script loop" if idx_c == 0 else None)
        ax3.set_aspect("equal")
        ax3.grid(True, color="#1f2937", linewidth=0.6)
        ax3.set_title(f"4. Mid-Slice #{mid_i} ({job.axis.upper()}={sl.w:.2f} {u_lbl}) — {len(sl.contours)} Contours", fontsize=11, pad=8)
        ax3.set_xlabel(f"U ({u_lbl})")
        ax3.set_ylabel(f"V ({u_lbl})")
        handles, labels = ax3.get_legend_handles_labels()
        if handles:
            ax3.legend(loc="upper right", facecolor="#131922", edgecolor="#2d3748", fontsize=8.5)

    fig.savefig(out_path, facecolor=fig.get_facecolor())
    plt.close(fig)
    return True


# ---------------------------------------------------------------------------
# Offline Self-Contained Interactive 3D Comparison HTML Viewer
# ---------------------------------------------------------------------------

def _downsample_mesh_for_html(mesh: MeshData, max_tris: int = 18000) -> tuple[list[float], list[int]]:
    n_t = mesh.n_triangles
    pos = mesh.positions.reshape(-1, 3)
    idx = mesh.indices.reshape(-1, 3)
    if n_t > max_tris:
        step = max(1, n_t // max_tris)
        idx = idx[::step]
    # Compact vertices referenced by selected triangles
    used, inv = np.unique(idx.ravel(), return_inverse=True)
    sub_pos = np.round(pos[used], 3).ravel().tolist()
    sub_idx = inv.tolist()
    return sub_pos, sub_idx


def render_viewer_html(
    out_path: str,
    meta: SolidMeta,
    orig_mesh: MeshData,
    script_mesh: MeshData,
    job: SliceJob,
    report: CompareReport,
) -> None:
    """Write a standalone offline interactive 3D HTML viewer (zero external scripts required)."""
    b = mesh_bounds(orig_mesh)
    center = [
        0.5 * (b.min[0] + b.max[0]),
        0.5 * (b.min[1] + b.max[1]),
        0.5 * (b.min[2] + b.max[2]),
    ]
    radius = 0.5 * math.sqrt(
        (b.max[0] - b.min[0]) ** 2 + (b.max[1] - b.min[1]) ** 2 + (b.max[2] - b.min[2]) ** 2
    ) or 1.0

    o_pos, o_idx = _downsample_mesh_for_html(orig_mesh, 16000)
    s_pos, s_idx = _downsample_mesh_for_html(script_mesh, 16000)

    # Sample up to 24 slices' contours for Explode mode
    step_sl = max(1, len(job.slices) // 24)
    slice_lines = []
    for k in range(0, len(job.slices), step_sl):
        sl = job.slices[k]
        if not sl.contours:
            continue
        segs = []
        for c in sl.contours:
            ring = []
            c_step = max(1, len(c.points) // 90)
            for p in c.points[::c_step]:
                wx, wy, wz = world_from_plane(job.axis, p.u, p.v, sl.w)
                ring.append([round(wx, 2), round(wy, 2), round(wz, 2)])
            segs.append(ring)
        slice_lines.append({"w": round(sl.w, 2), "loops": segs})

    payload = json.dumps({
        "name": meta.name,
        "axis": job.axis,
        "center": center,
        "radius": radius,
        "orig": {"v": o_pos, "i": o_idx},
        "script": {"v": s_pos, "i": s_idx},
        "slices": slice_lines,
        "metrics": {
            "verdict": report.verdict,
            "fwdP95": round(report.p95_mm, 3),
            "revP95": round(report.rev_p95_mm, 3),
            "iou": round(report.iou, 3),
            "volOrig": round(report.volume_original, 1),
            "volScript": round(report.script_volume, 1),
            "volErrPct": round(report.script_volume_error * 100, 2),
            "capturePct": round(report.capture * 100, 1),
            "units": "mm" if job.units == "mm" else "u",
        },
    })

    html = f'''<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>LAMINA Viewer — {meta.name}</title>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{ background: #0a0d12; color: #e6edf3; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; height: 100vh; display: flex; flex-direction: column; overflow: hidden; }}
  header {{ display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 12px; padding: 10px 16px; background: #11161f; border-bottom: 1px solid #222a36; font-size: 12px; }}
  .title {{ font-weight: 700; font-size: 14px; color: #f0f6fc; }}
  .pill {{ padding: 4px 10px; border-radius: 999px; background: #1a2230; color: #9fb0c0; border: 1px solid #2a3444; cursor: pointer; font-family: inherit; font-size: 12px; }}
  .pill.active {{ background: #4ade80; color: #052e16; border-color: #4ade80; font-weight: 700; }}
  .badge {{ padding: 3px 9px; border-radius: 6px; font-weight: 700; }}
  .PASS {{ background: #14532d; color: #86efac; }}
  .WARN {{ background: #422006; color: #fde047; }}
  .FAIL {{ background: #450a0a; color: #fca5a5; }}
  #wrap {{ flex: 1; position: relative; }}
  canvas {{ width: 100%; height: 100%; display: block; cursor: grab; }}
  canvas:active {{ cursor: grabbing; }}
  #hud {{ position: absolute; bottom: 12px; left: 14px; background: rgba(17,22,31,0.85); border: 1px solid #263040; border-radius: 8px; padding: 8px 12px; font-size: 11px; line-height: 1.55; pointer-events: none; }}
</style>
</head>
<body>
<header>
  <div><span class="title">LAMINA 3D</span> · {meta.name} · <span class="badge {report.verdict}">{report.verdict}</span></div>
  <div style="display:flex;gap:6px;flex-wrap:wrap" id="modes">
    <button class="pill active" data-mode="split">Side-by-Side</button>
    <button class="pill" data-mode="overlay">Overlay</button>
    <button class="pill" data-mode="orig">Actual Only</button>
    <button class="pill" data-mode="script">Script Rebuild</button>
    <button class="pill" data-mode="slices">2D Slices</button>
  </div>
</header>
<div id="wrap">
  <canvas id="c"></canvas>
  <div id="hud"></div>
</div>
<script>
const D = {payload};
const canvas = document.getElementById("c");
const ctx = canvas.getContext("2d");
const hud = document.getElementById("hud");
let mode = "split", yaw = 0.65, pitch = 0.48, zoom = 1.0, dragging = false, lx = 0, ly = 0;

hud.innerHTML =
  `Drag to orbit · Scroll to zoom<br>` +
  `Orig Vol: ${{D.metrics.volOrig}} ${{D.metrics.units}}³ · Script Vol: ${{D.metrics.volScript}} (${{D.metrics.volErrPct}}%)<br>` +
  `Fwd p95: ${{D.metrics.fwdP95}} ${{D.metrics.units}} · Rev p95: ${{D.metrics.revP95}} ${{D.metrics.units}} · IoU: ${{D.metrics.iou}} · Capture: ${{D.metrics.capturePct}}%`;

document.querySelectorAll("#modes .pill").forEach(b => {{
  b.onclick = () => {{
    document.querySelectorAll("#modes .pill").forEach(x => x.classList.remove("active"));
    b.classList.add("active");
    mode = b.dataset.mode;
    draw();
  }};
}});

canvas.onmousedown = e => {{ dragging = true; lx = e.clientX; ly = e.clientY; }};
window.onmouseup = () => dragging = false;
window.onmousemove = e => {{
  if (!dragging) return;
  yaw += (e.clientX - lx) * 0.008;
  pitch = Math.max(-1.45, Math.min(1.45, pitch + (e.clientY - ly) * 0.008));
  lx = e.clientX; ly = e.clientY;
  draw();
}};
canvas.onwheel = e => {{ e.preventDefault(); zoom = Math.max(0.35, Math.min(4.0, zoom * (e.deltaY > 0 ? 0.92 : 1.09))); draw(); }};
window.onresize = draw;

function buildTris(mesh, baseRgb, wireAlpha) {{
  const v = mesh.v, idx = mesh.i, tris = [];
  for (let t = 0; t < idx.length; t += 3) {{
    const a = idx[t]*3, b = idx[t+1]*3, c = idx[t+2]*3;
    const ax=v[a]-D.center[0], ay=v[a+1]-D.center[1], az=v[a+2]-D.center[2];
    const bx=v[b]-D.center[0], by=v[b+1]-D.center[1], bz=v[b+2]-D.center[2];
    const cx=v[c]-D.center[0], cy=v[c+1]-D.center[1], cz=v[c+2]-D.center[2];
    const ux=bx-ax, uy=by-ay, uz=bz-az, vx=cx-ax, vy=cy-ay, vz=cz-az;
    let nx=uy*vz-uz*vy, ny=uz*vx-ux*vz, nz=ux*vy-uy*vx;
    const nl = Math.hypot(nx, ny, nz) || 1;
    nx/=nl; ny/=nl; nz/=nl;
    tris.push({{ax,ay,az,bx,by,bz,cx,cy,cz,nx,ny,nz,rgb:baseRgb,wa:wireAlpha}});
  }}
  return tris;
}}

const origTris = buildTris(D.orig, [175, 212, 175], 0);
const scriptTris = buildTris(D.script, [224, 182, 130], 0);

function proj(x, y, z, cy, sy, cp, sp, sc, ox, oy) {{
  const x1 = x * cy - y * sy;
  const y1 = x * sy + y * cy;
  const z1 = z;
  const y2 = y1 * cp - z1 * sp;
  const z2 = y1 * sp + z1 * cp;
  return [ox + x1 * sc, oy - z2 * sc, y2];
}}

function renderSet(tris, ox, oy, sc, cy, sy, cp, sp) {{
  const list = [];
  for (let i = 0; i < tris.length; i++) {{
    const t = tris[i];
    const p0 = proj(t.ax, t.ay, t.az, cy, sy, cp, sp, sc, ox, oy);
    const p1 = proj(t.bx, t.by, t.bz, cy, sy, cp, sp, sc, ox, oy);
    const p2 = proj(t.cx, t.cy, t.cz, cy, sy, cp, sp, sc, ox, oy);
    const n2 = proj(t.nx, t.ny, t.nz, cy, sy, cp, sp, 1, 0, 0);
    const light = 0.30 + 0.65 * Math.abs(0.45 * n2[0] + 0.55 * n2[1] - 0.6 * n2[2]);
    list.push({{z: (p0[2]+p1[2]+p2[2])/3, p0, p1, p2, l: Math.min(1, light), rgb: t.rgb}});
  }}
  list.sort((a, b) => a.z - b.z);
  for (let i = 0; i < list.length; i++) {{
    const q = list[i];
    ctx.beginPath();
    ctx.moveTo(q.p0[0], q.p0[1]);
    ctx.lineTo(q.p1[0], q.p1[1]);
    ctx.lineTo(q.p2[0], q.p2[1]);
    ctx.closePath();
    ctx.fillStyle = `rgb(${{(q.rgb[0]*q.l)|0}},${{(q.rgb[1]*q.l)|0}},${{(q.rgb[2]*q.l)|0}})`;
    ctx.fill();
  }}
}}

function draw() {{
  const w = canvas.width = canvas.clientWidth;
  const h = canvas.height = canvas.clientHeight;
  ctx.fillStyle = "#0a0d12";
  ctx.fillRect(0, 0, w, h);
  const cy = Math.cos(yaw), sy = Math.sin(yaw), cp = Math.cos(pitch), sp = Math.sin(pitch);
  const sc = (Math.min(w, h) * 0.36 / D.radius) * zoom;

  if (mode === "split") {{
    const sc2 = sc * 0.78;
    renderSet(origTris, w * 0.27, h * 0.5, sc2, cy, sy, cp, sp);
    renderSet(scriptTris, w * 0.73, h * 0.5, sc2, cy, sy, cp, sp);
    ctx.fillStyle = "#9fb0c0"; ctx.font = "12px monospace";
    ctx.fillText("ACTUAL CAD MODEL", w * 0.27 - 58, 28);
    ctx.fillText("SCRIPT REBUILD", w * 0.73 - 50, 28);
  }} else if (mode === "orig") {{
    renderSet(origTris, w * 0.5, h * 0.5, sc, cy, sy, cp, sp);
  }} else if (mode === "script") {{
    renderSet(scriptTris, w * 0.5, h * 0.5, sc, cy, sy, cp, sp);
  }} else if (mode === "overlay") {{
    renderSet(origTris, w * 0.5, h * 0.5, sc, cy, sy, cp, sp);
    ctx.globalAlpha = 0.55;
    renderSet(scriptTris, w * 0.5, h * 0.5, sc, cy, sy, cp, sp);
    ctx.globalAlpha = 1.0;
  }} else {{
    ctx.strokeStyle = "#7fb399";
    ctx.lineWidth = 1.1;
    const explode = 1.8;
    for (const sl of D.slices) {{
      for (const lp of sl.loops) {{
        if (lp.length < 2) continue;
        ctx.beginPath();
        for (let i = 0; i <= lp.length; i++) {{
          const pt = lp[i % lp.length];
          let x = pt[0] - D.center[0], y = pt[1] - D.center[1], z = pt[2] - D.center[2];
          if (D.axis === "x") x *= explode; else if (D.axis === "y") y *= explode; else z *= explode;
          const p = proj(x, y, z, cy, sy, cp, sp, sc * 0.78, w * 0.5, h * 0.5);
          if (i === 0) ctx.moveTo(p[0], p[1]); else ctx.lineTo(p[0], p[1]);
        }}
        ctx.stroke();
      }}
    }}
  }}
}}
draw();
</script>
</body>
</html>'''
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(html)
