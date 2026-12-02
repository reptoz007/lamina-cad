"""LAMINA Fusion 360 script generator.

Generates a Python script that runs directly inside Autodesk Fusion 360's
Scripts and Add-Ins section. Fixes:
  1. Uses exact sketch.modelToSketchSpace / sketchToModelSpace + plane.normal
     sign so X, Y, and Z slicing work cleanly regardless of Z-up or Y-up Fusion settings.
  2. Chains SketchLine endpoints via SketchPoint (no tolerance gaps).
  3. Tests each Profile using a scanline interior point extracted from its own
     profileLoops (eliminates the radially symmetric ring centroid hole-fill bug).
  4. Uses centered slice planes with clamped non-overshooting 1.5% Join overlap,
     plus DirectDesignType speed mode and multi-body combine cleanup.
"""
from __future__ import annotations

import json
from lamina.types import Axis, SolidMeta, SliceJob
from lamina.contour import simplify_job_contours, coalesce_contour_slabs


def _py_num(n: float, digits: int = 6) -> str:
    if not (n == n):
        return "0.0"
    return f"{n:.{digits}f}"


def _axis_plane(axis: Axis) -> str:
    if axis == 'x':
        return "comp.yZConstructionPlane"
    if axis == 'y':
        return "comp.xZConstructionPlane"
    return "comp.xYConstructionPlane"


def fusion_filename(solid_id: str) -> str:
    return f"LAMINA_{solid_id}_Fusion.py"


def generate_fusion(meta: SolidMeta, job: SliceJob) -> tuple[str, str]:
    """Generate Fusion 360 Python script. Returns (full_script, preview_snippet)."""
    units = meta.units or job.units or 'mm'
    to_mm = 1.0 if units == 'mm' else 10.0
    contours = simplify_job_contours(job, max_pts=240)
    job.script_contours = contours
    slabs = coalesce_contour_slabs(job, contours)

    dw_mm = job.dw * to_mm
    w_top_mm = (slabs[-1][1] * to_mm) if slabs else (
        (job.slices[-1].w_top if job.slices[-1].w_top is not None else job.slices[-1].w + 0.5 * job.dw) * to_mm
        if job.slices else 0.0
    )

    slices_py: list[str] = []
    for idx_pos, (wb, wt, cs) in enumerate(slabs):
        w_start_mm = wb * to_mm
        w_end_mm = wt * to_mm
        nom_h_mm = max(1e-5, w_end_mm - w_start_mm)
        is_last = (idx_pos == len(slabs) - 1)
        next_adjacent = (not is_last) and (abs(slabs[idx_pos + 1][0] * to_mm - w_end_mm) <= max(0.005, dw_mm * 0.02))
        if next_adjacent:
            overlap = min(nom_h_mm * 0.015, 0.02)
            h_mm = min(nom_h_mm + overlap, max(nom_h_mm, w_top_mm - w_start_mm))
        else:
            h_mm = nom_h_mm
        loops_str = []
        for c in cs:
            pts_str = ", ".join(
                f"({_py_num(p.u * to_mm, 4)}, {_py_num(p.v * to_mm, 4)})"
                for p in c.points
            )
            loops_str.append(f"      [{pts_str}]")
        loops_joined = ",\n".join(loops_str)
        slices_py.append(
            f'    {{\n      "w": {_py_num(w_start_mm, 5)},\n'
            f'      "nom_h": {_py_num(nom_h_mm, 5)},\n'
            f'      "h": {_py_num(h_mm, 5)},\n'
            f'      "loops": [\n{loops_joined}\n      ],\n    }}'
        )

    plane = _axis_plane(job.axis)
    direct_default = "True" if len(slices_py) > 30 else "False"

    header = "\n".join([
        "#Author-LAMINA",
        f"#Description-Rebuild {meta.name} from 2D laminae (Cavalieri / Riemann cut)",
        "#! python3",
        "#",
        "# Fusion 360 — Utilities -> Add-Ins -> Scripts and Add-Ins -> My Scripts -> +",
        "# Create a new script, paste this entire file, Save, then Run.",
        "# Each lamina is sketched at its exact slice plane, validated via profile",
        "# interior scanlines (preserving concentric holes and vanes), extruded, and joined.",
        "# API lengths are centimetres; source coordinates below are millimetres.",
        "",
        "import adsk.core, adsk.fusion, traceback",
        "",
        f"NAME = {json.dumps(meta.name)}",
        f"SOLID_ID = {json.dumps(meta.id)}",
        f"AXIS = {json.dumps(job.axis)}",
        f"DW_MM = {_py_num(dw_mm, 6)}",
        f"LAYERS = {job.layers}",
        f"GRID = {job.grid}",
        f"SOURCE_UNITS = {json.dumps(units)}",
        f"N_LAMINAE = {len(slices_py)}",
        f"DIRECT_MODELING = {direct_default}  # Set False to keep full parametric timeline",
        "",
        "SLICES = [",
        ",\n".join(slices_py),
        "]",
        "",
    ])

    body = f'''
def _app():
    app = adsk.core.Application.get()
    ui = app.userInterface
    return app, ui


def _design(app):
    product = app.activeProduct
    design = adsk.fusion.Design.cast(product)
    if design is None:
        app.documents.add(adsk.core.DocumentTypes.FusionDesignDocumentType)
        design = adsk.fusion.Design.cast(app.activeProduct)
    try:
        design.designType = (
            adsk.fusion.DesignTypes.DirectDesignType
            if DIRECT_MODELING
            else adsk.fusion.DesignTypes.ParametricDesignType
        )
    except Exception:
        pass
    try:
        um = design.fusionUnitsManager
        um.distanceDisplayUnits = adsk.fusion.DistanceUnits.MillimeterDistanceUnits
    except Exception:
        pass
    return design


def _world_cm(u_mm, v_mm, w_mm):
    if AXIS == "x":
        return adsk.core.Point3D.create(w_mm / 10.0, u_mm / 10.0, v_mm / 10.0)
    if AXIS == "y":
        return adsk.core.Point3D.create(u_mm / 10.0, w_mm / 10.0, v_mm / 10.0)
    return adsk.core.Point3D.create(u_mm / 10.0, v_mm / 10.0, w_mm / 10.0)


def _model_to_uv_mm(pt3d):
    if AXIS == "x":
        return pt3d.y * 10.0, pt3d.z * 10.0
    if AXIS == "y":
        return pt3d.x * 10.0, pt3d.z * 10.0
    return pt3d.x * 10.0, pt3d.y * 10.0


def _draw_loop(sketch, loop, w_mm):
    if len(loop) < 3:
        return 0
    raw_pts = []
    for p in loop:
        sp = sketch.modelToSketchSpace(_world_cm(p[0], p[1], w_mm))
        sp = adsk.core.Point3D.create(sp.x, sp.y, 0.0)
        if not raw_pts or raw_pts[-1].distanceTo(sp) >= 0.002:
            raw_pts.append(sp)
    while len(raw_pts) >= 3 and raw_pts[-1].distanceTo(raw_pts[0]) < 0.002:
        raw_pts.pop()
    if len(raw_pts) < 3:
        return 0

    lines = sketch.sketchCurves.sketchLines
    try:
        first_ln = lines.addByTwoPoints(raw_pts[0], raw_pts[1])
    except Exception:
        return 0
    first_sp = first_ln.startSketchPoint
    prev_sp = first_ln.endSketchPoint
    drawn = 1
    for i in range(2, len(raw_pts)):
        try:
            ln = lines.addByTwoPoints(prev_sp, raw_pts[i])
            prev_sp = ln.endSketchPoint
            drawn += 1
        except Exception:
            continue
    try:
        if prev_sp.geometry.distanceTo(first_sp.geometry) >= 0.0005:
            lines.addByTwoPoints(prev_sp, first_sp)
            drawn += 1
    except Exception:
        pass
    return drawn


def _even_odd(x, y, loops):
    inside = False
    for loop in loops:
        n = len(loop)
        j = n - 1
        for i in range(n):
            xi, yi = loop[i]
            xj, yj = loop[j]
            if (yi > y) != (yj > y):
                den = (yj - yi) if (yj - yi) != 0 else 1e-18
                if x < (xj - xi) * (y - yi) / den + xi:
                    inside = not inside
            j = i
    return inside


def _profile_interior_sketch_pt(prof):
    """Find a 2D point in sketch space guaranteed strictly inside this Profile (never inside a hole)."""
    segs = []
    ys = set()
    try:
        for ploop in prof.profileLoops:
            for curve in ploop.profileCurves:
                geom = curve.geometry
                sp = None
                ep = None
                if hasattr(geom, "startPoint") and hasattr(geom, "endPoint"):
                    sp, ep = geom.startPoint, geom.endPoint
                elif curve.sketchEntity and hasattr(curve.sketchEntity, "startSketchPoint"):
                    sp = curve.sketchEntity.startSketchPoint.geometry
                    ep = curve.sketchEntity.endSketchPoint.geometry
                else:
                    ok, spt, ept = curve.evaluator.getEndPoints()
                    if ok:
                        sp, ep = spt, ept
                if sp is not None and ep is not None:
                    segs.append((sp.x, sp.y, ep.x, ep.y))
                    ys.add(round(sp.y, 7))
                    ys.add(round(ep.y, 7))
    except Exception:
        segs = []

    if len(segs) >= 3 and len(ys) >= 2:
        y_sorted = sorted(ys)
        # Try widest y intervals nearest the middle first to avoid vertex grazing
        intervals = [(y_sorted[k + 1] - y_sorted[k], 0.5 * (y_sorted[k] + y_sorted[k + 1])) for k in range(len(y_sorted) - 1)]
        intervals.sort(reverse=True)
        for gap, y_scan in intervals[:8]:
            if gap <= 1e-8:
                continue
            xs = []
            for x0, y0, x1, y1 in segs:
                if (y0 <= y_scan < y1) or (y1 <= y_scan < y0):
                    t = (y_scan - y0) / (y1 - y0)
                    xs.append(x0 + t * (x1 - x0))
            if len(xs) >= 2 and (len(xs) & 1) == 0:
                xs.sort()
                # Midpoint of first solid span inside this profile
                x_mid = 0.5 * (xs[0] + xs[1])
                if xs[1] - xs[0] > 1e-7:
                    return adsk.core.Point3D.create(x_mid, y_scan, 0.0)

    props = prof.areaProperties(adsk.fusion.CalculationAccuracy.LowCalculationAccuracy)
    c = props.centroid
    return adsk.core.Point3D.create(c.x, c.y, 0.0)


def _merge_remaining_bodies(comp):
    """Attempt to combine any separate overlapping solid bodies into one."""
    bodies = comp.bRepBodies
    if bodies.count <= 1:
        return
    combines = comp.features.combineFeatures
    merged = True
    while merged and bodies.count > 1:
        merged = False
        target = bodies.item(0)
        for idx in range(1, bodies.count):
            tool = bodies.item(idx)
            coll = adsk.core.ObjectCollection.create()
            coll.add(tool)
            try:
                cin = combines.createInput(target, coll)
                cin.operation = adsk.fusion.FeatureOperations.JoinFeatureOperation
                cin.isKeepToolBodies = False
                combines.add(cin)
                merged = True
                break
            except Exception:
                continue


def run(context):
    ui = None
    progress = None
    app = None
    orig_cmd_stack = True
    try:
        app, ui = _app()
        try:
            orig_cmd_stack = ui.isCommandExecutionStackEnabled
            ui.isCommandExecutionStackEnabled = False
        except Exception:
            pass
        design = _design(app)
        root = design.rootComponent
        occ = root.occurrences.addNewComponent(adsk.core.Matrix3D.create())
        comp = occ.component
        comp.name = "LAMINA_" + SOLID_ID

        sketches = comp.sketches
        planes = comp.constructionPlanes
        extrudes = comp.features.extrudeFeatures
        base = {plane}

        axis_vec = (
            adsk.core.Vector3D.create(1, 0, 0) if AXIS == "x"
            else adsk.core.Vector3D.create(0, 1, 0) if AXIS == "y"
            else adsk.core.Vector3D.create(0, 0, 1)
        )
        offset_sign = 1.0 if base.geometry.normal.dotProduct(axis_vec) >= 0 else -1.0

        first = True
        built = 0
        skipped = 0
        progress = ui.createProgressDialog()
        progress.isCancelButtonShown = False
        progress.show("LAMINA", "Rebuilding from 2D laminae...", 0, max(1, len(SLICES)), 0)

        for i, sl in enumerate(SLICES):
            progress.progressValue = i
            adsk.doEvents()
            loops = sl["loops"]
            if not loops:
                skipped += 1
                continue
            off_cm = offset_sign * (sl["w"] / 10.0)
            if abs(off_cm) < 1e-7:
                pl = base
            else:
                pin = planes.createInput()
                pin.setByOffset(base, adsk.core.ValueInput.createByReal(off_cm))
                pl = planes.add(pin)
                pl.name = "cut_%03d" % i
            sk = sketches.add(pl)
            sk.name = "lamina_%03d" % i
            try:
                sk.isComputeDeferred = True
            except Exception:
                pass
            drawn = 0
            for loop in loops:
                drawn += _draw_loop(sk, loop, sl["w"])
            try:
                sk.isComputeDeferred = False
            except Exception:
                pass
            if drawn == 0 or sk.profiles.count == 0:
                skipped += 1
                continue

            coll = adsk.core.ObjectCollection.create()
            for pi in range(sk.profiles.count):
                prof = sk.profiles.item(pi)
                try:
                    sk_pt = _profile_interior_sketch_pt(prof)
                    m_pt = sk.sketchToModelSpace(sk_pt)
                    mx, my = _model_to_uv_mm(m_pt)
                except Exception:
                    continue
                if _even_odd(mx, my, loops):
                    coll.add(prof)

            if coll.count == 0 and len(loops) == 1 and sk.profiles.count == 1:
                coll.add(sk.profiles.item(0))
            if coll.count == 0:
                skipped += 1
                continue

            h_cm = offset_sign * (sl["h"] / 10.0)
            op = (
                adsk.fusion.FeatureOperations.NewBodyFeatureOperation
                if first
                else adsk.fusion.FeatureOperations.JoinFeatureOperation
            )
            ein = extrudes.createInput(coll, op)
            ein.setDistanceExtent(False, adsk.core.ValueInput.createByReal(h_cm))
            try:
                ein.isSolid = True
            except Exception:
                pass
            try:
                extrudes.add(ein)
                first = False
                built += 1
            except Exception:
                ein2 = extrudes.createInput(coll, adsk.fusion.FeatureOperations.NewBodyFeatureOperation)
                ein2.setDistanceExtent(False, adsk.core.ValueInput.createByReal(h_cm))
                try:
                    ein2.isSolid = True
                except Exception:
                    pass
                try:
                    extrudes.add(ein2)
                    first = False
                    built += 1
                except Exception:
                    skipped += 1

        _merge_remaining_bodies(comp)

        if progress:
            progress.hide()
        try:
            app.activeViewport.fit()
        except Exception:
            pass
        ui.messageBox(
            "LAMINA rebuilt '%s'\\n%d laminae extruded, %d skipped\\n%d solid body(ies)  axis=%s  dz=%.4f mm\\n\\nBodies live in component LAMINA_%s."
            % (NAME, built, skipped, comp.bRepBodies.count, AXIS, DW_MM, SOLID_ID)
        )
    except Exception:
        if progress:
            try:
                progress.hide()
            except Exception:
                pass
        if ui:
            ui.messageBox("LAMINA failed:\\n{{}}".format(traceback.format_exc()))
    finally:
        if ui:
            try:
                ui.isCommandExecutionStackEnabled = orig_cmd_stack
            except Exception:
                pass


def stop(context):
    pass
'''.strip()

    full = f"{header}\n{body}\n"

    preview_lines = header.split("\n")[:28] + [
        "    { ... },  # first lamina",
        f"    # ... {max(0, len(slices_py) - 1)} more slices ...",
        "]",
        "",
        "# run(context)  ->  sketches + extrude + join in Fusion 360",
        f"# {len(slices_py)} laminae  ·  {meta.name}",
    ]
    preview = "\n".join(preview_lines)

    return full, preview
