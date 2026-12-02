"""Automated unit & integration tests for LAMINA CLI."""
from __future__ import annotations

import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from lamina.compare import (
    build_script_mesh,
    compare_solid,
    verify_fusion_brep,
    verify_python_stl_script,
)
from lamina.contour import coalesce_contour_slabs, simplify_job_contours
from lamina.fusion_gen import generate_fusion
from lamina.python_gen import generate_python
from lamina.shapes import get_solid
from lamina.slicer import detect_feature_planes, recommended_opts, slice_implicit_solid, slice_mesh
from lamina.step_loader import load_step
from lamina.test_suite import run_implicit_case
from lamina.types import mesh_bounds, plane_bounds


DIFFUSER_STEP = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "diffuser.step")


class TestLaminaPipeline(unittest.TestCase):
    @unittest.skipUnless(os.path.exists(DIFFUSER_STEP), "diffuser.step not found in workspace")
    def test_diffuser_adaptive_slice_and_compare(self):
        mesh, meta = load_step(DIFFUSER_STEP, linear_deflection=0.05)
        bounds = mesh_bounds(mesh)
        pb = plane_bounds("z", bounds)
        planes = detect_feature_planes(mesh, "z", pb["w0"], pb["w1"])
        # Verify major flat horizontal CAD faces are captured as break planes
        self.assertGreaterEqual(len(planes), 6)
        self.assertTrue(any(abs(p - 136.700) < 0.02 for p in planes))
        self.assertTrue(any(abs(p - 135.039) < 0.02 for p in planes))

        opts = recommended_opts(meta, bounds)
        job_adapt = slice_mesh(
            mesh, meta, layers=opts["layers"], grid=opts["grid"], axis="z", adaptive=True,
        )
        cs_adapt = simplify_job_contours(job_adapt, max_pts=240)
        job_adapt.script_contours = cs_adapt
        slabs_adapt = coalesce_contour_slabs(job_adapt, cs_adapt)

        # Coalescing should merge redundant constant-section slices (e.g. Z=139.2..145.2 vanes)
        self.assertLess(len(slabs_adapt), job_adapt.layers)

        script_mesh = build_script_mesh(job_adapt, exterior_only=True)
        rep = compare_solid(mesh, meta, job_adapt, samples=2000, script_mesh=script_mesh)
        self.assertEqual(rep.verdict, "PASS")
        self.assertEqual(rep.open_contours, 0)
        self.assertGreater(rep.iou, 0.99)
        self.assertLess(rep.volume_error, 0.008)
        self.assertLess(rep.p95_mm, 0.14)
        self.assertLess(rep.rev_p95_mm, 0.14)

    def test_multi_axis_x_y_z(self):
        solid = get_solid("torus")
        for axis in ("x", "y", "z"):
            with self.subTest(axis=axis):
                job = slice_implicit_solid(
                    solid.implicit_fn, solid.bounds, solid.meta,
                    layers=36, grid=72, axis=axis,
                )
                self.assertEqual(job.axis, axis)
                self.assertTrue(all(sl.w_bot is not None and sl.w_top is not None for sl in job.slices))
                fscript, _ = generate_fusion(solid.meta, job)
                self.assertIn(f'AXIS = "{axis}"', fscript)

                with tempfile.TemporaryDirectory() as tmp:
                    py_path = os.path.join(tmp, f"torus_{axis}.py")
                    stl_path = os.path.join(tmp, f"torus_{axis}.stl")
                    pscript, _, _ = generate_python(solid.meta, job)
                    with open(py_path, "w", encoding="utf-8") as f:
                        f.write(pscript)
                    import subprocess
                    subprocess.run([sys.executable, py_path, "--volume"], capture_output=True, text=True, check=True)
                    subprocess.run([sys.executable, py_path, "--stl", stl_path], capture_output=True, text=True, check=True)
                    self.assertTrue(os.path.exists(stl_path))
                    self.assertGreater(os.path.getsize(stl_path), 1000)

    @unittest.skipUnless(os.path.exists(DIFFUSER_STEP), "diffuser.step not found in workspace")
    def test_generated_scripts_execution_and_brep(self):
        mesh, meta = load_step(DIFFUSER_STEP, linear_deflection=0.05)
        bounds = mesh_bounds(mesh)
        opts = recommended_opts(meta, bounds)
        job = slice_mesh(
            mesh, meta, layers=opts["layers"], grid=opts["grid"], axis="z", adaptive=True,
        )

        with tempfile.TemporaryDirectory() as tmp:
            py_path = os.path.join(tmp, "LAMINA_diffuser_Reconstruct.py")
            stl_path = os.path.join(tmp, "diffuser_rebuild.stl")
            fus_path = os.path.join(tmp, "LAMINA_diffuser_Fusion.py")

            fscript, _ = generate_fusion(meta, job)
            with open(fus_path, "w", encoding="utf-8") as f:
                f.write(fscript)
            pscript, _, _ = generate_python(meta, job)
            with open(py_path, "w", encoding="utf-8") as f:
                f.write(pscript)

            stl_res = verify_python_stl_script(py_path, mesh, stl_path)
            self.assertGreater(stl_res["stl_triangles"], 1000)
            self.assertLess(stl_res["fwd_p95_mm"], 0.14)
            self.assertLess(stl_res["rev_p95_mm"], 0.14)

            brep_res = verify_fusion_brep(fus_path, mesh, orig_volume=meta.exact_volume)
            self.assertTrue(brep_res["ok"])
            self.assertTrue(brep_res["brep_valid"])
            self.assertEqual(brep_res["invalid_slabs"], 0)
            self.assertEqual(brep_res["failed_faces"], 0)
            self.assertLess(brep_res["volume_error"], 0.008)

    def test_complicated_implicit_shapes(self):
        for sid in ("gyroid", "cathedral", "mandala", "gear"):
            with self.subTest(solid_id=sid):
                solid = get_solid(sid)
                res = run_implicit_case(solid)
                self.assertEqual(res.verdict, "PASS", f"{sid} verdict={res.verdict}: {res.note}")
                self.assertEqual(res.open_contours, 0)
                self.assertTrue(res.topology_ok)


if __name__ == "__main__":
    unittest.main()
