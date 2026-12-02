"""End-to-end API & security tests for LAMINA drag-and-drop web server."""
from __future__ import annotations

import os
import shutil
import sys
import time
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fastapi.testclient import TestClient  # noqa: E402
import lamina_web  # noqa: E402


def _make_box_ascii_stl(lx: float = 20.0, ly: float = 14.0, lz: float = 8.0) -> bytes:
    """Return a clean watertight axis-aligned rectangular prism as ASCII STL bytes."""
    x0, x1 = -0.5 * lx, 0.5 * lx
    y0, y1 = -0.5 * ly, 0.5 * ly
    z0, z1 = 0.0, lz
    v = [
        (x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0),
        (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1),
    ]
    tris = [
        ((0, 0, -1), (0, 2, 1)), ((0, 0, -1), (0, 3, 2)),
        ((0, 0, 1),  (4, 5, 6)), ((0, 0, 1),  (4, 6, 7)),
        ((0, -1, 0), (0, 1, 5)), ((0, -1, 0), (0, 5, 4)),
        ((0, 1, 0),  (2, 3, 7)), ((0, 1, 0),  (2, 7, 6)),
        ((-1, 0, 0), (0, 4, 7)), ((-1, 0, 0), (0, 7, 3)),
        ((1, 0, 0),  (1, 2, 6)), ((1, 0, 0),  (1, 6, 5)),
    ]
    lines = ["solid box"]
    for n, (ia, ib, ic) in tris:
        lines.append(f"  facet normal {n[0]} {n[1]} {n[2]}")
        lines.append("    outer loop")
        for idx in (ia, ib, ic):
            px, py, pz = v[idx]
            lines.append(f"      vertex {px:.4f} {py:.4f} {pz:.4f}")
        lines.append("    endloop")
        lines.append("  endfacet")
    lines.append("endsolid box")
    return ("\n".join(lines) + "\n").encode("utf-8")


class TestLaminaWeb(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(lamina_web.app)

    def test_index_and_health(self):
        r_idx = self.client.get("/")
        self.assertEqual(r_idx.status_code, 200)
        self.assertIn("text/html", r_idx.headers.get("content-type", ""))
        self.assertIn("LAMINA", r_idx.text)
        self.assertIn("Use Cases", r_idx.text)
        self.assertNotIn("Try Sample", r_idx.text)
        self.assertNotIn("diffuser.step", r_idx.text)

        r_hp = self.client.get("/api/health")
        self.assertEqual(r_hp.status_code, 200)
        hp = r_hp.json()
        self.assertEqual(hp["status"], "ok")
        self.assertNotIn("has_sample", hp)

    def test_invalid_extension_and_path_traversal(self):
        r_bad = self.client.post(
            "/api/jobs",
            files={"file": ("notes.txt", b"hello world", "text/plain")},
        )
        self.assertEqual(r_bad.status_code, 400)

        r_sample = self.client.post("/api/jobs/sample")
        self.assertIn(r_sample.status_code, (404, 405))

        r_trav1 = self.client.get("/api/jobs/fake1234/files/..%2Fsecret")
        self.assertIn(r_trav1.status_code, (400, 404))

        r_trav2 = self.client.get("/api/jobs/fake1234/files/..%5Csecret")
        self.assertIn(r_trav2.status_code, (400, 404))

    def test_upload_stl_end_to_end(self):
        stl_bytes = _make_box_ascii_stl(20.0, 14.0, 8.0)
        r_start = self.client.post(
            "/api/jobs",
            files={"file": ("prism_test.stl", stl_bytes, "application/sla")},
            data={"axis": "z", "layers": "12", "grid": "48", "verify": "true"},
        )
        self.assertEqual(r_start.status_code, 200, r_start.text)
        job_id = r_start.json()["job_id"]
        self.addCleanup(lambda: shutil.rmtree(lamina_web.JOBS_DIR / job_id, ignore_errors=True))

        deadline = time.time() + 120.0
        job_state = None
        while time.time() < deadline:
            r_poll = self.client.get(f"/api/jobs/{job_id}")
            self.assertEqual(r_poll.status_code, 200)
            job_state = r_poll.json()
            if job_state["status"] in ("done", "error"):
                break
            time.sleep(0.35)

        self.assertIsNotNone(job_state)
        self.assertEqual(job_state["status"], "done", f"Job failed: {job_state.get('error')}")
        res = job_state["result"]
        self.assertEqual(res["compare"]["verdict"], "PASS")
        self.assertEqual(res["compare"]["open_contours"], 0)
        self.assertTrue(res["verify"]["fusion_brep"]["brep_valid"])

        for key in ("compare_png", "viewer_html", "fusion_py", "python_py", "mid_svg", "stl"):
            url = res["files"][key]
            r_file = self.client.get(url)
            self.assertEqual(r_file.status_code, 200, f"Failed fetching {key} at {url}")
            self.assertGreater(len(r_file.content), 100, f"Empty file for {key}")


if __name__ == "__main__":
    unittest.main()
