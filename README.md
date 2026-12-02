<div align="center">

# LAMINA

### Slice any 3D CAD model into 2D laminae. Generate runnable Autodesk Fusion 360 & Python STL code. Prove every micron.

[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI Studio](https://img.shields.io/badge/Web_Studio-FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)](#30-second-quick-start)
[![Autodesk Fusion 360](https://img.shields.io/badge/CAD_Output-Fusion_360-0696D7?style=for-the-badge&logo=autodesk&logoColor=white)](#run-in-autodesk-fusion-360)
[![OpenCASCADE](https://img.shields.io/badge/B--Rep_Kernel-OpenCASCADE-34D399?style=for-the-badge)](#how-it-works)
[![License: MIT](https://img.shields.io/badge/License-MIT-d4a259?style=for-the-badge)](./LICENSE)

**One drop turns raw `.step`, `.iges`, `.brep`, `.stl`, or `.obj` geometry into closed 2D slice profiles, Fusion 360 reconstruction scripts, zero-dependency Python STL builders, and bidirectional Actual-vs-Script 3D heatmaps.**

</div>

---

## Why LAMINA?

Most slicers stop at G-code toolpaths, leaving meshes uneditable and volume accuracy unchecked. **LAMINA** bridges calculus, computational geometry, and parametric CAD automation in one self-hosted studio + CLI:

- **Feature-Aligned Adaptive Slicing** — Detects horizontal planar B-Rep faces so cuts snap directly to steps, hubs, and shoulders instead of straddling flat surfaces.
- **Prismatic Slab Coalescing** — Merges consecutive identical cross-sections on vertical walls and vanes to eliminate redundant extrusions without losing dimensional accuracy.
- **Simulation-of-Simplicity (`float64`) Plane Cuts** — Guarantees `0` open loops and proper outer/hole winding parity even when a slice grazes horizontal faces or vertices.
- **Zero-Trust Verification** — Compares **Actual CAD vs. Script-Created Model** bidirectionally (`fwd_p95`, `rev_p95`, `3D IoU`, Cavalieri volume error) and simulates Fusion 360 slabs via OpenCASCADE B-Rep validation.

---

## How It Works

```mermaid
flowchart LR
    A["Drop 3D Model (.STEP / .IGES / .BREP / .STL / .OBJ)"] --> B["Feature-Plane Detection & float64 SoS Slicing"]
    B --> C["Closed 2D Contours & Prismatic Slab Coalescing"]
    C --> D["LAMINA_*_Fusion.py (Autodesk Fusion 360)"]
    C --> E["LAMINA_*_Reconstruct.py (Stdlib Python STL)"]
    C --> F["LAMINA_*_Mid.svg (2D Profile Sheet)"]
    D --> G["Bidirectional 3D Compare, Deviation Heatmap & Web Viewer"]
    E --> G
```

---

## Practical Use Cases

| Use Case | How LAMINA Helps |
| :--- | :--- |
| **Mesh-to-CAD Reverse Engineering** | Turn stubborn `.stl`/`.obj` scans or neutral B-Reps into editable Fusion 360 sketches and solid extrusions with inner holes preserved via scanline interior sampling. |
| **Laminated 2D-to-3D Fabrication** | Export closed 2D contours and `.svg` cross-sections ready for stacked laser cutting, waterjet profiling, or CNC sheet fabrication. |
| **Cavalieri Volume & Feature QA** | Integrate numerical volume across adaptive slices (or up to billions of voxels via `atomize`), verify Nyquist feature capture, and inspect deviation heatmaps before fabrication. |
| **Portable Code Generation** | Emit both a Fusion 360 script and a standalone Python 3.9+ STL reconstruction script with verified watertight output. |

### Best Fit & Honest Trade-Offs
- **Best fit:** Stepped mechanical parts, diffusers, housings, brackets, cellular lattices, and raw triangle meshes needing scripted 2D profile reconstruction or laminated blueprints.
- **Trade-off:** If you already have a clean `.step` file with smooth organic NURBS surfaces and simply want to view/edit it in Fusion 360, opening the `.step` directly preserves smooth splines without 2D layer stair-stepping.

---

## 30-Second Quick Start

### 1. Drag & Drop Web Studio (Recommended)
```powershell
git clone https://github.com/reptoz007/lamina-cad.git
cd lamina-cad
pip install -r requirements.txt
python lamina_cli.py web
```
Open **http://127.0.0.1:8000** in your browser and drop any supported CAD or mesh file.

### 2. Full CLI Power
```powershell
# Inspect CAD dimensions, triangle count & recommended slicing grid
python lamina_cli.py info path\to\model.step

# Slice, generate Fusion 360 + Python STL scripts, compare & render visuals
python lamina_cli.py slice path\to\model.step --output .\lamina_output

# Full pipeline + execute generated Python STL + simulate Fusion 360 B-Rep solids
python lamina_cli.py verify path\to\model.step --output .\lamina_output

# Force uniform slice spacing instead of adaptive feature-plane alignment
python lamina_cli.py verify path\to\model.step --uniform --output .\lamina_output

# Streaming N^3 Cavalieri census (e.g. 400^3 = 64M pieces, 1000^3 = 1B pieces)
python lamina_cli.py atomize path\to\model.step --res 400

# Benchmark against 15 complicated implicit & high-genus surfaces
python lamina_cli.py test complicated
```

---

## Generated Outputs

Every run outputs a complete verification and code bundle:

| Artifact | Purpose |
| :--- | :--- |
| `LAMINA_<id>_Fusion.py` | Ready-to-run Autodesk Fusion 360 script (supports X/Y/Z axes, Z-up or Y-up, nested holes, and parametric or `DIRECT_MODELING` mode). |
| `LAMINA_<id>_Reconstruct.py` | Self-contained Python 3.9+ STL generator (`--stl`, `--voxel`, `--ascii`, `--svg`, `--volume`). |
| `LAMINA_<id>_Compare.png` | 4-panel shaded Z-buffer comparison (Actual CAD, Script Model, Surface Deviation Heatmap, Mid-Slice Contour Overlay). |
| `LAMINA_<id>_Viewer.html` | Offline interactive 3D comparison viewer with orbit/zoom and layer toggles. |
| `LAMINA_<id>_Mid.svg` | Crisp vector 2D cross-section of the richest slice. |

### Run in Autodesk Fusion 360
1. Open **Autodesk Fusion 360** → **Utilities → Add-Ins → Scripts and Add-Ins** (`Shift+S`).
2. Under **My Scripts**, click **`+` → Create** (Python) and paste `LAMINA_<id>_Fusion.py` (or use the **Copy Fusion 360 Script** button in the Web Studio).
3. Save and click **Run** to rebuild the solid geometry.

---

## Automated Tests

```powershell
python -m unittest discover -s tests -v
```

---

<div align="center">

If **LAMINA** saves you time on mesh-to-CAD reverse engineering, slicing QA, or laminated fabrication, consider giving the repo a **Star** ⭐!

</div>
