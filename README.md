# LAMINA — 3D→2D→3D CAD Decomposition Studio & CLI

LAMINA slices 3D CAD solids (`.step`, `.iges`, `.brep`) and triangle meshes (`.stl`, `.obj`) into 2D cross-section laminae using Cavalieri / Riemann integration, emits standalone **Autodesk Fusion 360** and **Python STL** reconstruction scripts, and runs bidirectional surface + volume verification with visual comparison renders.

## Practical Use Cases

- **Mesh-to-CAD Reverse Engineering**: Convert dense `.stl` / `.obj` meshes or neutral `.step` models into editable Fusion 360 sketches and solid extrusions with nested holes preserved (`scanline` profile selection).
- **Laminated 2D-to-3D Fabrication**: Export closed 2D slice loops and `.svg` profiles suitable for stacked laser cutting, waterjet profiling, or CNC sheet fabrication.
- **Cavalieri Volume & Feature QA**: Compute accurate numerical volumes, inspect Nyquist feature resolution, and visualize surface deviation heatmaps (`fwd_p95`, `rev_p95`, `3D IoU`) before fabrication.
- **Portable Code Generation**: Produce self-contained Python 3.9+ STL generators (`LAMINA_*_Reconstruct.py`) alongside Fusion 360 scripts (`LAMINA_*_Fusion.py`) verified against OpenCASCADE B-Rep solids.

### Best Fit & Honest Trade-Offs
- **Best fit**: Stepped mechanical parts, diffusers, housings, cellular lattices, and raw triangle meshes needing scripted 2D profile reconstruction or laminated sheet blueprints.
- **Trade-off**: If you already have a clean `.step` file with smooth organic NURBS curves and only want it in Fusion 360, opening the `.step` directly preserves smooth surfaces without 2D layer stair-stepping.

## Quick Start — Drag & Drop Web UI

```powershell
pip install -r requirements.txt
python lamina_cli.py web
```

Open **http://127.0.0.1:8000** in your browser and drop any `.step`, `.stp`, `.iges`, `.igs`, `.brep`, `.stl`, or `.obj` model.

## CLI Usage

```powershell
# Inspect geometry dimensions & recommended slicing settings
python lamina_cli.py info path\to\model.step

# Slice, generate Fusion 360 + Python STL scripts, compare & render visuals
python lamina_cli.py slice path\to\model.step --output .\lamina_output

# Full pipeline + execute generated Python STL script + simulate Fusion 360 B-Rep
python lamina_cli.py verify path\to\model.step --output .\lamina_output

# Disable adaptive feature-plane alignment and force uniform slice spacing
python lamina_cli.py verify path\to\model.step --uniform --output .\lamina_output

# Streaming N^3 Cavalieri piece census (up to 1000^3 = 1B pieces)
python lamina_cli.py atomize path\to\model.step --res 400

# Run the 15-shape complicated implicit surface + CAD benchmark suite
python lamina_cli.py test complicated
```

## Running the Generated Scripts

1. **Autodesk Fusion 360 (`LAMINA_<id>_Fusion.py`)**:
   - Open Fusion 360 → **Utilities → Add-Ins → Scripts and Add-Ins** (`Shift+S`).
   - Under **My Scripts**, click **`+` → Create** (Python), paste the generated script, **Save**, and click **Run**.
2. **Standalone Python STL (`LAMINA_<id>_Reconstruct.py`)**:
   ```powershell
   python .\lamina_output\LAMINA_model_Reconstruct.py --stl rebuild.stl
   python .\lamina_output\LAMINA_model_Reconstruct.py --volume
   python .\lamina_output\LAMINA_model_Reconstruct.py --svg slice.svg
   ```

## Automated Tests

```powershell
python -m unittest discover -s tests -v
```
