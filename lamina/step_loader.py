"""LAMINA CAD/Mesh loader — STEP/IGES/BREP via CadQuery/OCP plus STL/OBJ fallback."""
from __future__ import annotations

import os
import numpy as np
import cadquery as cq
from OCP.BRep import BRep_Tool
from OCP.BRepGProp import BRepGProp
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.GProp import GProp_GProps
from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_REVERSED
from OCP.TopExp import TopExp_Explorer
from OCP.TopLoc import TopLoc_Location
from OCP.TopoDS import TopoDS

from lamina.types import MeshData, SolidMeta, mesh_bounds, mesh_volume, shortest_axis


def estimate_min_feature(shape) -> float:
    """Estimate minimum meaningful feature size by sampling B-rep edge lengths."""
    explorer = TopExp_Explorer(shape, TopAbs_EDGE)
    lengths: list[float] = []

    while explorer.More():
        edge = TopoDS.Edge_s(explorer.Current())
        cq_edge = cq.Edge(edge)
        length = float(cq_edge.Length())
        if length > 1e-4:
            lengths.append(length)
        explorer.Next()

    if not lengths:
        return 1.0

    macro = [l for l in lengths if l >= 0.05]
    sample = macro if len(macro) >= 5 else lengths
    return float(np.percentile(sample, 10))


def tessellate_shape(
    shape,
    linear_deflection: float = 0.05,
    angular_deflection: float = 0.25,
) -> MeshData:
    """Tessellate an OCP TopoDS_Shape into high-precision float64 MeshData."""
    BRepMesh_IncrementalMesh(shape, linear_deflection, False, angular_deflection, True)

    explorer = TopExp_Explorer(shape, TopAbs_FACE)
    all_vertices: list[np.ndarray] = []
    all_indices: list[np.ndarray] = []
    vertex_offset = 0

    while explorer.More():
        face = TopoDS.Face_s(explorer.Current())
        location = TopLoc_Location()
        triangulation = BRep_Tool.Triangulation_s(face, location)

        if triangulation is not None:
            n_nodes = triangulation.NbNodes()
            is_id = location.IsIdentity()
            trsf = location.Transformation() if not is_id else None

            verts = np.empty((n_nodes, 3), dtype=np.float64)
            for i in range(1, n_nodes + 1):
                p = triangulation.Node(i)
                if trsf is not None:
                    p.Transform(trsf)
                verts[i - 1, 0] = p.X()
                verts[i - 1, 1] = p.Y()
                verts[i - 1, 2] = p.Z()

            all_vertices.append(verts.ravel())

            n_triangles = triangulation.NbTriangles()
            tris = np.empty((n_triangles, 3), dtype=np.uint32)
            is_reversed = (face.Orientation() == TopAbs_REVERSED)

            for i in range(1, n_triangles + 1):
                n1, n2, n3 = triangulation.Triangle(i).Get()
                if is_reversed:
                    tris[i - 1, 0] = n3 - 1 + vertex_offset
                    tris[i - 1, 1] = n2 - 1 + vertex_offset
                    tris[i - 1, 2] = n1 - 1 + vertex_offset
                else:
                    tris[i - 1, 0] = n1 - 1 + vertex_offset
                    tris[i - 1, 1] = n2 - 1 + vertex_offset
                    tris[i - 1, 2] = n3 - 1 + vertex_offset

            all_indices.append(tris.ravel())
            vertex_offset += n_nodes

        explorer.Next()

    if not all_vertices:
        return MeshData(np.array([], dtype=np.float64), np.array([], dtype=np.uint32))

    return MeshData(np.concatenate(all_vertices), np.concatenate(all_indices))


def _load_mesh_file(path: str, name: str) -> tuple[MeshData, SolidMeta]:
    """Load STL/OBJ/PLY mesh file using trimesh."""
    import trimesh

    loaded = trimesh.load(path, force='mesh')
    if isinstance(loaded, trimesh.Scene):
        loaded = loaded.to_geometry()
    positions = np.asarray(loaded.vertices, dtype=np.float64).ravel()
    indices = np.asarray(loaded.faces, dtype=np.uint32).ravel()
    mesh = MeshData(positions=positions, indices=indices)
    bounds = mesh_bounds(mesh)
    longest = max(
        bounds.max[0] - bounds.min[0],
        bounds.max[1] - bounds.min[1],
        bounds.max[2] - bounds.min[2],
        1e-6,
    )
    meta = SolidMeta(
        id=name,
        name=name,
        blurb="Imported from mesh file.",
        units="mm",
        axis=shortest_axis(bounds),
        min_feature=max(longest / 60.0, 0.5),
        kind="cad",
        exact_volume=mesh_volume(mesh),
        exact_area=float(loaded.area) if hasattr(loaded, 'area') else None,
    )
    return mesh, meta


def load_step(
    path: str,
    linear_deflection: float = 0.05,
    angular_deflection: float = 0.25,
) -> tuple[MeshData, SolidMeta]:
    """Import a STEP/IGES/BREP (or STL/OBJ) file and return high-precision MeshData & metadata."""
    ext = os.path.splitext(path)[1].lower()
    raw_name = os.path.splitext(os.path.basename(path))[0]
    clean_id = "".join(c if c.isalnum() or c == "_" else "_" for c in raw_name).strip("_") or "model"

    if ext in (".stl", ".obj", ".ply"):
        return _load_mesh_file(path, clean_id)

    if ext in (".step", ".stp"):
        assembly = cq.importers.importStep(path)
    elif ext in (".igs", ".iges"):
        from OCP.IGESControl import IGESControl_Reader
        reader = IGESControl_Reader()
        status = reader.ReadFile(path)
        if status != 1:
            raise RuntimeError(f"Failed to read IGES file: {path}")
        reader.TransferRoots()
        shape = reader.OneShape()
        assembly = cq.Workplane("XY").newObject([cq.Shape(shape)])
    elif ext in (".brep", ".brp"):
        shape = cq.Shape.importBrep(path)
        assembly = cq.Workplane("XY").newObject([shape])
    else:
        assembly = cq.importers.importStep(path)

    if isinstance(assembly, cq.Workplane):
        vals = assembly.vals()
        if len(vals) == 1:
            shape = vals[0].wrapped
        else:
            shape = cq.Compound.makeCompound(vals).wrapped
    else:
        shape = assembly.toCompound().wrapped

    mesh = tessellate_shape(shape, linear_deflection, angular_deflection)
    bounds = mesh_bounds(mesh)
    axis = shortest_axis(bounds)
    min_feat = estimate_min_feature(shape)

    vprops = GProp_GProps()
    BRepGProp.VolumeProperties_s(shape, vprops)
    exact_vol = float(abs(vprops.Mass()))

    sprops = GProp_GProps()
    BRepGProp.SurfaceProperties_s(shape, sprops)
    exact_area = float(abs(sprops.Mass()))

    meta = SolidMeta(
        id=clean_id,
        name=raw_name,
        blurb=f"Imported from {ext.lstrip('.').upper() or 'STEP'} CAD B-Rep.",
        units="mm",
        axis=axis,
        min_feature=min_feat,
        kind="cad",
        exact_volume=exact_vol if exact_vol > 1e-9 else None,
        exact_area=exact_area if exact_area > 1e-9 else None,
    )
    return mesh, meta
