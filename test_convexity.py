"""
Ground-truth test for the normal / dihedral / convexity code in Tree_Build.py.

Builds two simple solids whose answers are known, writes them to STEP, runs
build_face_adjacency_graph on them, and checks the result.

  cube    : 6 faces, 12 edges, all convex, all normals point outward
  L-prism : 8 faces, 18 edges, exactly 1 concave edge (the inner corner),
            17 convex edges

Run from the project folder:
    .venv/bin/python test_convexity.py
"""
import os
import tempfile
import numpy as np
from collections import Counter

from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakePrism
from OCP.BRepBuilderAPI import BRepBuilderAPI_MakePolygon, BRepBuilderAPI_MakeFace
from OCP.STEPControl import STEPControl_Writer, STEPControl_AsIs
from OCP.gp import gp_Pnt, gp_Vec

from Tree_Build_1 import build_face_adjacency_graph


def write_step(shape, path):
    writer = STEPControl_Writer()
    writer.Transfer(shape, STEPControl_AsIs)
    writer.Write(path)


def make_cube():
    return BRepPrimAPI_MakeBox(10.0, 10.0, 10.0).Shape()


def make_l_prism():
    points = [(0, 0), (20, 0), (20, 10), (10, 10), (10, 20), (0, 20)]
    polygon = BRepBuilderAPI_MakePolygon()
    for x, y in points:
        polygon.Add(gp_Pnt(x, y, 0))
    polygon.Close()
    face = BRepBuilderAPI_MakeFace(polygon.Wire()).Face()
    return BRepPrimAPI_MakePrism(face, gp_Vec(0, 0, 5)).Shape()


def check(label, condition, detail=""):
    print(f"  [{'PASS' if condition else 'FAIL'}] {label} {detail}")
    return condition


def main():
    all_ok = True
    with tempfile.TemporaryDirectory() as folder:
        # ---- cube ----
        path = os.path.join(folder, "cube.step")
        write_step(make_cube(), path)
        g = build_face_adjacency_graph(path)
        counts = Counter(d["convexity"] for *_, d in g.edges(data=True))
        print("CUBE")
        all_ok &= check("6 faces, 12 edges", g.number_of_nodes() == 6 and g.number_of_edges() == 12)
        all_ok &= check("all 12 edges convex", counts == {"convex": 12}, str(dict(counts)))
        angles = [d["dihedral_angle"] for *_, d in g.edges(data=True)]
        all_ok &= check("dihedral angles are 90 degrees",
                        np.allclose(angles, np.pi / 2, atol=1e-6), f"(min {min(angles):.4f}, max {max(angles):.4f})")
        centers = np.array([d["x"][7:10] for _, d in g.nodes(data=True)], dtype=float)
        normals = np.array([d["x"][11:14] for _, d in g.nodes(data=True)], dtype=float)
        outward = np.einsum("ij,ij->i", normals, centers - centers.mean(axis=0))
        all_ok &= check("all face normals point outward", bool(np.all(outward > 0)),
                        f"(min dot = {outward.min():.3f})")

        # ---- L-shaped prism ----
        path = os.path.join(folder, "l_prism.step")
        write_step(make_l_prism(), path)
        g = build_face_adjacency_graph(path)
        counts = Counter(d["convexity"] for *_, d in g.edges(data=True))
        print("L-PRISM")
        all_ok &= check("8 faces, 18 edges", g.number_of_nodes() == 8 and g.number_of_edges() == 18)
        all_ok &= check("17 convex, 1 concave", counts == {"convex": 17, "concave": 1}, str(dict(counts)))

    print("\nRESULT:", "all checks passed" if all_ok else "SOME CHECKS FAILED")


if __name__ == "__main__":
    main()
