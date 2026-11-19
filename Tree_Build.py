import os
import math
import numpy as np
from gnn_model import FaceClassifier
import networkx as nx
import matplotlib.pyplot as plt
from collections import Counter

import torch
from torch_geometric.data import Data
# OpenCASCADE core modules
from OCP.TDocStd import TDocStd_Document
from OCP.XCAFApp import XCAFApp_Application
from OCP.STEPCAFControl import STEPCAFControl_Reader
from OCP.IFSelect import IFSelect_RetDone
from OCP.StepShape import StepShape_AdvancedFace
from OCP.StepRepr import StepRepr_RepresentationItem
from OCP.XCAFDoc import XCAFDoc_DocumentTool
from OCP.TCollection import TCollection_ExtendedString
from OCP.TDF import TDF_LabelSequence
from OCP.TopExp import TopExp_Explorer, TopExp
from OCP.TopAbs import (
    TopAbs_FACE,
    TopAbs_EDGE,
    TopAbs_FORWARD,
    TopAbs_REVERSED,
    TopAbs_IN,
)
from OCP.TopTools import (
    TopTools_IndexedDataMapOfShapeListOfShape,
    TopTools_IndexedMapOfShape,
)
from OCP.TopoDS import TopoDS
from OCP.TopLoc import TopLoc_Location

# OpenCASCADE geometric property and calculation modules
from OCP.BRep import BRep_Tool
from OCP.BRepGProp import BRepGProp, BRepGProp_Face
from OCP.GProp import GProp_GProps
from OCP.BRepAdaptor import (
    BRepAdaptor_Curve,
    BRepAdaptor_Curve2d,
    BRepAdaptor_Surface,
)
from OCP.BRepClass import BRepClass_FaceClassifier
from OCP.BRepTools import BRepTools
from OCP.GeomAbs import (
    GeomAbs_Plane,
    GeomAbs_Cylinder,
    GeomAbs_Cone,
    GeomAbs_Sphere,
)
from OCP.GeomAPI import GeomAPI_ProjectPointOnSurf
from OCP.gp import gp_Pnt, gp_Vec, gp_Pnt2d
import re

EMPTY_STEP_NAMES = {"", "NONE", "NULL"}
SMOOTH_ANGLE_TOL = 1e-3   # radians; below this an edge is treated as tangent/smooth
UV_CLASSIFY_TOL = 1e-7

CLASS_MAP = {
    "NONE": 0,
    "mtng_surface": 1,
    "mtng_hole": 2,
    "pin_surface": 3,
    "trim_attach": 4,
    "trim_attach_mtng": 5,
    "weld_surface": 6
}


def normalize_surface_label(label):
    label = label.strip()

    # Collapse numbered mounting holes
    label = re.sub(r'^mtng_hole_\d+$', 'mtng_hole', label)

    # Collapse numbered trim attach faces
    label = re.sub(r'^trim_attach_\d+$', 'trim_attach', label)

    # Collapse numbered trim attach mounting faces
    label = re.sub(r'^trim_attach_mtng_\d+$', 'trim_attach_mtng', label)

    # Collapse numbered weld surfaces
    label = re.sub(r'^weld_surface_\d+$', 'weld_surface', label)

    return label
# --------------------------------------------------------------------------
# Helpers: STEP face names
# --------------------------------------------------------------------------
def _clean_step_name(entity):
    """Return the cleaned name of a STEP representation item, or None if the
    entity is not a named representation item."""
    if not isinstance(entity, StepRepr_RepresentationItem):
        return None
    name_handle = entity.Name()
    if name_handle is None:
        return None
    name = name_handle.ToCString().strip()
    return "" if name.upper() in EMPTY_STEP_NAMES else name


def lookup_step_face_name(transfer_reader, face):
    """Ask the STEP transfer reader which STEP entity produced this exact
    B-rep face and return that entity's name.

    Returns "" for a face whose STEP entity is unnamed, and None if the face
    could not be traced back to a STEP entity at all.
    """
    # Try the face as-is, then with its placement stripped (the same TShape
    # maps back to the same STEP entity even if the instance is moved).
    for candidate in (face, face.Located(TopLoc_Location())):
        try:
            entity = transfer_reader.EntityFromShapeResult(candidate, 1)
        except Exception:
            entity = None
        if entity is not None:
            name = _clean_step_name(entity)
            if name is not None:
                return name
    return None


def legacy_step_face_names(step_model):
    """File-order list of AdvancedFace names (only used as a last-resort
    fallback, because file order is not guaranteed to match B-rep order)."""
    names = []
    for index in range(1, step_model.NbEntities() + 1):
        entity = step_model.Value(index)
        if isinstance(entity, StepShape_AdvancedFace):
            name = entity.Name().ToCString().strip()
            names.append("" if name.upper() in EMPTY_STEP_NAMES else name)
    return names


# --------------------------------------------------------------------------
# Helpers: normals that are actually on the face
# --------------------------------------------------------------------------
def _unit_normal(face_prop, u, v):
    """Outward unit normal at (u, v), honoring face orientation, or None if
    the surface is degenerate there (cone apex, sphere pole, ...)."""
    point = gp_Pnt()
    vec = gp_Vec()
    face_prop.Normal(u, v, point, vec)
    magnitude = vec.Magnitude()
    if magnitude < 1e-12:
        return None
    return np.array([vec.X(), vec.Y(), vec.Z()], dtype=np.float64) / magnitude


def _uv_inside_face(face, u, v):
    """True if (u, v) lies inside the trimmed face (not in a hole or outside
    the outer boundary)."""
    classifier = BRepClass_FaceClassifier()
    classifier.Perform(face, gp_Pnt2d(u, v), UV_CLASSIFY_TOL)
    return classifier.State() == TopAbs_IN


def _candidate_uvs(face, centroid):
    """Yield (u, v) candidates, best guess first: the projected face centroid,
    then progressively finer grids over the *trimmed* UV bounds, nearest the
    middle first."""
    u0, u1, v0, v1 = BRepTools.UVBounds_s(face)

    try:
        projector = GeomAPI_ProjectPointOnSurf(centroid, BRep_Tool.Surface_s(face))
        if projector.NbPoints() > 0:
            u, v = projector.LowerDistanceParameters()
            yield u, v
    except Exception:
        pass

    du = (u1 - u0) or 1.0
    dv = (v1 - v0) or 1.0
    uc, vc = 0.5 * (u0 + u1), 0.5 * (v0 + v1)
    for n in (1, 5, 11, 25):
        points = [
            (u0 + (i + 0.5) * du / n, v0 + (j + 0.5) * dv / n)
            for i in range(n)
            for j in range(n)
        ]
        points.sort(key=lambda p: ((p[0] - uc) / du) ** 2 + ((p[1] - vc) / dv) ** 2)
        for u, v in points:
            yield u, v


def representative_face_normal(face, face_prop, centroid):
    """Unit normal at a point verified to lie inside the face, or None."""
    for u, v in _candidate_uvs(face, centroid):
        if not _uv_inside_face(face, u, v):
            continue
        normal = _unit_normal(face_prop, u, v)
        if normal is not None:
            return normal
    return None


# --------------------------------------------------------------------------
# Helpers: edge-based dihedral angle and convexity
# --------------------------------------------------------------------------
def _edge_direction_sign_in_face(face, edge):
    """+1 / -1 if the edge is traversed forward / reversed in the oriented
    face boundary (outer wire runs counter-clockwise about the outward
    normal), or None if it can't be determined."""
    explorer = TopExp_Explorer(face, TopAbs_EDGE)
    while explorer.More():
        candidate = explorer.Current()
        if candidate.IsSame(edge):
            orientation = candidate.Orientation()
            if orientation == TopAbs_FORWARD:
                return 1.0
            if orientation == TopAbs_REVERSED:
                return -1.0
        explorer.Next()
    return None


def _normal_on_edge(edge, face, face_prop, parameter):
    """Outward unit normal of `face` at the point of `edge` at `parameter`,
    evaluated through the edge's pcurve on that face."""
    try:
        pcurve = BRepAdaptor_Curve2d(edge, face)
        uv = pcurve.Value(parameter)
        return _unit_normal(face_prop, uv.X(), uv.Y())
    except Exception:
        return None


def edge_pair_attributes(edge, face_a, prop_a, face_b, prop_b):
    """Dihedral angle and convexity of the edge between two faces, using the
    face normals *at the edge* (not at an arbitrary face interior point).

    dihedral_angle : unsigned angle between the outward normals, [0, pi].
                     0 = tangent/smooth, larger = sharper.
    convexity_score: t . (n_a x n_b), with t the edge tangent oriented along
                     face A's boundary. Positive = convex, negative = concave.
                     The value is symmetric in A/B.
    """
    curve = BRepAdaptor_Curve(edge)
    parameter = 0.5 * (curve.FirstParameter() + curve.LastParameter())
    point = gp_Pnt()
    tangent_vec = gp_Vec()
    curve.D1(parameter, point, tangent_vec)

    n_a = _normal_on_edge(edge, face_a, prop_a, parameter)
    n_b = _normal_on_edge(edge, face_b, prop_b, parameter)
    if n_a is None or n_b is None:
        return float("nan"), "unknown", float("nan")

    cross = np.cross(n_a, n_b)
    dihedral_angle = float(math.atan2(np.linalg.norm(cross), float(np.dot(n_a, n_b))))

    if dihedral_angle < SMOOTH_ANGLE_TOL:
        return dihedral_angle, "smooth", 0.0

    tangent_length = math.sqrt(tangent_vec.SquareMagnitude())
    sign = _edge_direction_sign_in_face(face_a, edge)
    if tangent_length <= 1e-12 or sign is None:
        return dihedral_angle, "unknown", float("nan")

    tangent = sign * np.array(
        [tangent_vec.X(), tangent_vec.Y(), tangent_vec.Z()], dtype=np.float64
    ) / tangent_length
    score = float(np.dot(tangent, cross))
    convexity = "convex" if score > 0 else "concave"
    return dihedral_angle, convexity, score


# --------------------------------------------------------------------------
# Main graph builder
# --------------------------------------------------------------------------
def build_face_adjacency_graph(step_file_path):
    """
    Reads a STEP file, extracts custom face names, calculates
    14 geometric properties per face (including global centroid distance and normal vectors),
    and outputs a NetworkX graph.
    """
    FAG = nx.Graph()

    # 1. Initialize the OpenCASCADE XDE metadata document
    app = XCAFApp_Application.GetApplication_s()
    doc = TDocStd_Document(TCollection_ExtendedString("MDTV-XCAF"))
    app.NewDocument(TCollection_ExtendedString("MDTV-XCAF"), doc)

    # 2. Configure and read the STEP file
    caf_reader = STEPCAFControl_Reader()
    caf_reader.SetNameMode(True)  # Forces reader to find your custom SOLIDWORKS names

    status = caf_reader.ReadFile(step_file_path)
    if status != IFSelect_RetDone:
        raise RuntimeError(f"Failed to read STEP file: {step_file_path}")
    if not caf_reader.Transfer(doc):
        raise RuntimeError(f"Failed to parse STEP file: {step_file_path}")

    step_reader = caf_reader.Reader()
    step_model = step_reader.StepModel()
    transfer_reader = step_reader.WS().TransferReader()

    # 3. Retrieve the main 3D solid body geometry
    shape_tool = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main())
    free_shapes = TDF_LabelSequence()
    shape_tool.GetFreeShapes(free_shapes)
    if free_shapes.IsEmpty():
        raise ValueError("The STEP file contains no valid solid bodies.")
    main_label = free_shapes.Value(1)
    main_shape = shape_tool.GetShape_s(main_label)

    # ---- STEP 4: CALCULATE GLOBAL PART CENTROID ----
    global_props = GProp_GProps()
    BRepGProp.VolumeProperties_s(main_shape, global_props)
    global_centroid = global_props.CentreOfMass()
    global_center_coords = np.array(
        [global_centroid.X(), global_centroid.Y(), global_centroid.Z()],
        dtype=np.float32,
    )

    # ---- STEP 5: UNIQUE, INDEXED FACES (also gives O(1) face lookup) ----
    face_map = TopTools_IndexedMapOfShape()
    TopExp.MapShapes_s(main_shape, TopAbs_FACE, face_map)
    n_faces = face_map.Extent()
    faces = [None] + [TopoDS.Face_s(face_map.FindKey(i)) for i in range(1, n_faces + 1)]

    # FIX 1: resolve each face's STEP name by tracing the B-rep face back to the
    # STEP entity that produced it, instead of matching by list position.
    resolved_names = [None] + [lookup_step_face_name(transfer_reader, faces[i])
                               for i in range(1, n_faces + 1)]
    n_resolved = sum(1 for n in resolved_names[1:] if n is not None)
    name_lookup_method = "transfer_reader"

    if n_resolved == 0 and n_faces > 0:
        legacy_names = legacy_step_face_names(step_model)
        if len(legacy_names) == n_faces:
            print(
                "WARNING: could not trace B-rep faces back to STEP entities; "
                "falling back to STEP file order. Label alignment is NOT guaranteed."
            )
            resolved_names = [None] + legacy_names
            name_lookup_method = "file_order_fallback"
        else:
            print(
                "WARNING: could not trace B-rep faces back to STEP entities and "
                f"file-order fallback is unusable ({len(legacy_names)} STEP faces "
                f"vs {n_faces} B-rep faces). All faces will be unlabeled."
            )
            name_lookup_method = "unresolved"

    unlabeled_counter = 0
    faces_without_normal = 0
    face_ids = [None] * (n_faces + 1)
    face_props = [None] * (n_faces + 1)   # BRepGProp_Face per face, reused for edge normals

    for face_index in range(1, n_faces + 1):
        current_face = faces[face_index]
        face_name = resolved_names[face_index] or ""
        ######################################################################
        raw_label = face_name
        surface_label = normalize_surface_label(raw_label)
        if surface_label == "":
            surface_label = "NONE"

        y_label = CLASS_MAP[surface_label]
        if face_name:
            final_id = face_name
        else:
            final_id = f"unlabeled_{unlabeled_counter}"
            unlabeled_counter += 1

        base_id = final_id
        duplicate_index = 2
        while FAG.has_node(final_id):
            final_id = f"{base_id}__{duplicate_index}"
            duplicate_index += 1

        face_ids[face_index] = final_id

        # A. Calculate Area and Center of Mass (Centroid)
        props = GProp_GProps()
        BRepGProp.SurfaceProperties_s(current_face, props)
        surface_area = props.Mass()
        centroid = props.CentreOfMass()
        centroid_coords = [centroid.X(), centroid.Y(), centroid.Z()]

        # B. Distance from Global Centroid
        face_center_coords = np.array(centroid_coords, dtype=np.float32)
        distance_from_centroid = float(
            np.linalg.norm(face_center_coords - global_center_coords)
        )

        # C. FIX 2: face normal at a point verified to be inside the trimmed face
        face_props[face_index] = BRepGProp_Face(current_face)
        normal = representative_face_normal(
            current_face, face_props[face_index], centroid
        )
        if normal is None:
            faces_without_normal += 1
            normal_vector = [0.0, 0.0, 0.0]
        else:
            normal_vector = [float(normal[0]), float(normal[1]), float(normal[2])]

        # D. Count bounding edges
        edge_count = 0
        edge_explorer = TopExp_Explorer(current_face, TopAbs_EDGE)
        while edge_explorer.More():
            edge_count += 1
            edge_explorer.Next()

        # E. Find Geometric Surface Type
        surface_type = BRepAdaptor_Surface(current_face).GetType()

        # F. Convert surface type into a clean 5-dimensional One-Hot Vector
        one_hot_type = [0, 0, 0, 0, 0]
        if surface_type == GeomAbs_Plane:      one_hot_type[0] = 1  # Plane
        elif surface_type == GeomAbs_Cylinder: one_hot_type[1] = 1  # Cylinder
        elif surface_type == GeomAbs_Cone:     one_hot_type[2] = 1  # Cone
        elif surface_type == GeomAbs_Sphere:   one_hot_type[3] = 1  # Sphere
        else:                                  one_hot_type[4] = 1  # Torus / B-Spline / Other

        # G. Combine features into a single 14-Dimensional Vector
        # 5 (one-hot) + 1 (area) + 1 (edge count) + 3 (centroid) + 1 (distance) + 3 (normal) = 14 attributes
        feature_vector = (
            one_hot_type
            + [surface_area, edge_count]
            + centroid_coords
            + [distance_from_centroid]
            + normal_vector
        )
        FAG.add_node(
            final_id,
            x=np.array(feature_vector, dtype=np.float32),
            y=y_label,
            surface_label=surface_label,
            raw_label=raw_label
        )
        
        # FAG.add_node(
        #     final_id,
        #     x=np.array(feature_vector, dtype=np.float32),
        #     y=y_label,
        #     step_name=face_name or None,
        # )

    # ---- STEP 6: GENERATE EDGES (FIND ADJACENT FACES VIA SHARED EDGES) ----
    edge_face_map = TopTools_IndexedDataMapOfShapeListOfShape()
    TopExp.MapShapesAndAncestors_s(main_shape, TopAbs_EDGE, TopAbs_FACE, edge_face_map)

    longest_edge_len = {}          # (idx_a, idx_b) -> length of the edge whose attrs we keep
    single_face_edges = 0          # seam edges / open-shell boundary edges
    non_manifold_edges = 0

    for i in range(1, edge_face_map.Extent() + 1):
        edge_shape = TopoDS.Edge_s(edge_face_map.FindKey(i))
        if BRep_Tool.Degenerated_s(edge_shape):
            continue

        # FIX 5: O(1) face identification through the indexed map
        adjacent = sorted({face_map.FindIndex(s) for s in edge_face_map.FindFromIndex(i)})
        adjacent = [idx for idx in adjacent if idx > 0]

        if len(adjacent) < 2:
            single_face_edges += 1
            continue

        # FIX 6: non-manifold edges are no longer dropped; every face pair is
        # connected and flagged.
        is_non_manifold = len(adjacent) > 2
        if is_non_manifold:
            non_manifold_edges += 1

        edge_properties = GProp_GProps()
        BRepGProp.LinearProperties_s(edge_shape, edge_properties)
        shared_edge_length = float(edge_properties.Mass())

        for p in range(len(adjacent)):
            for q in range(p + 1, len(adjacent)):
                idx_a, idx_b = adjacent[p], adjacent[q]
                id_A, id_B = face_ids[idx_a], face_ids[idx_b]

                # FIX 3 + 4: normals evaluated at the edge, convexity from the
                # edge direction as traversed in face A's oriented boundary.
                dihedral_angle, convexity, convexity_score = edge_pair_attributes(
                    edge_shape,
                    faces[idx_a], face_props[idx_a],
                    faces[idx_b], face_props[idx_b],
                )
                if is_non_manifold:
                    convexity, convexity_score = "unknown", float("nan")

                key = (idx_a, idx_b)
                if FAG.has_edge(id_A, id_B):
                    # Two faces can share several edges (e.g. split cylinders):
                    # sum the lengths, keep the angle/convexity of the longest edge.
                    data = FAG[id_A][id_B]
                    data["shared_edge_length"] += shared_edge_length
                    data["shared_edge_count"] += 1
                    if shared_edge_length > longest_edge_len[key]:
                        longest_edge_len[key] = shared_edge_length
                        data["dihedral_angle"] = dihedral_angle
                        data["convexity"] = convexity
                        data["convexity_score"] = convexity_score
                    data["non_manifold"] = data["non_manifold"] or is_non_manifold
                else:
                    longest_edge_len[key] = shared_edge_length
                    FAG.add_edge(
                        id_A,
                        id_B,
                        shared_edge_length=shared_edge_length,
                        shared_edge_count=1,
                        dihedral_angle=dihedral_angle,
                        convexity=convexity,
                        convexity_score=convexity_score,
                        non_manifold=is_non_manifold,
                    )

    FAG.graph["name_lookup_method"] = name_lookup_method
    FAG.graph["faces_without_normal"] = faces_without_normal
    FAG.graph["single_face_edges"] = single_face_edges
    FAG.graph["non_manifold_edges"] = non_manifold_edges
    return FAG


def visualize_graph(graph, output_path="FAG_visualization.png", layout="spatial"):
    """Save and display the face graph.

    layout="spatial": nodes are drawn at their face centroids in three
        projections (XY, XZ, YZ), so you can see where labeled faces actually
        sit on the part. Only labeled faces get text labels.
    layout="spring": connectivity-only layout (closeness does NOT mean the
        faces are close on the part). All nodes are labeled.
    """
    labeled = [n for n in graph.nodes
        if graph.nodes[n]["y"] != 0]

    unlabeled = [n for n in graph.nodes
        if graph.nodes[n]["y"] == 0]

    if layout == "spring":
        views = [("Spring layout (connectivity only)",
                  nx.spring_layout(graph, seed=42, k=0.25, iterations=100))]
        label_nodes = list(graph.nodes)
        spatial = False
    else:
        centroids = {n: graph.nodes[n]["x"][7:10] for n in graph.nodes}
        views = []
        for title, a, b in (("XY", 0, 1), ("XZ", 0, 2), ("YZ", 1, 2)):
            views.append((
                f"{title} projection of face centroids",
                {n: (float(c[a]), float(c[b])) for n, c in centroids.items()},
            ))
        label_nodes = labeled
        spatial = True

    fig, axes = plt.subplots(
        1, len(views), figsize=(9 * len(views) if spatial else 16, 9 if spatial else 12),
        squeeze=False,
    )
    for ax, (title, positions) in zip(axes[0], views):
        nx.draw_networkx_edges(
            graph, positions, ax=ax, edge_color="lightgray", width=0.5, alpha=0.6
        )
        nx.draw_networkx_nodes(
            graph, positions, ax=ax, nodelist=unlabeled,
            node_color="steelblue", node_size=20, alpha=0.7,
        )
        nx.draw_networkx_nodes(
            graph, positions, ax=ax, nodelist=labeled,
            node_color="tomato", node_size=45, alpha=0.95,
        )
        nx.draw_networkx_labels(
            graph, positions, ax=ax,
            labels={
                n: graph.nodes[n]["surface_label"]
                for n in label_nodes
            },
            font_size=5, font_color="black", clip_on=False,
        )
        ax.set_title(title)
        if spatial:
            ax.set_aspect("equal", adjustable="datalim")
        ax.axis("off")

    fig.suptitle(
        f"Face Adjacency Graph "
        f"({graph.number_of_nodes()} nodes, {graph.number_of_edges()} edges, "
        f"{len(labeled)} labeled)"
    )
    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.show()

def graph_to_pyg(graph):
    """
    Convert a NetworkX Face Adjacency Graph into a
    PyTorch Geometric Data object.
    """

    # Map node IDs (strings) -> integers
    node_to_idx = {
        node: idx
        for idx, node in enumerate(graph.nodes())
    }

    # -------------------------
    # Node features
    # -------------------------
    x = torch.tensor(
        [graph.nodes[n]["x"] for n in graph.nodes()],
        dtype=torch.float,
    )

    # -------------------------
    # Node labels
    # -------------------------
    y = torch.tensor(
        [graph.nodes[n]["y"] for n in graph.nodes()],
        dtype=torch.long,
    )

    # -------------------------
    # Edge connectivity
    # -------------------------
    edge_index = []

    # -------------------------
    # Edge features
    # -------------------------
    edge_attr = []

    for u, v, data in graph.edges(data=True):

        convexity_score = data["convexity_score"]

        if np.isnan(convexity_score):
            convexity_score = 0.0

        features = [
            data["shared_edge_length"],
            data["shared_edge_count"],
            data["dihedral_angle"],
            convexity_score,
            float(data["non_manifold"]),
        ]

        # PyG expects directed edges
        edge_index.append([
            node_to_idx[u],
            node_to_idx[v],
        ])

        edge_index.append([
            node_to_idx[v],
            node_to_idx[u],
        ])

        edge_attr.append(features)
        edge_attr.append(features)

    edge_index = torch.tensor(
        edge_index,
        dtype=torch.long,
    ).t().contiguous()

    edge_attr = torch.tensor(
        edge_attr,
        dtype=torch.float,
    )

    return Data(
        x=x,
        edge_index=edge_index,
        edge_attr=edge_attr,
        y=y,
    )
# --- Execution Test ---
if __name__ == "__main__":
    step_folder = "/Users/aryasabeti/Git-Repos/CAD_Step_GCN_Project/STEP_Files"
    graph_folder = "/Users/aryasabeti/Git-Repos/CAD_Step_GCN_Project/GRAPH_Files"

    os.makedirs(graph_folder, exist_ok=True)

    for filename in os.listdir(step_folder):

        if not filename.lower().endswith((".step", ".stp")):
            continue

        step_file = os.path.join(step_folder, filename)

        if os.path.exists(step_file):
            graph = build_face_adjacency_graph(step_file)
            # Build a PyTorch Geometric Data object from the NetworkX graph
            data = graph_to_pyg(graph)
            
            output_file = os.path.join(
                graph_folder,
                os.path.splitext(filename)[0] + ".pt"
            )

            torch.save(data, output_file)

            print(f"Saved: {output_file}")
            data = torch.load(
            "/Users/aryasabeti/Git-Repos/CAD_Step_GCN_Project/GRAPH_Files/Part1_0.pt",
            weights_only=False
)

            print(data)
            continue

            model = FaceClassifier()

            model = FaceClassifier()

            optimizer = torch.optim.Adam(
                model.parameters(),
                lr=0.001
            )

            criterion = torch.nn.CrossEntropyLoss()

            for epoch in range(200):

                model.train()

                optimizer.zero_grad()

                out = model(data)

                loss = criterion(
                    out,
                    data.y
                )

                loss.backward()

                optimizer.step()

                if epoch % 20 == 0:

                    pred = out.argmax(dim=1)

                    accuracy = (
                        pred == data.y
                    ).float().mean()

                    print(
                        f"Epoch {epoch:03d} | "
                        f"Loss: {loss:.4f} | "
                        f"Accuracy: {accuracy:.4f}"
                    )
            pred = model(data).argmax(dim=1)
            print(torch.unique(pred, return_counts=True))

            pred = model(data).argmax(dim=1)

            wrong = (pred != data.y).nonzero(as_tuple=True)[0]

            print("Wrong nodes:", wrong)

            for idx in wrong:
                print(
                    f"Node {idx.item()}: "
                    f"true={data.y[idx].item()}, "
                    f"pred={pred[idx].item()}"
                )

            print("\nPyTorch Geometric Data Object")
            print(torch.isnan(data.edge_attr).sum())
            print(data)
            print(data.x.dtype)
            print(data.edge_attr.dtype)
            print(data.y.dtype)
            print("\nx shape:", data.x.shape)
            print("edge_index shape:", data.edge_index.shape)
            print("edge_attr shape:", data.edge_attr.shape)
            print("y shape:", data.y.shape)
            print("\nClass distribution:")
            counts = Counter(
                d["surface_label"]
                for _, d in graph.nodes(data=True)
            )
        
            for label, count in sorted(counts.items()):
                print(f"{label}: {count}")
            print("Success! Graph created.")
            print(f"Total Nodes: {graph.number_of_nodes()}")
            print(f"Total Edges: {graph.number_of_edges()}")
            print(f"Name lookup method: {graph.graph['name_lookup_method']}")
            print(
                f"Labeled faces: "
                f"{sum(1 for _, d in graph.nodes(data=True) if d['y'] != 0)}"
            )
            print(f"Faces without a usable normal: {graph.graph['faces_without_normal']}")
            print(f"Single-face (seam/boundary) edges skipped: {graph.graph['single_face_edges']}")
            print(f"Non-manifold edges: {graph.graph['non_manifold_edges']}")

            counts = {}
            for _, _, d in graph.edges(data=True):
                counts[d["convexity"]] = counts.get(d["convexity"], 0) + 1
            print(f"Edge convexity counts: {counts}")

            sample_node = list(graph.nodes())[0]
            node_data = graph.nodes[sample_node]
            x_vec = node_data["x"]

            feature_names = [
                "surface_is_plane",
                "surface_is_cylinder",
                "surface_is_cone",
                "surface_is_sphere",
                "surface_is_other",
                "surface_area",
                "edge_count",
                "centroid_x",
                "centroid_y",
                "centroid_z",
                "distance_from_global_centroid",
                "normal_x",
                "normal_y",
                "normal_z",
            ]

            print(f"\nSample Node ID: {sample_node}")
            print(f" -> Label (y): {node_data['y']}")
            print(" -> Features:")
            print(Counter(
                d["y"]
                for _, d in graph.nodes(data=True)
            ))
            for name, value in zip(feature_names, x_vec):
                print(f"    {name}: {value}")

            visualize_graph(graph)
            print("Graph visualization saved to FAG_visualization.png")

        else:
            print(f"File not found: {step_file}")