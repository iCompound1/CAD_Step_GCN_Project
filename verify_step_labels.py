"""
Independent cross-check for Tree_Build.py.

Reads the STEP text directly (no OpenCASCADE) and rebuilds, from the file's own
topology:
  * every ADVANCED_FACE with its name and surface type
  * face-to-face adjacency (two faces are adjacent if they share an EDGE_CURVE)

Then, if OCP is importable, builds the graph with Tree_Build.py and compares:
  * node and edge counts
  * for every named face: (surface type, degree) in the STEP vs. in the graph

Usage:
    python verify_step_labels.py path/to/part.step
"""
import re
import sys
from collections import defaultdict

SURFACE_TYPES = {
    "PLANE": "plane",
    "CYLINDRICAL_SURFACE": "cylinder",
    "CONICAL_SURFACE": "cone",
    "SPHERICAL_SURFACE": "sphere",
}
ONE_HOT_ORDER = ["plane", "cylinder", "cone", "sphere", "other"]
EMPTY_NAMES = {"", "NONE", "NULL"}


def read_entities(path):
    """Return {id: (TYPE, argument_string)} for every simple entity."""
    with open(path, "r", errors="replace") as handle:
        text = handle.read()
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    data_start = text.find("DATA;")
    if data_start >= 0:
        text = text[data_start + 5:]
    entities = {}
    for statement in text.split(";"):
        statement = statement.strip()
        match = re.match(r"^#(\d+)\s*=\s*([A-Za-z_0-9]+)\s*\((.*)\)\s*$", statement, re.S)
        if match:
            entities[int(match.group(1))] = (match.group(2).upper(), match.group(3))
    return entities


def refs(argument_string):
    return [int(n) for n in re.findall(r"#(\d+)", argument_string)]


def first_string(argument_string):
    match = re.match(r"\s*'((?:[^']|'')*)'", argument_string)
    if not match:
        return ""
    name = match.group(1).replace("''", "'").strip()
    return "" if name.upper() in EMPTY_NAMES else name


def parse_step_topology(path):
    entities = read_entities(path)

    faces = []   # dicts: id, name, surface, edges(set of EDGE_CURVE ids)
    for entity_id, (etype, args) in entities.items():
        if etype != "ADVANCED_FACE":
            continue
        name = first_string(args)
        all_refs = refs(args)
        # args: ('name', (bound, bound, ...), surface, .T.)
        surface_id = all_refs[-1]
        bound_ids = all_refs[:-1]

        edge_curves = set()
        for bound_id in bound_ids:
            btype, bargs = entities.get(bound_id, ("", ""))
            if btype not in ("FACE_BOUND", "FACE_OUTER_BOUND"):
                continue
            loop_id = refs(bargs)[0]
            ltype, largs = entities.get(loop_id, ("", ""))
            if ltype != "EDGE_LOOP":
                continue
            for oriented_id in refs(largs):
                otype, oargs = entities.get(oriented_id, ("", ""))
                if otype == "ORIENTED_EDGE":
                    edge_curves.add(refs(oargs)[0])

        surface_type = SURFACE_TYPES.get(entities.get(surface_id, ("", ""))[0], "other")
        faces.append(
            {"id": entity_id, "name": name, "surface": surface_type, "edges": edge_curves}
        )

    faces.sort(key=lambda f: f["id"])
    edge_to_faces = defaultdict(set)
    for index, face in enumerate(faces):
        for edge_id in face["edges"]:
            edge_to_faces[edge_id].add(index)

    adjacency = defaultdict(set)
    for owners in edge_to_faces.values():
        owners = sorted(owners)
        for i in range(len(owners)):
            for j in range(i + 1, len(owners)):
                adjacency[owners[i]].add(owners[j])
                adjacency[owners[j]].add(owners[i])
    return faces, adjacency


def print_step_report(faces, adjacency):
    n_edges = sum(len(v) for v in adjacency.values()) // 2
    named = [f for f in faces if f["name"]]
    print(f"STEP file: {len(faces)} faces, {len(named)} named, {n_edges} adjacent face pairs")
    counts = defaultdict(int)
    for face in faces:
        counts[face["surface"]] += 1
    print("Surface types:", dict(counts))
    print("\nNamed faces (name | surface | degree | neighbors)")
    for index, face in enumerate(faces):
        if not face["name"]:
            continue
        named_neighbors, unnamed_by_type = [], defaultdict(int)
        for n in sorted(adjacency[index]):
            neighbor = faces[n]
            if neighbor["name"]:
                named_neighbors.append(f"{neighbor['name']}({neighbor['surface']})")
            else:
                unnamed_by_type[neighbor["surface"]] += 1
        print(
            f"  {face['name']:<22} {face['surface']:<9} deg={len(adjacency[index]):<3} "
            f"named: {', '.join(named_neighbors) or '-'} | unnamed: {dict(unnamed_by_type) or '-'}"
        )


def compare_with_graph(faces, adjacency, graph):
    print("\n=== Comparison with Tree_Build graph ===")
    step_edges = sum(len(v) for v in adjacency.values()) // 2
    print(f"nodes: STEP={len(faces)}  graph={graph.number_of_nodes()}")
    print(f"edges: STEP={step_edges}  graph={graph.number_of_edges()}")
    print(f"name lookup method: {graph.graph.get('name_lookup_method')}")

    step_by_name = defaultdict(list)
    for index, face in enumerate(faces):
        if face["name"]:
            step_by_name[face["name"]].append((face["surface"], len(adjacency[index])))

    graph_by_name = defaultdict(list)
    for node, data in graph.nodes(data=True):
        if data.get("step_name"):
            surface = ONE_HOT_ORDER[int(data["x"][:5].argmax())]
            graph_by_name[data["step_name"]].append((surface, graph.degree(node)))

    mismatches = 0
    for name in sorted(set(step_by_name) | set(graph_by_name)):
        step_side = sorted(step_by_name.get(name, []))
        graph_side = sorted(graph_by_name.get(name, []))
        if step_side != graph_side:
            mismatches += 1
            print(f"  MISMATCH {name}: STEP={step_side}  graph={graph_side}")
    if mismatches == 0:
        print("All named faces agree on (surface type, degree).")
    else:
        print(f"{mismatches} name(s) disagree -> labels are probably attached to the wrong faces.")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: python verify_step_labels.py part.step")
    step_path = sys.argv[1]
    step_faces, step_adjacency = parse_step_topology(step_path)
    print_step_report(step_faces, step_adjacency)

    try:
        from Tree_Build_1 import build_face_adjacency_graph
    except Exception as error:   # OCP not installed / Tree_Build not importable
        print(f"\n(Skipping graph comparison: {error})")
    else:
        compare_with_graph(step_faces, step_adjacency, build_face_adjacency_graph(step_path))
