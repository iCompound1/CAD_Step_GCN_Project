import sys
from Tree_Build_1 import build_face_adjacency_graph

# Usage: python print_face_values.py [step_file] [face_name ...]
step_path = sys.argv[1] if len(sys.argv) > 1 else "STEP_Files/Part1_0.step"
names = sys.argv[2:] or ["mtng_surface", "mtng_hole_5", "weld_surface_1"]

g = build_face_adjacency_graph(step_path)
types = ["plane", "cylinder", "cone", "sphere", "other"]

for name in names:
    if name not in g:
        print(f"{name}: not found in graph")
        continue
    x = g.nodes[name]["x"]
    print(
        f"{name}: type={types[int(x[:5].argmax())]}  area={x[5]:.4f}  "
        f"centroid=({x[7]:.4f}, {x[8]:.4f}, {x[9]:.4f})"
    )
