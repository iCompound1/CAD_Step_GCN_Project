import sys
import numpy as np
from collections import Counter
from Tree_Build_1 import build_face_adjacency_graph

step_path = sys.argv[1] if len(sys.argv) > 1 else "STEP_Files/Part1_0.step"
g = build_face_adjacency_graph(step_path)
X = np.stack([d["x"] for _, d in g.nodes(data=True)])

print("features per node:", X.shape[1])                       # expect 14
print("non-finite values:", int((~np.isfinite(X)).sum()))     # expect 0
print("labeled faces:", sum(d["y"] for _, d in g.nodes(data=True)))  # expect 19
print("graph stats:", g.graph)
print("edge convexity:", Counter(d["convexity"] for *_, d in g.edges(data=True)))
for n in ["mtng_surface", "trim_attach_mtng_1", "trim_attach_mtng_2", "weld_surface_1", "weld_surface_2"]:
    print(n, "degree:", g.degree(n))                           # expect 27, 8, 8, 4, 4
