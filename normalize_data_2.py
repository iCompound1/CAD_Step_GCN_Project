#!/usr/bin/env python3

import random
from pathlib import Path

import torch

# ============================================================
# Paths
# ============================================================

GRAPH_FOLDER = Path(
    "/Users/aryasabeti/Git-Repos/CAD_Step_GCN_Project/GRAPH_Files"
)

TRAIN_FOLDER = Path(
    "/Users/aryasabeti/Git-Repos/CAD_Step_GCN_Project/TRAIN_GRAPH_Files"
)

TEST_FOLDER = Path(
    "/Users/aryasabeti/Git-Repos/CAD_Step_GCN_Project/TEST_GRAPH_Files"
)

TRAIN_FOLDER.mkdir(parents=True, exist_ok=True)
TEST_FOLDER.mkdir(parents=True, exist_ok=True)

# ============================================================
# Reproducible split
# ============================================================
#RANDOM_SEED = 42
RANDOM_SEED = 123
random.seed(RANDOM_SEED)

# ============================================================
# Feature columns
# ============================================================

# x features
NODE_LOG_COLS = [5]

NODE_NORM_COLS = [
    5,   # surface_area
    6,   # edge_count
    7,   # centroid_x
    8,   # centroid_y
    9,   # centroid_z
    10,  # distance_from_global_centroid
]

# edge_attr features
EDGE_LOG_COLS = [0]

EDGE_NORM_COLS = [
    0,   # shared_edge_length
    1,   # shared_edge_count
    2,   # dihedral_angle
]

# ============================================================
# Collect graph files
# ============================================================

graph_files = sorted(GRAPH_FOLDER.glob("*.pt"))

if len(graph_files) == 0:
    raise RuntimeError("No .pt files found.")

random.shuffle(graph_files)

split_idx = int(0.7 * len(graph_files))

train_files = graph_files[:split_idx]
test_files = graph_files[split_idx:]

print(f"Train graphs: {len(train_files)}")
print(f"Test graphs : {len(test_files)}")

# ============================================================
# Compute statistics from TRAINING SET ONLY
# ============================================================

node_parts = []
edge_parts = []

for file_path in train_files:

    data = torch.load(
        file_path,
        weights_only=False
    )

    # -------------------------
    # Node features
    # -------------------------

    x = data.x.clone().double()

    x[:, NODE_LOG_COLS] = torch.log1p(
        torch.clamp(
            x[:, NODE_LOG_COLS],
            min=0
        )
    )

    node_parts.append(
        x[:, NODE_NORM_COLS]
    )

    # -------------------------
    # Edge features
    # -------------------------

    edge_attr = data.edge_attr.clone().double()

    edge_attr[:, EDGE_LOG_COLS] = torch.log1p(
        torch.clamp(
            edge_attr[:, EDGE_LOG_COLS],
            min=0
        )
    )

    edge_parts.append(
        edge_attr[:, EDGE_NORM_COLS]
    )

# ============================================================
# Dataset statistics
# ============================================================

all_nodes = torch.cat(
    node_parts,
    dim=0
)

node_mean = all_nodes.mean(dim=0)
node_std = all_nodes.std(dim=0)

node_std[node_std == 0] = 1.0

all_edges = torch.cat(
    edge_parts,
    dim=0
)

edge_mean = all_edges.mean(dim=0)
edge_std = all_edges.std(dim=0)

edge_std[edge_std == 0] = 1.0

print("\nTraining statistics:")
print("Node mean:", node_mean)
print("Node std :", node_std)

print("Edge mean:", edge_mean)
print("Edge std :", edge_std)

# ============================================================
# Normalization function
# ============================================================

def normalize_graph(data):

    x = data.x.clone().double()

    x[:, NODE_LOG_COLS] = torch.log1p(
        torch.clamp(
            x[:, NODE_LOG_COLS],
            min=0
        )
    )

    x[:, NODE_NORM_COLS] = (
        x[:, NODE_NORM_COLS]
        - node_mean
    ) / node_std

    data.x = x.float()

    edge_attr = data.edge_attr.clone().double()

    edge_attr[:, EDGE_LOG_COLS] = torch.log1p(
        torch.clamp(
            edge_attr[:, EDGE_LOG_COLS],
            min=0
        )
    )

    edge_attr[:, EDGE_NORM_COLS] = (
        edge_attr[:, EDGE_NORM_COLS]
        - edge_mean
    ) / edge_std

    data.edge_attr = edge_attr.float()

    return data

# ============================================================
# Save normalized TRAIN graphs
# ============================================================

print("\nNormalizing training graphs...")

for file_path in train_files:

    data = torch.load(
        file_path,
        weights_only=False
    )

    data = normalize_graph(data)

    output_file = TRAIN_FOLDER / file_path.name

    torch.save(
        data,
        output_file
    )

# ============================================================
# Save normalized TEST graphs
# ============================================================

print("Normalizing test graphs...")

for file_path in test_files:

    data = torch.load(
        file_path,
        weights_only=False
    )

    data = normalize_graph(data)

    output_file = TEST_FOLDER / file_path.name

    torch.save(
        data,
        output_file
    )

# ============================================================
# Save split for reproducibility
# ============================================================

with open(TRAIN_FOLDER / "train_files.txt", "w") as f:
    for file_path in train_files:
        f.write(file_path.name + "\n")

with open(TEST_FOLDER / "test_files.txt", "w") as f:
    for file_path in test_files:
        f.write(file_path.name + "\n")

print("\nDone.")