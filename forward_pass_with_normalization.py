#!/usr/bin/env python3
"""Normalize raw input graphs using raw training statistics and run inference."""
from types import SimpleNamespace
from pathlib import Path
import torch
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt
from APPendix1_gnn_model import FaceClassifier

# ============================================================
# EDIT YOUR PATHS HERE
# ============================================================
TRAIN_FOLDER = Path("/Users/aryasabeti/Git-Repos/CAD_Step_GCN_Project/TRAIN_GRAPH_Files")
INPUT_FOLDER = Path("/Users/aryasabeti/Git-Repos/CAD_Step_GCN_Project/VALIDATE_GRAPH_Files")
OUTPUT_FOLDER = Path("/Users/aryasabeti/Git-Repos/CAD_Step_GCN_Project/OUTPUT_GRAPH_Files")
MODEL_PATH = Path("/Users/aryasabeti/Git-Repos/CAD_Step_GCN_Project/face_classifier.pt")
PLOT_CONFUSION = True

NODE_LOG_COLS = [5]
NODE_NORM_COLS = [5, 6, 7, 8, 9, 10]
EDGE_LOG_COLS = [0]
EDGE_NORM_COLS = [0, 1, 2]
CLASS_NAMES = ["NONE", "mtng_hole", "mtng_surface", "pin_surface", "trim_attach", "trim_attach_mtng", "weld_surface"]

def load_graph(path):
    return torch.load(path, map_location="cpu", weights_only=False)

def transformed_features(data):
    x = data.x.clone().double()
    edge = data.edge_attr.clone().double()
    x[:, NODE_LOG_COLS] = torch.log1p(torch.clamp(x[:, NODE_LOG_COLS], min=0))
    edge[:, EDGE_LOG_COLS] = torch.log1p(torch.clamp(edge[:, EDGE_LOG_COLS], min=0))
    return x, edge

def training_statistics(train_folder):
    files = sorted(train_folder.glob("*.pt"))
    if not files:
        raise ValueError(f"No training .pt graphs found in {train_folder}")
    nodes, edges = [], []
    for path in files:
        x, edge = transformed_features(load_graph(path))
        nodes.append(x[:, NODE_NORM_COLS])
        if edge.shape[0]:
            edges.append(edge[:, EDGE_NORM_COLS])
    if not edges:
        raise ValueError("Training graphs contain no edges")
    all_nodes = torch.cat(nodes, dim=0)
    all_edges = torch.cat(edges, dim=0)
    node_mean, node_std = all_nodes.mean(0), all_nodes.std(0)
    edge_mean, edge_std = all_edges.mean(0), all_edges.std(0)
    node_std[node_std == 0] = 1.0
    edge_std[edge_std == 0] = 1.0
    return node_mean, node_std, edge_mean, edge_std

def normalize_graph(data, stats):
    node_mean, node_std, edge_mean, edge_std = stats
    x, edge = transformed_features(data)
    x[:, NODE_NORM_COLS] = (x[:, NODE_NORM_COLS] - node_mean) / node_std
    edge[:, EDGE_NORM_COLS] = (edge[:, EDGE_NORM_COLS] - edge_mean) / edge_std
    data.x, data.edge_attr = x.float(), edge.float()
    return data

def main():
    args = SimpleNamespace(
        train_folder=TRAIN_FOLDER,#training folder path
        input_folder=INPUT_FOLDER,#test graphs
        model=MODEL_PATH,#trained model
        output_folder=OUTPUT_FOLDER,#normalized graph destination
        plot_confusion=PLOT_CONFUSION,
    )
    if args.train_folder.resolve() == args.input_folder.resolve():
        print("Note: training and input folders are the same.")
    files = sorted(args.input_folder.glob("*.pt"))
    if not files:
        raise ValueError(f"No .pt files found in {args.input_folder}")
    stats = training_statistics(args.train_folder)
    print(f"Training statistics calculated from {len(list(args.train_folder.glob('*.pt')))} raw graphs")
    model = FaceClassifier()
    model.load_state_dict(torch.load(args.model, map_location="cpu", weights_only=True))
    model.eval()
    if args.output_folder:
        args.output_folder.mkdir(parents=True, exist_ok=True)
    all_true, all_pred = [], []
    with torch.no_grad():
        for path in files:
            data = normalize_graph(load_graph(path), stats)
            if args.output_folder:
                torch.save(data, args.output_folder / path.name)
            out = model(data)
            pred = out.argmax(dim=1).cpu()
            print(f"{path.name}: {len(pred)} face predictions; class IDs: {pred.tolist()}")
            if hasattr(data, "y") and data.y is not None:
                y = data.y.cpu().view(-1)
                if y.numel() != pred.numel():
                    raise ValueError(f"Label/prediction count mismatch in {path.name}")
                all_true.extend(y.tolist())
                all_pred.extend(pred.tolist())
    print(f"\nProcessed {len(files)} graphs")
    if all_true:
        accuracy = sum(a == b for a, b in zip(all_true, all_pred)) / len(all_true)
        print(f"Total labeled nodes: {len(all_true)}")
        print(f"Node accuracy: {accuracy:.4f}")
        print("\nPer-class accuracy (correct nodes / actual nodes in class):")
        for class_id, class_name in enumerate(CLASS_NAMES):
            count = sum(y == class_id for y in all_true)
            correct_class = sum(y == class_id and pred == class_id for y, pred in zip(all_true, all_pred))
            if count:
                print(f"  {class_name}: {correct_class / count:.4%} ({correct_class}/{count})")
            else:
                print(f"  {class_name}: N/A (0 actual nodes)")
        print(classification_report(all_true, all_pred, labels=list(range(7)), target_names=CLASS_NAMES, digits=4, zero_division=0))
        if args.plot_confusion:
            cm = confusion_matrix(all_true, all_pred, labels=list(range(7)))
            ConfusionMatrixDisplay(cm, display_labels=CLASS_NAMES).plot(xticks_rotation=45, cmap="Blues")
            plt.tight_layout()
            plt.show()
    else:
        print("No ground-truth labels found; predictions only.")

if __name__ == "__main__":
    main()
