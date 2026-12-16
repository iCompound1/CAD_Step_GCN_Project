# test_gnn.py
from sklearn.metrics import (
    classification_report,
    confusion_matrix
)
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay
from pathlib import Path

import torch
from sklearn.metrics import classification_report

from APPendix1_gnn_model import FaceClassifier

# ============================================================
# Test Graph Folder
# ============================================================

TEST_FOLDER = Path(
    "/Users/aryasabeti/Git-Repos/CAD_Step_GCN_Project/TEST_GRAPH_Files"
)

test_files = sorted(
    TEST_FOLDER.glob("*.pt")
)

print(
    f"Loaded {len(test_files)} test graphs"
)

# ============================================================
# Label Names
# ============================================================

CLASS_NAMES = [
    "NONE",
    "mtng_hole",
    "mtng_surface",
    "pin_surface",
    "trim_attach",
    "trim_attach_mtng",
    "weld_surface"
]

# ============================================================
# Load Model
# ============================================================

model = FaceClassifier()

model.load_state_dict(
    torch.load(
        "face_classifier.pt",
        map_location="cpu"
    )
)

model.eval()

print("Model loaded.")

# ============================================================
# Testing
# ============================================================

all_true = []
all_pred = []

correct = 0
total = 0

with torch.no_grad():

    for file_path in test_files:

        data = torch.load(
            file_path,
            weights_only=False
        )

        out = model(data)

        pred = out.argmax(dim=1)

        correct += (
            pred == data.y
        ).sum().item()

        total += data.y.size(0)

        all_true.extend(
            data.y.cpu().numpy()
        )

        all_pred.extend(
            pred.cpu().numpy()
        )

# ============================================================
# Results
# ============================================================

accuracy = correct / total

print("\n==============================")
print("TEST RESULTS")
print("==============================")

print(
    f"Total Nodes: {total}"
)

print(
    f"Correct Nodes: {correct}"
)

print(
    f"Test Accuracy: {accuracy:.4f}"
)

print("\nClassification Report:\n")

print(
    classification_report(
        all_true,
        all_pred,
        target_names=CLASS_NAMES,
        digits=4,
        zero_division=0
    )


)
cm = confusion_matrix(
    all_true,
    all_pred
)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=CLASS_NAMES
)

disp.plot(
    xticks_rotation=45,
    cmap="Blues"
)

plt.tight_layout()
plt.show()