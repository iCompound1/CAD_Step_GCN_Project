# train_gnn.py

from pathlib import Path

import torch

from APPendix1_gnn_model import FaceClassifier

# ============================================================
# Training Graph Folder
# ============================================================

TRAIN_FOLDER = Path(
    "/Users/aryasabeti/Git-Repos/CAD_Step_GCN_Project/TRAIN_GRAPH_Files"
   
)

train_files = sorted(
    TRAIN_FOLDER.glob("*.pt")
)

print(
    f"Loaded {len(train_files)} training graphs"
)

# ============================================================
# Model
# ============================================================

model = FaceClassifier()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)

criterion = torch.nn.CrossEntropyLoss()

# ============================================================
# Training Loop
# ============================================================

for epoch in range(20):

    model.train()

    epoch_loss = 0.0
    correct = 0
    total_nodes = 0

    for file_path in train_files:

        data = torch.load(
            file_path,
            weights_only=False
        )

        optimizer.zero_grad()

        out = model(data)

        loss = criterion(
            out,
            data.y
        )

        loss.backward()

        optimizer.step()

        epoch_loss += loss.item()

        pred = out.argmax(dim=1)

        correct += (
            pred == data.y
        ).sum().item()

        total_nodes += data.y.size(0)

    if epoch % 1 == 0:

        accuracy = (
            correct / total_nodes
        )

        print(
            f"Epoch {epoch:03d} | "
            f"Loss: {epoch_loss:.4f} | "
            f"Accuracy: {accuracy:.4f}"
        )

# ============================================================
# Final Training Accuracy
# ============================================================

model.eval()

correct = 0
total_nodes = 0

with torch.no_grad():

    for file_path in train_files:

        data = torch.load(
            file_path,
            weights_only=False
        )

        pred = model(data).argmax(dim=1)

        correct += (
            pred == data.y
        ).sum().item()

        total_nodes += data.y.size(0)

train_accuracy = correct / total_nodes

print(
    f"\nFinal Training Accuracy: "
    f"{train_accuracy:.4f}"
)

# ============================================================
# Save Model
# ============================================================

torch.save(
    model.state_dict(),
    "face_classifier.pt"
)

print(
    "Model saved as face_classifier.pt"
)