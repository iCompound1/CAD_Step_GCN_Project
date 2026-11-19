# train_gnn.py

import torch
from gnn_model import FaceClassifier

data = torch.load(
    "/Users/aryasabeti/Git-Repos/CAD_Step_GCN_Project/GRAPH_Files/Part1_0.pt",
    weights_only=False
)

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

    loss = criterion(out, data.y)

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