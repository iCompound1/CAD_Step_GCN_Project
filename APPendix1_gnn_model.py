import torch
import torch.nn.functional as F

from torch.nn import Linear, Sequential, ReLU
from torch_geometric.nn import NNConv


class FaceClassifier(torch.nn.Module):

    def __init__(self):
        super().__init__()

        edge_net1 = Sequential(
            Linear(5, 64),
            ReLU(),
            Linear(64, 14 * 32)
        )

        edge_net2 = Sequential(
            Linear(5, 64),
            ReLU(),
            Linear(64, 32 * 32)
        )

        self.conv1 = NNConv(
            14,
            32,
            edge_net1,
            aggr="mean"
        )

        self.conv2 = NNConv(
            32,
            32,
            edge_net2,
            aggr="mean"
        )

        self.classifier = Linear(
            32,
            7
        )

    def forward(self, data):

        x = self.conv1(
            data.x,
            data.edge_index,
            data.edge_attr
        )

        x = F.relu(x)

        x = self.conv2(
            x,
            data.edge_index,
            data.edge_attr
        )

        x = F.relu(x)

        x = self.classifier(x)

        return x