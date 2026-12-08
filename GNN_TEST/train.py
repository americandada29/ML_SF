import torch
from torch import nn
from torch.nn.functional import normalize
from torch.utils.data import DataLoader, TensorDataset
from torch_geometric.nn import GCNConv, EdgeConv
from torch_geometric.nn.models import GCN

import numpy as np
import matplotlib.pyplot as plt

def triangular_edges(L):
    edges = []
    for y in range(L):
        for x in range(L):
            i = y * L + x
            for dx, dy in [(1, 0), (0, 1), (1, -1)]:
                j = ((y + dy) % L) * L + (x + dx) % L
                edges.extend([(i, j), (j, i)])
    return torch.tensor(edges, dtype=torch.long).T.contiguous()

def heisenberg_energy(spins, edge_index, J=1.0):
    src, dst = edge_index
    return J * (spins[:, src] * spins[:, dst]).sum(dim=(1, 2)) / (2 * spins.size(1))

class GCN_custom(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = GCNConv(3, 3, add_self_loops=False, normalize=False, bias=False)

    def forward(self, spins, edge_index):
        neighbors = self.conv(spins, edge_index)
        return (spins * neighbors).sum(dim=2).mean(dim=1)




class ProductEdgeConv(EdgeConv):
    def message(self, x_i, x_j):
        return self.nn(torch.cat((x_i, x_i * x_j), dim=-1))

class EdgeEnergyNet(nn.Module):
    def __init__(self, n_spin_comps, hidden=32):
        super().__init__()
        ### Need 2*n_spin_comps since we build [S_i, S_j-S_i] so doubles num of features here
        self.conv1 = ProductEdgeConv(nn.Sequential(nn.Linear(2*n_spin_comps, hidden), 
                                            nn.SiLU(), 
                                            nn.Linear(hidden, hidden)),
                                            aggr="add")
        self.conv2 = ProductEdgeConv(nn.Sequential(nn.Linear(2 * hidden, hidden), 
                                            nn.SiLU(), 
                                            nn.Linear(hidden, hidden)),
                                            aggr="add")
        self.energy = nn.Linear(hidden, 1)

    def forward(self, x, edge_index):
        h = self.conv1(x, edge_index)
        h2 = self.conv2(h, edge_index)
        h = h + h2
        return self.energy(h).squeeze(-1).mean(dim=-1)


L, J = 4, 1.0
N = 2500
N_train = 2000
epochs = 100
edge_index = triangular_edges(L)

spins = normalize(torch.randn(N, L * L, 3), dim=2)
energies = heisenberg_energy(spins, edge_index, J)


train_dataset = TensorDataset(spins[:N_train], energies[:N_train])
test_dataset = TensorDataset(spins[N_train:], energies[N_train:])

train_loader = DataLoader(train_dataset, batch_size=256, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=256)


# model = GCN(in_channels=3, hidden_channels=8, out_channels=3, num_layers=1, act="relu", normalize=True, add_self_loops=False)
model = EdgeEnergyNet(3, hidden=8)

model.train()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

for epoch in range(epochs):
    total_loss = 0.0
    for x, y in train_loader:
        optimizer.zero_grad()
        ### For GCN #####
        # neighbors = model(x, edge_index)
        # pred_e = (x * neighbors).sum(dim=2).mean(dim=1)

        ### For ECN #####
        pred_e = model(x, edge_index)

        loss = nn.functional.mse_loss(pred_e, y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    total_loss /= N_train
    print(f"Epoch {epoch} Loss = {total_loss:.8f}")

model.eval()
out_data = np.zeros((N-N_train, 2))
count = 0
for x, y in test_loader:
    ### For GCN #####
    # neighbors = model(x, edge_index)
    # pred_e = (x * neighbors).sum(dim=2).mean(dim=1)

    ### For ECN #####
    pred_e = model(x, edge_index)

    out_data[count:count+pred_e.size(0),0] = y.detach().cpu().numpy()
    out_data[count:count+pred_e.size(0),1] = pred_e.detach().cpu().numpy()
    count+= pred_e.size(0)


fig, axs = plt.subplots(2)
axs[0].scatter(out_data[:,0], out_data[:,1], s=2, c="red")

fixed_point = np.array([np.amin(out_data), np.amax(out_data)])
axs[0].plot(fixed_point, fixed_point, c="black", linestyle="--")
axs[0].set_xlabel("Act")
axs[0].set_ylabel("Pred")

axs[1].hist(out_data[:,0] - out_data[:,1])
plt.show()