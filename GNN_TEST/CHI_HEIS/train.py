import torch
from torch import nn
from torch.nn.functional import normalize
from torch.utils.data import DataLoader, TensorDataset
from torch_geometric.nn import GCNConv, EdgeConv
from torch_geometric.nn.models import GCN
import numpy as np
import matplotlib.pyplot as plt
from pythtb.lattice import Lattice
from torch_geometric.nn import SimpleConv
from torch_geometric.utils import scatter
import numpy as np

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def get_triangles(L):
    triangles = []
    for y in range(L):
        for x in range(L):
            i = y * L + x
            j = y * L + (x + 1) % L
            k = ((y + 1) % L) * L + x
            jk = ((y + 1) % L) * L + (x + 1) % L
            triangles.extend([[i, k, j], [j, k, jk]])
    return torch.tensor(triangles, dtype=torch.long)

def get_edges(lat, L, n_shell):
    shells = lat.nn_bonds(n_shell)
    edge_indices = []
    for shell in shells:
        edges = []
        for bond in shell["bonds"]:
            i, j = bond["i"], bond["j"]
            dx, dy = bond["lattice_vector"]
            for y in range(L):
                for x in range(L):
                    src = y * L + x
                    dst = ((y + dy) % L) * L + (x + dx) % L
                    edges.extend([(src, dst), (dst, src)])
        edges = np.array(edges)
        sort_inds = np.argsort(edges[:,0])
        edges = edges[sort_inds]
        edge_indices.append(torch.tensor(edges, dtype=torch.long).T.contiguous())
    return edge_indices

def heisenberg_energy(spins, edge_indices, triangles, Js, Jchi):
    N = spins.size(1)
    E = sum(J * (spins[:,src] * spins[:,dst]).sum(dim=(1, 2)) for (src, dst), J in zip(edge_indices, Js)) / (2 * N)
    Si, Sj, Sk = spins[:, triangles[:,0]], spins[:,triangles[:, 1]], spins[:, triangles[:, 2]]
    Echi = (Si * torch.cross(Sj, Sk, dim=-1)).sum(dim=(1, 2)) / N
    return E + Jchi * Echi


### Custom GNN ###
class GCN_custom(nn.Module):
    def __init__(self, nn_int=1):
        super().__init__()
        self.nn_int = nn_int
        self.convs = nn.ModuleList([GCNConv(3, 3, add_self_loops=False, normalize=False, bias=False) for _ in range(nn_int)])

    def forward(self, spins, edge_indices):
        h = 0 
        for i in range(self.nn_int):
            h += self.convs[i](spins, edge_indices[i])
        return (spins * h).sum(dim=2).mean(dim=1)


#### EdgeCNN #####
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

    def forward(self, x, edges):
        h = self.conv1(x, edges[0])
        h2 = self.conv2(h, edges[0])
        h = h + h2
        return self.energy(h).squeeze(-1).mean(dim=-1)


### From Rayat Chern paper ####
class SpinGNN(nn.Module):
    def __init__(self, triangles, n_shells=3, signed_chirality=False, node_width=32, edge_width=8, gate_width=8):
        super().__init__()
        self.signed_chirality = signed_chirality
        # self.register_buffer("triangles", triangles)
        self.triangles = triangles

        site_to_tri = triangles.new_empty((len(triangles)//2, 6))
        for orientation in range(2):
            tri_ids = torch.arange(orientation, len(triangles), 2, device=triangles.device)
            for corner in range(3):
                sites = triangles[tri_ids, corner]
                site_to_tri[sites, 3*orientation+corner] = tri_ids
        # self.register_buffer("site_to_tri", site_to_tri)
        self.site_to_tri = site_to_tri

        self.sigma = nn.GELU()
        self.neighbor_sum = SimpleConv(aggr="sum", node_dim=1)
        v_initial = 18 if signed_chirality else 12
        self.layers = nn.ModuleList()

        for v_in, e_in in [(v_initial, 1), (node_width, edge_width)]:
            self.layers.append(nn.ModuleDict({
                "phi_V": self.mlp(v_in, gate_width, 1),
                "phi_E": self.mlp(e_in, gate_width, 1),
                "W_VV": nn.ModuleList(nn.Linear(v_in, node_width, bias=False) for _ in range(n_shells+1)),
                "W_EV": nn.ModuleList(nn.Linear(e_in, node_width, bias=False) for _ in range(n_shells)),
                "W_EE": nn.Linear(e_in, edge_width, bias=False),
                "W_VE": nn.Linear(v_in, edge_width, bias=False),
            }))

        self.b_V = nn.Parameter(torch.zeros(2, node_width))
        self.b_E = nn.Parameter(torch.zeros(2, edge_width))
        self.psi = self.mlp(node_width, 16, 1)

    @staticmethod
    def mlp(in_width, hidden_width, out_width):
        return nn.Sequential(nn.Linear(in_width, hidden_width), nn.GELU(), nn.Linear(hidden_width, out_width))

    def forward(self, spins, edges):
        i, j, k = self.triangles.T
        Si, Sj, Sk = spins[:, i], spins[:, j], spins[:, k]
        chi = (Si*torch.cross(Sj, Sk, dim=-1)).sum(-1)[:, self.site_to_tri]
        Lambda = (Si*Sj+Sj*Sk+Sk*Si).sum(-1)[:, self.site_to_tri]
        features = [chi.square(), Lambda]
        if self.signed_chirality:
            features.append(chi)
        V = torch.cat(features, dim=-1)

        edges = [edge.to(spins.device) for edge in edges]
        shell_sizes = [edge.size(1) for edge in edges]
        src, dst = torch.cat(edges, dim=1)
        E = (spins[:, src]*spins[:, dst]).sum(-1, keepdim=True)


        for ell, layer in enumerate(self.layers):
            alpha = layer["phi_V"](V)
            beta = layer["phi_E"](E)
            M = layer["W_VV"][0](alpha*V)

            for r, (edge, gated_E) in enumerate(zip(edges, (beta*E).split(shell_sizes, dim=1))):
                V_sum = self.neighbor_sum(alpha*V, edge)
                E_sum = scatter(gated_E, edge[1], dim=1, dim_size=V.size(1), reduce="sum")
                M = M+layer["W_VV"][r+1](V_sum)+layer["W_EV"][r](E_sum)

            WV = layer["W_VE"](V)
            Nij = layer["W_EE"](E)+WV[:, src]+WV[:, dst]
            V, E = self.sigma(M+self.b_V[ell]), self.sigma(Nij+self.b_E[ell])

        return self.psi(V).squeeze(-1).mean(dim=1)



### Define some variables ###
L = 4 
# J1, J2, J3 = 1.0, -0.5, 0.2
J1 = np.cos(np.pi/4)
Jchi = np.sin(np.pi/4)
N = 4000
ntrainper = 0.5
N_train = int(N*ntrainper)
epochs = 100
num_NN = 1
model_choice = "chern_gnn"

Js = [J1]
for _ in range(num_NN-1):
    Js.append(0)


### Use pythtb to get edge list ###
lat_vecs = [[1,0],[1/2, np.sqrt(3)/2]]
orb_vecs = [[0,0]]
lattice = Lattice(lat_vecs, orb_vecs, periodic_dirs="all")
edges = get_edges(lattice, L, num_NN)
tri_inds = get_triangles(L)
edge_index = edges[0]


spins = normalize(torch.randn(N, L*L, 3), dim=2)
energies = heisenberg_energy(spins, edges, Js=Js, Jchi=Jchi, triangles=tri_inds)



train_dataset = TensorDataset(spins[:N_train], energies[:N_train])
test_dataset = TensorDataset(spins[N_train:], energies[N_train:])

train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=128)


if model_choice == "gnn":
    # model = GCN(in_channels=3, hidden_channels=8, out_channels=3, num_layers=3, act="relu", 
    #             normalize=False, add_self_loops=False)
    model = GCN_custom(nn_int = num_NN)
elif model_choice == "enn":
    model = EdgeEnergyNet(3, hidden=8)
elif model_choice == "chern_gnn":
    model = SpinGNN(tri_inds, n_shells=num_NN, signed_chirality=True, node_width=32, edge_width=8, gate_width=8)

model.train()
opt = torch.optim.Adam(model.parameters(), lr=0.01)
sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=3, factor=0.5)
for epoch in range(epochs):
    total_loss = 0.0
    for x, y in train_loader:
        opt.zero_grad()

        ### For GCN #####
        # neighbors = model(x, edge_index)
        # pred_e = (x * neighbors).sum(dim=2).mean(dim=1)

        ### For ECN or GCN custom #####
        pred_e = model(x, edges)

        loss = nn.functional.mse_loss(pred_e, y)
        loss.backward()
        opt.step()
        total_loss += loss.item()
    total_loss /= len(train_loader)
    sched.step(total_loss)
    lr = sched.optimizer.param_groups[0]['lr']
    print(f"Epoch {epoch} Loss = {total_loss:.8f} LR: = {lr:.8f}")
    if lr < 1e-5:
        break
torch.save(model.state_dict(), f"models/{model_choice}_L={L}.pth")

model.eval()
out_data = np.zeros((N-N_train, 2))
count = 0
for x, y in test_loader:
    ### For GCN #####
    # neighbors = model(x, edge_index)
    # pred_e = (x * neighbors).sum(dim=2).mean(dim=1)

    ### For ECN or GCN_custom #####
    pred_e = model(x, edges)

    out_data[count:count+pred_e.size(0),0] = y.detach().cpu().numpy()
    out_data[count:count+pred_e.size(0),1] = pred_e.detach().cpu().numpy()
    count+= pred_e.size(0)


fig, axs = plt.subplots(2)
axs[0].scatter(out_data[:,0], out_data[:,1], s=2, c="red")

fixed_point = np.array([np.amin(out_data), np.amax(out_data)])
axs[0].plot(fixed_point, fixed_point, c="black", linestyle="--")
axs[0].set_xlabel("Act")
axs[0].set_ylabel("Pred")

axs[1].hist(out_data[:,0] - out_data[:,1], bins=100)
plt.show()