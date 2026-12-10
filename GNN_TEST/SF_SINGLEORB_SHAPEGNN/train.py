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
from models import *
from utils import *

# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
device="cpu"
print(f"Using {device}")


### Define some variables ###
L = 4
t = -1
J = 1*t
mu = -2*t
N = 8000
ntrainper = 0.5
N_train = int(N*ntrainper)
epochs = 100
num_NN = 3
model_choice = "shape_gnn"



### Use pythtb to get edge list ###
lat_vecs = [[1,0],[1/2, np.sqrt(3)/2]]
orb_vecs = [[0,0]]
lattice = Lattice(lat_vecs, orb_vecs, periodic_dirs="all")
edges = get_edges(lattice, L, num_NN)
tri_inds, tri_offsets = get_triangles(L)
rhombi_inds, rhom_offsets = get_rhombi(L)

# graphs = [edges[0], shape_edges(tri_inds), shape_edges(rhombi_inds)]


### Define zeroth order graph
edge_index = edges[0]

### Define second order graph
### Lets visualize Triangle graph ###
tri_poses, tri_graph = get_tri_graph(tri_inds, tri_offsets, lattice, L)
# print(tri_graph)
# for i in range(tri_graph.shape[1]):
#     if tri_graph[0,i] == 6:
#         start = tri_poses[tri_graph[0, i]]
#         end = tri_poses[tri_graph[1,i]]
#         plt.plot([start[0], end[0]], [start[1], end[1]], linestyle="--")
# plt.show()
# exit()

## Define first  order graph
### Lets visualize Rhombi graph ###
rhom_poses, rhom_graph = get_rhom_graph(rhombi_inds, rhom_offsets, lattice, L)
# print(rhom_graph)
# for i in range(rhom_graph.shape[1]):
#     if rhom_graph[0,i] == 12:
#         start = rhom_poses[rhom_graph[0, i]]
#         end = rhom_poses[rhom_graph[1,i]]
#         plt.plot([start[0], end[0]], [start[1], end[1]], linestyle="--")
# plt.show()
# exit()


## Define first  order graph
### Lets visualize trapezoid graph ###
trap_inds, trap_offsets = get_trapezoids(tri_inds, tri_graph, tri_poses, lattice, L)
get_trap_graph(trap_inds, trap_offsets, lattice, L)
# print(rhom_graph)
# for i in range(rhom_graph.shape[1]):
#     if rhom_graph[0,i] == 12:
#         start = rhom_poses[rhom_graph[0, i]]
#         end = rhom_poses[rhom_graph[1,i]]
#         plt.plot([start[0], end[0]], [start[1], end[1]], linestyle="--")
# plt.show()
# exit()


### Redefine graphs using the shapes
graphs = [edges[0].to(device), tri_graph.to(device), rhom_graph.to(device)]


#region: Pure energy training ####
# spins = normalize(torch.randn(N, L*L, 3), dim=2)
# energies= sf_energy(spins, t, J, mu, return_n_elec=False)
### Checking filling as a function of mu ####
# polarized = torch.zeros_like(spins[:1])
# # polarized[:, :, 2] = 1
# for mu in np.linspace(-5, 5, 1000):
#     energies, occs = sf_energy(polarized, t, J, mu, return_n_elec=True)
#     print(f"Mu: {mu} Occ: {occs.item()}")
# exit()
######################################
# train_dataset = TensorDataset(spins[:N_train], energies[:N_train])
# test_dataset = TensorDataset(spins[N_train:], energies[N_train:])
# train_loader = DataLoader(train_dataset, batch_size=256, shuffle=True)
# test_loader = DataLoader(test_dataset, batch_size=256)
#endregion #######################

#region: Energy and forces training ####
spins = normalize(torch.randn(N, L*L, 3), dim=2)
spins = spins.to(device)
energies, forces = sf_energy_and_forces(spins, t, J, mu)
n_sites = spins.size(1)
energies = energies/n_sites
forces = forces/n_sites

energies = energies.to(device)
forces = forces.to(device)

train_dataset = TensorDataset(spins[:N_train], energies[:N_train], forces[:N_train])
test_dataset = TensorDataset(spins[N_train:], energies[N_train:])
train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=128)
#endregion ###########################

if model_choice == "gnn":
    # model = GCN(in_channels=3, hidden_channels=8, out_channels=3, num_layers=3, act="relu", 
    #             normalize=False, add_self_loops=False)
    model = GCN_custom(nn_int = num_NN)
elif model_choice == "enn":
    model = EdgeEnergyNet(3, hidden=8)
elif model_choice == "chern_gnn":
    model = ChernGNN(tri_inds, n_shells=num_NN, signed_chirality=True, node_width=32, edge_width=32, gate_width=32, L=2)
elif model_choice == "shape_gnn":
    model = ShapeGNN(hidden=32).to(device)

model.train()
opt = torch.optim.Adam(model.parameters(), lr=0.01)
sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=3, factor=0.5)

#region: energy only training #####
# for epoch in range(epochs):
#     total_loss = 0.0
#     for x, y in train_loader:
#         opt.zero_grad()

#         ### For simple GCN #####
#         # neighbors = model(x, edge_index)
#         # pred_e = (x * neighbors).sum(dim=2).mean(dim=1)

#         ### For ECN or GCN custom #####
#         pred_e = model(x, edges)

#         loss = nn.functional.mse_loss(pred_e, y)
#         loss.backward()
#         opt.step()
#         total_loss += loss.item()
#     total_loss /= len(train_loader)
#     sched.step(total_loss)
#     lr = sched.optimizer.param_groups[0]['lr']
#     print(f"Epoch {epoch} Loss = {total_loss:.8f} LR: = {lr:.8f}")
#     if lr < 1e-5:
#         break
# torch.save(model.state_dict(), f"models/{model_choice}_L={L}.pth")
#endregion ###################################

#region: energy and forces training ######
lambda_force = 1.0
for epoch in range(epochs):
    total_loss = 0.0
    for x, y, force_ref in train_loader:
        opt.zero_grad()
        x = x.detach().requires_grad_(True)

        if model_choice == "shape_gnn":
            pred_e = model(x, tri_inds, rhombi_inds, graphs)
        else:
            pred_e = model(x, edges)
        pred_force = torch.autograd.grad(pred_e.sum(), x, create_graph=True)[0]

        energy_loss = nn.functional.mse_loss(pred_e, y)
        force_loss = nn.functional.mse_loss(pred_force, force_ref)
        loss = energy_loss+lambda_force*force_loss

        loss.backward()
        opt.step()
        total_loss += loss.item()

    total_loss /= len(train_loader)
    sched.step(total_loss)
    lr = opt.param_groups[0]["lr"]
    print(f"Epoch {epoch} Loss = {total_loss:.8f} LR = {lr:.8f}")
    if lr < 1e-5:
        break
torch.save(model.state_dict(), f"models/{model_choice}_L={L}.pth")
#endregion ##############################

model.eval()
out_data = np.zeros((N-N_train, 2))
count = 0
for x, y in test_loader:
    ### For GCN #####
    # neighbors = model(x, edge_index)
    # pred_e = (x * neighbors).sum(dim=2).mean(dim=1)

    ### For ECN or GCN_custom #####
    if model_choice == "shape_gnn":
            pred_e = model(x, tri_inds, rhombi_inds, graphs)
    else:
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