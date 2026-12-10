import torch
from torch import nn
from torch.nn.functional import normalize
from torch.utils.data import DataLoader, TensorDataset
from torch_geometric.nn import GCNConv, EdgeConv
from torch_geometric.nn.pool import global_add_pool
from torch_geometric.nn.models import GCN
import numpy as np
import matplotlib.pyplot as plt
from pythtb.lattice import Lattice
from torch_geometric.nn import SimpleConv
from torch_geometric.utils import scatter
import numpy as np
from utils import *

### Custom GNN ###
class GCN_custom(nn.Module):
    def __init__(self, nn_int=1):
        super().__init__()
        self.nn_int = nn_int
        self.convs = nn.ModuleList([GCNConv(3, 3, add_self_loops=True, normalize=True, bias=True) for _ in range(nn_int)])
        self.output_nn = nn.Linear(1, 1)

    def forward(self, spins, edge_indices):
        h = 0 
        for i in range(self.nn_int):
            h += self.convs[i](spins, edge_indices[i])
        out = (spins*h).sum(dim=2).mean(dim=1)
        return self.output_nn(out.unsqueeze(-1)).squeeze(-1)

# class ShapeGNN(nn.Module):
#     def __init__(self, hidden=16):
#         super().__init__()
#         self.conv1 = nn.ModuleList(GCNConv(width, hidden) for width in (3, 3, 6))
#         self.conv2 = nn.ModuleList(GCNConv(hidden, hidden) for _ in range(3))
#         self.readout = nn.ModuleList(nn.Linear(hidden, 1) for _ in range(3))

#     def forward(self, spins, triangles, rhombi, graphs):
#         features = [spins, shape_features(spins, triangles), shape_features(spins, rhombi)]
#         energy = 0
#         for x, edge_index, conv1, conv2, readout in zip(features, graphs, self.conv1, self.conv2, self.readout):
#             x = conv1(x, edge_index).tanh()
#             x = conv2(x, edge_index).tanh()
#             energy = energy+readout(x).squeeze(-1).sum(dim=1)
#         return energy


class ShapeGNN(nn.Module):
    def __init__(self, hidden=16, mp_layers=2):
        super().__init__()
        # self.conv1 = nn.ModuleList(GCNConv(width, hidden) for width in (3, 3, 6))
        # self.conv2 = nn.ModuleList(GCNConv(hidden, hidden) for _ in range(3))
        # self.readout = nn.ModuleList(nn.Linear(hidden, 1) for _ in range(3))

        self.mp_layers = mp_layers
        zero_order_sizes = [3]
        first_order_sizes = [3]
        second_order_sizes = [6]
        for _ in range(mp_layers-1):
            zero_order_sizes.append(hidden)
            first_order_sizes.append(hidden)
            second_order_sizes.append(hidden)
        #zero_order_sizes.append(1)
        #first_order_sizes.append(1)
        #second_order_sizes.append(1)
        zero_order_sizes.append(6)
        first_order_sizes.append(6)
        second_order_sizes.append(6)

        self.zeroth_order_conv = nn.ModuleList(GCNConv(vin, vout) for vin, vout in zip(zero_order_sizes[:-1], zero_order_sizes[1:]))
        self.first_order_conv = nn.ModuleList(GCNConv(vin, vout) for vin, vout in zip(first_order_sizes[:-1], first_order_sizes[1:]))
        self.second_order_conv = nn.ModuleList(GCNConv(vin, vout) for vin, vout in zip(second_order_sizes[:-1], second_order_sizes[1:]))
        self.convs = [self.zeroth_order_conv, self.first_order_conv, self.second_order_conv]


        # self.readout = nn.Sequential(nn.Linear(3, 2), nn.Tanh(), nn.Linear(2, 1, bias=True))
        # self.readout = nn.Linear(3, 1)
        self.readout = nn.Linear(18, 1, bias=True)



    def forward(self, spins, triangles, rhombi, graphs):
        features = [spins, shape_features(spins, triangles), shape_features(spins, rhombi)]
        out = []
        for x, edge_index, conv in zip(features, graphs, self.convs):
            for l in range(self.mp_layers):
                x = conv[l](x, edge_index)

            ### We can also just average over all shapes ###
            x = torch.mean(x, dim=(1))
            # x = torch.mean(x, dim=(1,2)).unsqueeze(-1)
            out.append(x)
        out = torch.cat(out, dim=1)
        energy = self.readout(out).squeeze(-1)
        return energy



class ShapeGNN_ORDER(nn.Module):
    def __init__(self, shapes, max_order, hidden=16):
        super().__init__()
        self.max_order = max_order
        self.spin_mean = SimpleConv(aggr="mean", node_dim=1)

        widths = [1]
        for k in range(1, max_order+1):
            n_corners = shapes[k].size(1)
            widths.append(n_corners*(n_corners-1)//2)

        self.conv1 = nn.ModuleList(GCNConv(width, hidden) for width in widths)
        self.conv2 = nn.ModuleList(GCNConv(hidden, hidden) for _ in widths)
        self.readout = nn.ModuleList(nn.Linear(hidden, 1) for _ in widths)

    def forward(self, spins, shapes, graphs, order=None):
        if order is None:
            order = self.max_order
        if not 0 <= order <= self.max_order:
            raise ValueError("order must be between 0 and max_order")

        energy = 0
        for k in range(order+1):
            edge_index = graphs[k]
            if k == 0:
                neighbors = self.spin_mean(spins, edge_index)
                x = (spins*neighbors).sum(dim=-1, keepdim=True)
            else:
                corners = shapes[k]
                i, j = torch.triu_indices(corners.size(1), corners.size(1), offset=1, device=spins.device)
                valid = (corners[:, i] >= 0)&(corners[:, j] >= 0)
                S = spins[:, corners.clamp_min(0)]
                x = (S[:, :, i]*S[:, :, j]).sum(dim=-1)*valid

            x = self.conv1[k](x, edge_index).tanh()
            x = self.conv2[k](x, edge_index).tanh()
            energy = energy+self.readout[k](x).squeeze(-1).sum(dim=1)

        return energy
# Use like
# triangles = get_triangles(L)
# rhombi = get_rhombi(L)

# shapes = [None, triangles, rhombi]
# graphs = [edges[0], shape_edges(triangles), shape_edges(rhombi)]

# model = ShapeGNN(shapes, max_order=2)
# train_dataset = TensorDataset(spins[:N_train], energies[:N_train], forces[:N_train])
# train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True)
# for x, energy_ref, force_ref in train_loader:
#     opt.zero_grad()
#     x = x.detach().requires_grad_(True)

#     pred_E = model(x, shapes, graphs, order=2)
#     pred_force = torch.autograd.grad(pred_E.sum(), x, create_graph=True)[0]

#     energy_loss = nn.functional.mse_loss(pred_E, energy_ref)
#     force_loss = nn.functional.mse_loss(pred_force, force_ref)
#     loss = energy_loss+lambda_force*force_loss

#     loss.backward()
#     opt.step()
################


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
#region: Old code ###############
# class ChernGNN(nn.Module):
#     def __init__(self, triangles, n_shells=3, signed_chirality=False, node_width=32, edge_width=8, gate_width=8, L=2):
#         super().__init__()
#         self.signed_chirality = signed_chirality
#         self.triangles = triangles

#         site_to_tri = triangles.new_empty((len(triangles)//2, 6))
#         for orientation in range(2):
#             tri_ids = torch.arange(orientation, len(triangles), 2, device=triangles.device)
#             for corner in range(3):
#                 sites = triangles[tri_ids, corner]
#                 site_to_tri[sites, 3*orientation+corner] = tri_ids
#         self.site_to_tri = site_to_tri

#         self.sigma = nn.GELU()
#         self.neighbor_sum = SimpleConv(aggr="sum", node_dim=1)
#         v_initial = 18 if signed_chirality else 12
#         self.layers = nn.ModuleList()

#         for v_in, e_in in [(v_initial, 1), (node_width, edge_width)]:
#             self.layers.append(nn.ModuleDict({
#                 "phi_V": self.mlp(v_in, gate_width, 1),
#                 "phi_E": self.mlp(e_in, gate_width, 1),
#                 "W_VV": nn.ModuleList(nn.Linear(v_in, node_width, bias=False) for _ in range(n_shells+1)),
#                 "W_EV": nn.ModuleList(nn.Linear(e_in, node_width, bias=False) for _ in range(n_shells)),
#                 "W_EE": nn.Linear(e_in, edge_width, bias=False),
#                 "W_VE": nn.Linear(v_in, edge_width, bias=False),
#             }))

#         self.b_V = nn.Parameter(torch.zeros(2, node_width))
#         self.b_E = nn.Parameter(torch.zeros(2, edge_width))
#         self.psi = self.mlp(node_width, 16, 1)

#     @staticmethod
#     def mlp(in_width, hidden_width, out_width):
#         return nn.Sequential(nn.Linear(in_width, hidden_width), nn.GELU(), nn.Linear(hidden_width, out_width))

#     def forward(self, spins, edges):
#         i, j, k = self.triangles.T
#         Si, Sj, Sk = spins[:, i], spins[:, j], spins[:, k]
#         chi = (Si*torch.cross(Sj, Sk, dim=-1)).sum(-1)[:, self.site_to_tri]
#         Lambda = (Si*Sj+Sj*Sk+Sk*Si).sum(-1)[:, self.site_to_tri]
#         features = [chi.square(), Lambda]
#         if self.signed_chirality:
#             features.append(chi)
#         V = torch.cat(features, dim=-1)

#         edges = [edge.to(spins.device) for edge in edges]
#         shell_sizes = [edge.size(1) for edge in edges]
#         src, dst = torch.cat(edges, dim=1)
#         E = (spins[:, src]*spins[:, dst]).sum(-1, keepdim=True)


#         for ell, layer in enumerate(self.layers):
#             alpha = layer["phi_V"](V)
#             beta = layer["phi_E"](E)
#             M = layer["W_VV"][0](alpha*V)

#             for r, (edge, gated_E) in enumerate(zip(edges, (beta*E).split(shell_sizes, dim=1))):
#                 V_sum = self.neighbor_sum(alpha*V, edge)
#                 E_sum = scatter(gated_E, edge[1], dim=1, dim_size=V.size(1), reduce="sum")
#                 M = M+layer["W_VV"][r+1](V_sum)+layer["W_EV"][r](E_sum)

#             WV = layer["W_VE"](V)
#             Nij = layer["W_EE"](E)+WV[:, src]+WV[:, dst]
#             V, E = self.sigma(M+self.b_V[ell]), self.sigma(Nij+self.b_E[ell])

#         return self.psi(V).squeeze(-1).mean(dim=1)
#endregion #####################################################

class ChernGNN(nn.Module):
    def __init__(self, triangles, n_shells=3, signed_chirality=False, node_width=32, edge_width=8, gate_width=8, L=2):
        super().__init__()
        self.signed_chirality = signed_chirality
        self.triangles = triangles

        self.site_to_tri = triangles.new_empty((len(triangles)//2, 6))
        for orientation in range(2):
            tri_ids = torch.arange(orientation, len(triangles), 2, device=triangles.device)
            for corner in range(3):
                sites = triangles[tri_ids, corner]
                self.site_to_tri[sites, 3*orientation+corner] = tri_ids

        self.sigma = nn.GELU()
        self.neighbor_sum = SimpleConv(aggr="sum", node_dim=1)
        self.layers = nn.ModuleList()
        v_in = 18 if signed_chirality else 12
        e_in = 1

        for _ in range(L):
            self.layers.append(nn.ModuleDict({
                "phi_V": self.mlp(v_in, gate_width, 1),
                "phi_E": self.mlp(e_in, gate_width, 1),
                "W_VV": nn.ModuleList(nn.Linear(v_in, node_width, bias=False) for _ in range(n_shells+1)),
                "W_EV": nn.ModuleList(nn.Linear(e_in, node_width, bias=False) for _ in range(n_shells)),
                "W_EE": nn.Linear(e_in, edge_width, bias=False),
                "W_VE": nn.Linear(v_in, edge_width, bias=False),
            }))
            v_in, e_in = node_width, edge_width

        self.b_V = nn.Parameter(torch.zeros(L, node_width))
        self.b_E = nn.Parameter(torch.zeros(L, edge_width))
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
            gated_V = alpha*V
            gated_E = (beta*E).split(shell_sizes, dim=1)
            M = layer["W_VV"][0](gated_V)

            for r, (edge, E_shell) in enumerate(zip(edges, gated_E)):
                V_sum = self.neighbor_sum(gated_V, edge)
                E_sum = scatter(E_shell, edge[1], dim=1, dim_size=V.size(1), reduce="sum")
                M = M+layer["W_VV"][r+1](V_sum)+layer["W_EV"][r](E_sum)

            WV = layer["W_VE"](V)
            Nij = layer["W_EE"](E)+WV[:, src]+WV[:, dst]
            V, E = self.sigma(M+self.b_V[ell]), self.sigma(Nij+self.b_E[ell])

        return self.psi(V).squeeze(-1).mean(dim=1)