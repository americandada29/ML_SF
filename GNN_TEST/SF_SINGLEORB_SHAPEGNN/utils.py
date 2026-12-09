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
from itertools import combinations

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

def get_rhombi(L):
    directions = [(1, 0), (0, 1), (1, -1)]
    rhombi = []
    for y in range(L):
        for x in range(L):
            for (ax, ay), (bx, by) in combinations(directions, 2):
                offsets = [(0, 0), (ax, ay), (ax+bx, ay+by), (bx, by)]
                rhombi.append([((y+dy)%L)*L+(x+dx)%L for dx, dy in offsets])
    return torch.tensor(rhombi, dtype=torch.long)

def shape_edges(shapes):
    side_to_shapes = {}
    for shape_id, corners in enumerate(shapes.tolist()):
        for i, j in zip(corners, corners[1:]+corners[:1]):
            side = tuple(sorted((i, j)))
            side_to_shapes.setdefault(side, []).append(shape_id)

    edges = set()
    for owners in side_to_shapes.values():
        for i, j in combinations(owners, 2):
            edges.update([(i, j), (j, i)])
    return torch.tensor(sorted(edges), dtype=torch.long).reshape(-1, 2).T.contiguous()

def shape_features(spins, shapes):
    corners = spins[:, shapes]
    i, j = torch.triu_indices(shapes.size(1), shapes.size(1), offset=1, device=spins.device)
    return (corners[:, :, i]*corners[:, :, j]).sum(dim=-1)

def get_shape_clusters(triangles, max_order):
    neighbors = [set() for _ in range(len(triangles))]
    for i, j in shape_edges(triangles).T.tolist():
        neighbors[i].add(j)

    clusters = {(i,) for i in range(len(triangles))}
    orders = {}
    for order in range(1, max_order+1):
        orders[order] = sorted(clusters)
        if order == max_order:
            break

        grown = set()
        for cluster in clusters:
            for i in cluster:
                for j in neighbors[i]:
                    if j not in cluster:
                        grown.add(tuple(sorted((*cluster, j))))
        clusters = grown

    return orders

### Only works for triangular lattice if L>=3###
def sf_energy(spins, t, J, mu, return_n_elec=False):
    N = spins.size(1)
    L = int(N**0.5)

    sites = torch.arange(N, device=spins.device).reshape(L, L)
    hopping = spins.new_zeros(N, N)
    for dx, dy in [(1, 0), (0, 1), (1, -1)]:
        neighbors = sites.roll(shifts=(-dy, -dx), dims=(0, 1))
        hopping[sites, neighbors] = t
        hopping[neighbors, sites] = t
    hopping.diagonal().fill_(-mu)

    Sx, Sy, Sz = spins.unbind(dim=-1)
    exchange_z = torch.diag_embed(J*Sz)
    exchange_xy = torch.diag_embed(J*(Sx-1j*Sy))

    up = torch.cat((hopping+exchange_z, exchange_xy), dim=-1)
    down = torch.cat((exchange_xy.conj(), hopping-exchange_z), dim=-1)
    H_mu = torch.cat((up, down), dim=-2)

    eigenvalues = torch.linalg.eigvalsh(H_mu)
    occupied = eigenvalues < 0
    energy = (eigenvalues*occupied).sum(dim=1)

    if return_n_elec:
        return energy, occupied.sum(dim=1)
    return energy

@torch.enable_grad()
def sf_energy_and_forces(spins, t, J, mu, return_n_elec=False):
    keep_graph = spins.requires_grad
    if not keep_graph:
        spins = spins.detach().requires_grad_(True)

    N = spins.size(1)
    L = int(N**0.5)

    sites = torch.arange(N, device=spins.device).reshape(L, L)
    hopping = spins.new_zeros(N, N)
    for dx, dy in [(1, 0), (0, 1), (1, -1)]:
        neighbors = sites.roll(shifts=(-dy, -dx), dims=(0, 1))
        hopping[sites, neighbors] = t
        hopping[neighbors, sites] = t
    hopping.diagonal().fill_(-mu)

    Sx, Sy, Sz = spins.unbind(dim=-1)
    exchange_z = torch.diag_embed(J*Sz)
    exchange_xy = torch.diag_embed(J*(Sx-1j*Sy))

    up = torch.cat((hopping+exchange_z, exchange_xy), dim=-1)
    down = torch.cat((exchange_xy.conj(), hopping-exchange_z), dim=-1)
    H_mu = torch.cat((up, down), dim=-2)

    eigenvalues = torch.linalg.eigvalsh(H_mu)
    occupied = eigenvalues < 0
    energy = (eigenvalues*occupied).sum(dim=1)
    dE_dS = torch.autograd.grad(energy.sum(), spins, retain_graph=keep_graph)[0]

    if not keep_graph:
        energy = energy.detach()
    if return_n_elec:
        return energy, dE_dS, occupied.sum(dim=1)
    return energy, dE_dS

### Only works for triangular lattice if L>=3###
def sf_energy_fixedfilling(spins, t, J, n_electrons=None):
    N = spins.size(1)
    L = int(N**0.5)
    if n_electrons is None:
        n_electrons = N

    sites = torch.arange(N, device=spins.device).reshape(L, L)
    hopping = spins.new_zeros(N, N)
    for dx, dy in [(1, 0), (0, 1), (1, -1)]:
        neighbors = sites.roll(shifts=(-dy, -dx), dims=(0, 1))
        hopping[sites, neighbors] = t
        hopping[neighbors, sites] = t

    Sx, Sy, Sz = spins.unbind(dim=-1)
    exchange_z = torch.diag_embed(J*Sz)
    exchange_xy = torch.diag_embed(J*(Sx-1j*Sy))

    up = torch.cat((hopping+exchange_z, exchange_xy), dim=-1)
    down = torch.cat((exchange_xy.conj(), hopping-exchange_z), dim=-1)
    H = torch.cat((up, down), dim=-2)

    eigenvalues = torch.linalg.eigvalsh(H)
    return eigenvalues[:, :n_electrons].sum(dim=1)/N