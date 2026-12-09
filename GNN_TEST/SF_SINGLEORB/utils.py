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