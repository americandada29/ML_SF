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

def get_node_pos(lat, L):
    poses = []
    for i in range(L):
        for j in range(L):
            x = lat.lat_vecs[0]*j
            y = lat.lat_vecs[1]*i 
            poses.append(x+y)
    return np.array(poses)

def get_triangles(L):
    triangles = []
    offsets = []
    for y in range(L):
        for x in range(L):
            i = y * L + x
            j = y * L + (x + 1) % L
            k = ((y + 1) % L) * L + x
            jk = ((y + 1) % L) * L + (x + 1) % L
            triangles.extend([[i, k, j], [j, k, jk]])
            offsets.extend([[(0,0),(0,1),(1,0)],[(0,0),(-1,1),(0,1)]])
    return torch.tensor(triangles, dtype=torch.long), np.array(offsets)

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
    all_offsets = []
    for y in range(L):
        for x in range(L):
            for (ax, ay), (bx, by) in combinations(directions, 2):
                offsets = [(0, 0), (ax, ay), (ax+bx, ay+by), (bx, by)]
                rhombi.append([((y+dy)%L)*L+(x+dx)%L for dx, dy in offsets])
                all_offsets.append(offsets)
                ### Check which indices are periodically offset ###
                
    return torch.tensor(rhombi, dtype=torch.long), np.array(all_offsets)

def get_trapezoids(tri_inds, tri_graph, tri_poses, lat, L):
    trapezoids = []
    all_offsets = []
    tri_con_dict = {}
    for i in range(tri_graph.shape[1]):
        if tri_graph[0,i].item() in tri_con_dict:
            tri_con_dict[tri_graph[0,i].item()].append(tri_graph[1,i].item())
        else:
            tri_con_dict[tri_graph[0,i].item()] = [tri_graph[1,i].item()]

    Nsites = torch.max(tri_graph[0]).item()
    tri_combos = []
    trap_poses = []
    for i in range(Nsites):
        neighbors = tri_con_dict[i]
        for n in neighbors:
            second_neighbors = tri_con_dict[n]
            for s in second_neighbors:
                if i == s:
                    continue
                tri_combo = tuple(sorted([i, n, s]))
                if tri_combo not in tri_combos:
                    tri_combos.append(tri_combo)
                    trap_pos = (tri_poses[i]+tri_poses[n] +tri_poses[s])/3
                    trap_poses.append(trap_pos)
    trap_poses = np.array(trap_poses)

    trap_inds = []
    for T in tri_combos:
        tmp = []
        for m in T:
            tmp.extend(tri_inds[m].tolist())
        trap_inds.append(list(set(tmp)))

    # poses = get_node_pos(lat, L)
    # plt.scatter(trap_poses[:,0], trap_poses[:,1], marker="x", c="black")
    # plt.scatter(poses[:,0], poses[:,1], marker="o", c="blue")
    # for i in range(len(trap_poses)):
    #     plt.text(trap_poses[i,0], trap_poses[i,1], s=str(i), zorder=10, c="red")
    # # plt.plot([0, tri_lat[0][0]], [0,tri_lat[0][1]], c="black")
    # # plt.plot([0, tri_lat[1][0]], [0,tri_lat[1][1]], c="black")
    # # plt.plot([tri_lat[0][0], tri_lat[0][0] + tri_lat[1][0]], [tri_lat[0][1], tri_lat[0][1]+tri_lat[1][1]], c="black")
    # plt.show()
    # exit()

    return torch.tensor(trap_inds, dtype=torch.long)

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

def get_rhom_graph(rhom_inds, rhom_offsets, lat, L):
    poses = get_node_pos(lat, L)
    rhom_poses = []
    for r in range(len(rhom_inds)):
        rpos = np.zeros(2)
        rorg = poses[rhom_inds[r,0]]
        for o in rhom_offsets[r]:
            off = o[0]*lat.lat_vecs[0] + o[1]*lat.lat_vecs[1]
            rprime = rorg + off 
            rpos = rpos + rprime 
        rpos /= 4
        rhom_poses.append(rpos)

    rhom_poses = np.array(rhom_poses)
    rhom_lat = np.array([L*lat.lat_vecs[0], L*lat.lat_vecs[1]])
    # rhom_lat = lat.lat_vecs
    # plt.scatter(rhom_poses[:,0], rhom_poses[:,1], marker="x", c="black")
    # plt.scatter(poses[:,0], poses[:,1], marker="o", c="blue")
    # for i in range(len(rhom_poses)):
    #     plt.text(rhom_poses[i,0], rhom_poses[i,1], s=str(i), zorder=10, c="red")
    # plt.plot([0, rhom_lat[0][0]], [0,rhom_lat[0][1]], c="black")
    # plt.plot([0, rhom_lat[1][0]], [0,rhom_lat[1][1]], c="black")
    # plt.plot([rhom_lat[0][0], rhom_lat[0][0] + rhom_lat[1][0]], [rhom_lat[0][1], rhom_lat[0][1]+rhom_lat[1][1]], c="black")
    # plt.show()
    # exit()



    frac_rhom_poses = np.around(rhom_poses@np.linalg.inv(rhom_lat), decimals=7)
    graph = [[], []]
    for i in range(len(frac_rhom_poses)):
        for j in range(len(frac_rhom_poses)):
            if i == j:
                continue
            delta = frac_rhom_poses[i] - frac_rhom_poses[j]
            delta -= np.round(delta)
            dist = np.linalg.norm(delta @ rhom_lat)
            if dist < 0.6:
                graph[0].append(i)
                graph[1].append(j)
    graph = np.array(graph)
    inds = np.argsort(graph[0])
    graph = graph[:,inds]

    return rhom_poses, torch.from_numpy(graph)

def get_tri_graph(tri_inds, tri_offsets, lat, L):
    poses = get_node_pos(lat, L)
    tri_poses = []
    for r in range(len(tri_inds)):
        rpos = np.zeros(2)
        rorg = poses[tri_inds[r,0]]
        for o in tri_offsets[r]:
            off = o[0]*lat.lat_vecs[0] + o[1]*lat.lat_vecs[1]
            rprime = rorg + off 
            rpos = rpos + rprime 
        rpos /= 3
        tri_poses.append(rpos)

    tri_poses = np.array(tri_poses)
    tri_lat = np.array([L*lat.lat_vecs[0], L*lat.lat_vecs[1]])
    # plt.scatter(tri_poses[:,0], tri_poses[:,1], marker="x", c="black")
    # plt.scatter(poses[:,0], poses[:,1], marker="o", c="blue")
    # for i in range(len(tri_poses)):
    #     plt.text(tri_poses[i,0], tri_poses[i,1], s=str(i), zorder=10, c="red")
    # plt.plot([0, tri_lat[0][0]], [0,tri_lat[0][1]], c="black")
    # plt.plot([0, tri_lat[1][0]], [0,tri_lat[1][1]], c="black")
    # plt.plot([tri_lat[0][0], tri_lat[0][0] + tri_lat[1][0]], [tri_lat[0][1], tri_lat[0][1]+tri_lat[1][1]], c="black")
    # plt.show()
    # exit()


    frac_tri_poses = np.around(tri_poses@np.linalg.inv(tri_lat), decimals=7)
    graph = [[], []]
    dists = []
    for i in range(len(frac_tri_poses)):
        for j in range(len(frac_tri_poses)):
            if i == j:
                continue
            delta = frac_tri_poses[i] - frac_tri_poses[j]
            delta -= np.round(delta)
            dist = np.linalg.norm(delta @ tri_lat)
            if dist not in dists:
                dists.append(dist)
            if dist < 0.6:
                graph[0].append(i)
                graph[1].append(j)
    graph = np.array(graph)
    inds = np.argsort(graph[0])
    graph = graph[:,inds]

    return tri_poses, torch.from_numpy(graph)

def get_trap_graph(trap_inds, trap_offsets, lat, L):
    print(trap_inds)
    exit()
    poses = get_node_pos(lat, L)
    trap_poses = []
    for r in range(len(trap_inds)):
        rpos = np.zeros(2)
        rorg = poses[trap_inds[r,0]]
        for o in trap_offsets[r]:
            off = o[0]*lat.lat_vecs[0] + o[1]*lat.lat_vecs[1]
            rprime = rorg + off 
            rpos = rpos + rprime 
        rpos /= 5
        trap_poses.append(rpos)

    trap_poses = np.array(trap_poses)
    trap_lat = np.array([L*lat.lat_vecs[0], L*lat.lat_vecs[1]])
    trap_lat = lat.lat_vecs
    plt.scatter(trap_poses[:,0], trap_poses[:,1], marker="x", c="black")
    plt.scatter(poses[:,0], poses[:,1], marker="o", c="blue")
    for i in range(len(trap_poses)):
        plt.text(trap_poses[i,0], trap_poses[i,1], s=str(i), zorder=10, c="red")
    plt.plot([0, trap_lat[0][0]], [0,trap_lat[0][1]], c="black")
    plt.plot([0, trap_lat[1][0]], [0,trap_lat[1][1]], c="black")
    plt.plot([trap_lat[0][0], trap_lat[0][0] + trap_lat[1][0]], [trap_lat[0][1], trap_lat[0][1]+trap_lat[1][1]], c="black")
    plt.show()
    exit()



    frac_trap_poses = np.around(trap_poses@np.linalg.inv(trap_lat), decimals=7)
    graph = [[], []]
    for i in range(len(frac_trap_poses)):
        for j in range(len(frac_trap_poses)):
            if i == j:
                continue
            delta = frac_trap_poses[i] - frac_trap_poses[j]
            delta -= np.round(delta)
            dist = np.linalg.norm(delta @ trap_lat)
            if dist < 0.6:
                graph[0].append(i)
                graph[1].append(j)
    graph = np.array(graph)
    inds = np.argsort(graph[0])
    graph = graph[:,inds]

    return trap_poses, torch.from_numpy(graph)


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
    ## Grand potential 
    # energy = (eigenvalues*occupied).sum(dim=1)
    ## Free energy 
    T = 0.1
    energy = -T*torch.nn.functional.softplus(-eigenvalues/T).sum(dim=1)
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