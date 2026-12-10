def get_triangles_and_graph(L):
    triangles, graph_edges = [], []

    for cell, (i, k, jk, j) in enumerate(get_rhombi(L).tolist()):
        triangles.extend([(i, k, j), (j, k, jk)])

        y, x = divmod(cell, L)
        prev_x = y*L+(x-1)%L
        prev_y = ((y-1)%L)*L+x

        a = 2*cell
        for neighbor_cell in (cell, prev_x, prev_y):
            b = 2*neighbor_cell+1
            graph_edges.extend([(a, b), (b, a)])

    return torch.tensor(triangles), torch.tensor(graph_edges).T.contiguous()


def get_rhombi(L):
    sites = torch.arange(L*L).reshape(L, L)
    next_x = sites.roll(-1, dims=1)
    next_y = sites.roll(-1, dims=0)
    next_xy = next_y.roll(-1, dims=1)
    return torch.stack((sites, next_y, next_xy, next_x), dim=-1).reshape(-1, 4)
rhombi = get_rhombi(L)
rhombus_graph = edges[0]


def get_shape_graph(L, n):
    if n < 0:
        raise ValueError("n must be nonnegative")

    if n == 0:
        coords = torch.cartesian_prod(torch.arange(L), torch.arange(L)).flip(1).double()
        return centroid_edges(coords, L), torch.arange(L*L).reshape(-1, 1)

    if (2*L*L)%n:
        raise ValueError(f"Order {n} cannot tile the {2*L*L} elementary triangles of an L={L} lattice")

    cells_per_block = n//2 if n%2 == 0 else n
    width = max(w for w in range(1, L+1) if w*w <= cells_per_block
                and L%w == 0 and cells_per_block%w == 0 and L%(cells_per_block//w) == 0)
    height = cells_per_block//width

    triangles = []
    for y in range(height):
        for x in range(width):
            triangles.extend([
                [(x, y), (x, y+1), (x+1, y)],
                [(x+1, y), (x, y+1), (x+1, y+1)],
            ])

    templates = []
    for start in range(0, len(triangles), n):
        vertices = [point for tri in triangles[start:start+n] for point in tri]
        corners = list(dict.fromkeys(vertices))
        center = [sum(p[d] for p in vertices)/len(vertices) for d in (0, 1)]
        if n == 2:
            corners = [(0, 0), (0, 1), (1, 1), (1, 0)]
        templates.append((corners, center))

    indices, centers = [], []
    for y in range(0, L, height):
        for x in range(0, L, width):
            for corners, (cx, cy) in templates:
                sites = [((y+dy)%L)*L+(x+dx)%L for dx, dy in corners]
                indices.append(list(dict.fromkeys(sites)))
                centers.append(((x+cx)%L, (y+cy)%L))

    edge_index = centroid_edges(torch.tensor(centers, dtype=torch.float64), L)
    return edge_index, torch.tensor(indices, dtype=torch.long)


from itertools import product


def centroid_edges(centers, L):
    basis = centers.new_tensor([[1, 0], [0.5, 3**0.5/2]])
    positions = centers@basis
    distances = positions.new_full((len(positions), len(positions)), float("inf"))

    for dx, dy in product((-1, 0, 1), repeat=2):
        shift = centers.new_tensor([dx*L, dy*L])@basis
        distances = torch.minimum(distances, torch.cdist(positions, positions+shift))

    distances.fill_diagonal_(float("inf"))
    nearest = distances.amin(dim=1, keepdim=True)
    connected = distances.isfinite()&torch.isclose(distances, nearest)
    return (connected|connected.T).nonzero().T.contiguous()


def tiled_shape_graph(L, tiles, cell=(1, 1)):
    dx, dy = cell
    if L%dx or L%dy:
        raise ValueError("The tile cell must divide the periodic lattice")

    origins = torch.cartesian_prod(torch.arange(0, L, dy), torch.arange(0, L, dx)).flip(1)
    corners = (origins[:, None, None, :]+torch.tensor(tiles)).flatten(0, 1)
    centers = corners.double().mean(dim=1).remainder(L)
    x, y = corners.remainder(L).unbind(dim=-1)
    return y*L+x, centroid_edges(centers, L)

triangles, triangle_graph = tiled_shape_graph(L, [
    [(0, 0), (0, 1), (1, 0)],
    [(1, 0), (0, 1), (1, 1)],
])

rhombi, rhombus_graph = tiled_shape_graph(L, [
    [(0, 0), (0, 1), (1, 1), (1, 0)],
])

shapes = [None, triangles, rhombi]
graphs = [edges[0], triangle_graph, rhombus_graph]
pred_E = model(spins, shapes, graphs, order=2)


### Latest general purpose shape graph builder
def get_shape_graph(L, n):
    if n < 0:
        raise ValueError("n must be nonnegative")

    if n == 0:
        coords = torch.cartesian_prod(torch.arange(L), torch.arange(L)).flip(1).double()
        return centroid_edges(coords, L), torch.arange(L*L).reshape(-1, 1)

    if (2*L*L)%n:
        raise ValueError(f"Order {n} cannot tile the {2*L*L} elementary triangles of an L={L} lattice")

    cells_per_block = n//2 if n%2 == 0 else n
    width = max(w for w in range(1, L+1) if w*w <= cells_per_block
                and L%w == 0 and cells_per_block%w == 0 and L%(cells_per_block//w) == 0)
    height = cells_per_block//width

    triangles = []
    for y in range(height):
        for x in range(width):
            triangles.extend([
                [(x, y), (x, y+1), (x+1, y)],
                [(x+1, y), (x, y+1), (x+1, y+1)],
            ])

    templates = []
    for start in range(0, len(triangles), n):
        vertices = [point for tri in triangles[start:start+n] for point in tri]
        corners = list(dict.fromkeys(vertices))
        center = [sum(p[d] for p in vertices)/len(vertices) for d in (0, 1)]
        if n == 2:
            corners = [(0, 0), (0, 1), (1, 1), (1, 0)]
        templates.append((corners, center))

    indices, centers = [], []
    for y in range(0, L, height):
        for x in range(0, L, width):
            for corners, (cx, cy) in templates:
                sites = [((y+dy)%L)*L+(x+dx)%L for dx, dy in corners]
                indices.append(list(dict.fromkeys(sites)))
                centers.append(((x+cx)%L, (y+cy)%L))

    edge_index = centroid_edges(torch.tensor(centers, dtype=torch.float64), L)
    return edge_index, torch.tensor(indices, dtype=torch.long)