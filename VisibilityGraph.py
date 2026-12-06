import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MplPolygon
from shapely.geometry import LineString, Polygon
import heapq

TERRAIN_WIDTH_MM = 1159.0
TERRAIN_HEIGHT_MM = 796.0
THYMIO_SIDE = 55
SIDE_MARGIN = 35

boundary = [(0, 0),
            (TERRAIN_WIDTH_MM, 0),
            (TERRAIN_WIDTH_MM, TERRAIN_HEIGHT_MM), 
            (0, TERRAIN_HEIGHT_MM)]

# runs all of global navigation: 
#   - map formation
#   - route planning
#   - path selection
def run_global_nav(start, goal, raw_obstacles, plotting=True):
    obstacles = grow_obstacles(raw_obstacles, THYMIO_SIDE + SIDE_MARGIN)
    nodes = np.array([start, goal] + [v for ob in obstacles for v in ob])

    ax1 = ax2 = None
    if plotting:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 7))
        draw_map(ax1, obstacles, start, goal, boundary)
        draw_map(ax2, obstacles, start, goal, boundary)
        ax1.set_title("Visibility graph")
        ax2.set_title("Optimal path")

    neighbors = plot_path_options(nodes, boundary, obstacles, ax1)
    distance = map_distances(nodes)
    path, cost, explored, ops, coords = path_search(nodes, neighbors, distance)

    if plotting:
        plot_route(path, nodes, ax2)
        plt.show()
    return path, coords

# draws map of the obstacles, start, goal, and boundary
def draw_map(ax, obstacles, start, goal, boundary):
    for verts in obstacles:
        ax.add_patch(MplPolygon(verts, closed=True,
                                facecolor="lightgray", edgecolor="black"))
    ax.add_patch(MplPolygon(boundary, closed=True, fill=False, edgecolor="black"))
    ax.scatter(*start, s=80, color="green", zorder=4, label="start")
    ax.scatter(*goal, s=80, color="orange", zorder=4, label="goal")
    ax.set_aspect("equal")
    ax.autoscale_view()
    ax.legend()
    ax.set_xlabel("x")
    ax.set_ylabel("y")


# adds buffer to obstacles
def grow_obstacles(obstacles, pad):
    grown = []
    for ob in obstacles:
        poly = Polygon(ob).buffer(pad, join_style="mitre", mitre_limit=10)
        grown.append(list(poly.exterior.coords)[:-1])   # drop the repeated closing point
    return grown

# determines if a path segment is valid 
def is_visible(a, b, obstacles, boundary):
    seg = LineString([a, b])
    polys = [Polygon(v) for v in obstacles]
    bounds = Polygon(boundary)

    if not bounds.contains(seg):
        return False
    
    for poly in polys:
        # blocked if the segment cuts through the interior;
        # touching a vertex or sliding along an edge is allowed
        if seg.crosses(poly) or seg.within(poly) or seg.crosses(bounds):
            return False
    return True

# calculates distance between nodes
def map_distances(nodes):
    num_nodes = nodes.shape[0]
    distance = np.zeros((num_nodes, num_nodes))

    for i in range(num_nodes):
        for j in range(num_nodes):
            if i != j:
                distance[i, j] = np.linalg.norm(nodes[i] - nodes[j], ord=2)
            else:
                distance[i, j] = 0
    return distance 

# finds optimal path using A*
def path_search(nodes, neighbors, distance, start=0, goal=1):
    nodes = np.asarray(nodes)
    goal_pos = nodes[goal]

    def h(i):
        return float(np.linalg.norm(nodes[i] - goal_pos))

    open_heap = [(h(start), start)]    # (f, node)
    came_from = {}
    g = {start: 0.0}
    closed = set()
    explored = []
    operation_count = 0

    while open_heap:
        f, current = heapq.heappop(open_heap)
        if current in closed:
            continue                    # stale heap entry
        closed.add(current)
        explored.append(current)
        operation_count += 1

        if current == goal:
            path = [current]
            while current in came_from:
                current = came_from[current]
                path.append(current)
            path.reverse()                         # start -> goal
            path_coords = [nodes[n] for n in path]
            return path, g[goal], explored, operation_count, path_coords

        for nb in neighbors[current]:
            if nb in closed:
                continue
            tentative = g[current] + distance[current][nb]
            if tentative < g.get(nb, float("inf")):
                g[nb] = tentative
                came_from[nb] = current
                heapq.heappush(open_heap, (tentative + h(nb), nb))

    return None, float("inf"), explored, operation_count, None   # no path found

# plots the optimal route computed by A*
def plot_route(path, nodes, ax):
    for i in range(len(path) - 1):
        ax.plot([nodes[path[i], 0], nodes[path[i+1], 0]],
                [nodes[path[i], 1], nodes[path[i+1], 1]],
                color="tab:red", linewidth=1.0)

# plots all possible routes between start and goal
def plot_path_options(nodes, boundary, obstacles, ax=None):
    num_nodes = len(nodes)
    neighbors = [[] for _ in range(num_nodes)]
    for i in range(num_nodes):
        for j in range(i + 1, num_nodes):
            if is_visible(nodes[i, :], nodes[j, :], obstacles, boundary):
                neighbors[i].append(j)
                neighbors[j].append(i)
                if ax is not None:
                    ax.plot([nodes[i, 0], nodes[j, 0]],
                            [nodes[i, 1], nodes[j, 1]],
                            color="tab:blue", linewidth=0.5, alpha=0.5)
    return neighbors