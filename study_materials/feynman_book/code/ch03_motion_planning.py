"""Runnable code for ch03_motion_planning of the PADM Feynman-style book.
All code blocks from the chapter, in order. Run: python ch03_motion_planning.py"""
# ---- block 1 ----
def dof(parts):
    """DOF = dimension of C-space = total number of independent numbers."""
    return sum(parts.values())

robots = {
    "disc robot in the plane":     {"x, y": 2},
    "rigid body in 2D":            {"x, y": 2, "theta": 1},
    "car (nonholonomic)":          {"x, y": 2, "theta": 1},
    "rigid body in 3D (drone)":    {"x, y, z": 3, "roll, pitch, yaw": 3},
    "Baxter arm, fixed base":      {"joints s0 s1 e0 e1 w0 w1 w2": 7},
    "Spot on stairs (F24 exam)":   {"x, y, z": 3, "yaw, pitch": 2,
                                    "shoulder, elbow, wrist, gripper": 4},
}
for name, parts in robots.items():
    print(f"{name:28s} DOF = {dof(parts)}")

# The curse of dimensionality: grid a 7-DOF arm with k values per joint.
for k in (10, 100):
    print(f"Baxter grid with {k:3d} values per joint: {k**7:.0e} cells")


# ---- block 2 ----
import random

def convex_hull(pts):
    """Andrew's monotone chain. Returns the hull vertices counter-clockwise."""
    pts = sorted(set(pts))
    def half(points):
        h = []
        for p in points:
            while len(h) >= 2 and ((h[-1][0] - h[-2][0]) * (p[1] - h[-2][1])
                                   - (h[-1][1] - h[-2][1]) * (p[0] - h[-2][0])) <= 0:
                h.pop()
            h.append(p)
        return h
    lower, upper = half(pts), half(reversed(pts))
    return lower[:-1] + upper[:-1]

def c_obstacle(obstacle, robot):
    """O (+) (-A): obstacle vertices minus robot vertices (robot given relative to its reference)."""
    return convex_hull([(ox - ax, oy - ay) for ox, oy in obstacle for ax, ay in robot])

def overlap(P, Q):
    """Separating-axis test for two convex polygons."""
    for poly in (P, Q):
        for i in range(len(poly)):
            (x1, y1), (x2, y2) = poly[i], poly[(i + 1) % len(poly)]
            nx, ny = y2 - y1, x1 - x2                      # an edge normal
            a = [nx * x + ny * y for x, y in P]
            b = [nx * x + ny * y for x, y in Q]
            if max(a) < min(b) or max(b) < min(a):
                return False                               # found a separating axis
    return True

def inside_convex(q, poly):
    return all((x2 - x1) * (q[1] - y1) - (y2 - y1) * (q[0] - x1) >= 0
               for (x1, y1), (x2, y2) in zip(poly, poly[1:] + poly[:1]))

square_obstacle = [(4, 4), (6, 4), (6, 6), (4, 6)]
triangle_robot = [(0, 0), (1, 0), (0, 1)]       # reference point = its right-angle corner
CO = c_obstacle(square_obstacle, triangle_robot)
print("C-obstacle vertices:", CO)

random.seed(0)
agree = 0
for _ in range(5000):
    q = (random.uniform(2, 8), random.uniform(2, 8))
    placed = [(q[0] + ax, q[1] + ay) for ax, ay in triangle_robot]   # robot body at q
    agree += overlap(placed, square_obstacle) == inside_convex(q, CO)
print(f"workspace test and C-space test agree on {agree}/5000 random placements")


# ---- block 3 ----
import math, heapq
import numpy as np

SIZE, ROBOT_R = 10.0, 0.25
START, GOAL = (1.0, 1.0), (9.0, 9.0)
OBSTACLES = [(3.0, 7.0, 1.5), (5.0, 4.6, 1.5), (7.4, 2.6, 1.4),
             (2.0, 3.2, 1.0), (6.3, 8.0, 1.1), (8.6, 6.2, 1.0)]   # (x, y, radius)
# C-obstacles: grow each obstacle by the robot's radius, then the robot is a point.
C_OBST = np.array([(x, y, r + ROBOT_R) for x, y, r in OBSTACLES])

def point_free(q, obst=C_OBST):
    x, y = q
    if not (0 <= x <= SIZE and 0 <= y <= SIZE):
        return False
    return bool((((obst[:, :2] - (x, y)) ** 2).sum(1) > obst[:, 2] ** 2).all())

def segment_free(p, q, obst=C_OBST):
    """Exact test for disc obstacles: closest point on segment p-q to each center."""
    p, q = np.asarray(p, float), np.asarray(q, float)
    if not (point_free(p, obst) and point_free(q, obst)):
        return False                       # the room is convex: endpoints inside => segment inside
    d = q - p
    L2 = d @ d
    t = np.clip(((obst[:, :2] - p) @ d) / L2, 0, 1) if L2 > 0 else np.zeros(len(obst))
    closest = p + t[:, None] * d
    return bool((((closest - obst[:, :2]) ** 2).sum(1) > obst[:, 2] ** 2).all())

def segment_free_sampled(p, q, delta, obst=C_OBST):
    """The general method: check points every delta along the segment."""
    n = max(1, math.ceil(math.dist(p, q) / delta))
    return all(point_free((p[0] + (q[0] - p[0]) * k / n, p[1] + (q[1] - p[1]) * k / n), obst)
               for k in range(n + 1))

def path_length(path):
    return sum(math.dist(a, b) for a, b in zip(path, path[1:]))

def render(path=(), dots=(), cols=40, rows=20):
    """ASCII map: # = C-obstacle, o = sample/tree node, * = path."""
    g = [["." if point_free((SIZE * (c + 0.5) / cols, SIZE * (rows - 0.5 - r) / rows)) else "#"
          for c in range(cols)] for r in range(rows)]
    def mark(p, ch):
        c = min(cols - 1, int(p[0] / SIZE * cols))
        r = min(rows - 1, int((SIZE - p[1]) / SIZE * rows))
        g[r][c] = ch
    for p in dots:
        mark(p, "o")
    for a, b in zip(path, path[1:]):
        n = max(1, int(math.dist(a, b) / 0.1))
        for k in range(n + 1):
            mark((a[0] + (b[0] - a[0]) * k / n, a[1] + (b[1] - a[1]) * k / n), "*")
    mark(START, "S"); mark(GOAL, "G")
    print("\n".join("".join(row) for row in g))

render()
print("straight line S->G free?", segment_free(START, GOAL))
thin = np.array([[5.0, 5.0, 0.1]])              # a thin pole in an empty room
for delta in (1.0, 0.5, 0.05):
    print(f"pole test, delta={delta:4}: sampled says free={segment_free_sampled((1, 1), (9, 9), delta, thin)}"
          f", exact says free={segment_free((1, 1), (9, 9), thin)}")


# ---- block 4 ----
def grid_astar(res):
    """8-connected grid over C-space, A* with the Euclidean heuristic."""
    n = int(SIZE / res)
    center = lambda c: ((c[0] + 0.5) * res, (c[1] + 0.5) * res)
    cell = lambda p: (min(n - 1, int(p[0] / res)), min(n - 1, int(p[1] / res)))
    free = {(i, j) for i in range(n) for j in range(n) if point_free(center((i, j)))}
    s, g = cell(START), cell(GOAL)
    h = lambda c: math.dist(center(c), center(g))
    frontier, parent, closed, expanded = [(h(s), 0.0, s, None)], {}, set(), 0
    while frontier:
        f, gc, c, par = heapq.heappop(frontier)
        if c in closed:
            continue
        closed.add(c); parent[c] = par
        if c == g:                                   # goal test on pop
            path = []
            while c is not None:
                path.append(center(c)); c = parent[c]
            return [START] + path[::-1] + [GOAL], expanded, len(free), n * n
        expanded += 1
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                d = (c[0] + di, c[1] + dj)
                if d != c and d in free and d not in closed and segment_free(center(c), center(d)):
                    g2 = gc + res * math.hypot(di, dj)
                    heapq.heappush(frontier, (g2 + h(d), g2, d, c))
    return None, expanded, len(free), n * n

for res in (2.0, 1.0, 0.5, 0.25, 0.1):
    path, expanded, nfree, ncells = grid_astar(res)
    length = f"{path_length(path):5.2f}" if path else " none"
    print(f"cell size {res:4}: {nfree:5d}/{ncells:5d} cells free, expanded {expanded:4d}, path length {length}")
grid_path = grid_astar(0.25)[0]
render(grid_path)


# ---- block 5 ----
def build_prm(n, k, rng):
    """Roadmap construction: n free samples, each connected to its k nearest neighbors."""
    V = []
    while len(V) < n:
        q = rng.uniform(0, SIZE, 2)
        if point_free(q):                     # discard samples in collision
            V.append(q)
    V = np.array(V)
    adj = {i: {} for i in range(n)}
    for i in range(n):
        dist = np.linalg.norm(V - V[i], axis=1)
        for j in np.argsort(dist)[1:k + 1]:   # skip index 0: that's i itself
            j = int(j)
            if j not in adj[i] and segment_free(V[i], V[j]):   # discard edges in collision
                adj[i][j] = adj[j][i] = float(dist[j])
    return V, adj

def prm_query(V, adj, k, start, goal):
    """Link start and goal into the roadmap, then run Dijkstra (UCS)."""
    pts = np.vstack([V, start, goal])
    S, G = len(V), len(V) + 1
    graph = {i: dict(e) for i, e in adj.items()}
    graph[S], graph[G] = {}, {}
    for idx, q in ((S, start), (G, goal)):
        dist = np.linalg.norm(V - np.asarray(q), axis=1)
        for j in np.argsort(dist)[:k]:
            if segment_free(q, V[int(j)]):
                graph[idx][int(j)] = graph[int(j)][idx] = float(dist[j])
    best, parent, frontier = {S: 0.0}, {S: None}, [(0.0, S)]
    while frontier:
        d, u = heapq.heappop(frontier)
        if u == G:                             # goal test on pop
            path = []
            while u is not None:
                path.append(tuple(pts[u])); u = parent[u]
            return path[::-1]
        if d > best[u]:
            continue
        for v, w in graph[u].items():
            if d + w < best.get(v, math.inf):
                best[v], parent[v] = d + w, u
                heapq.heappush(frontier, (d + w, v))
    return None

rng = np.random.default_rng(0)
V, adj = build_prm(300, 10, rng)
print(f"roadmap: {len(V)} nodes, {sum(len(e) for e in adj.values()) // 2} edges")
p1 = prm_query(V, adj, 10, START, GOAL)
p2 = prm_query(V, adj, 10, (1.0, 9.0), (9.0, 1.0))      # second query, same roadmap
print(f"query 1  S -> G          : length {path_length(p1):.2f} via {len(p1) - 2} roadmap nodes")
print(f"query 2 (1,9) -> (9,1)   : length {path_length(p2):.2f} via {len(p2) - 2} roadmap nodes")
render(p1, dots=[tuple(v) for v in V[::3]])


# ---- block 6 ----
def steer(q_near, q_rand, eta):
    d = np.linalg.norm(q_rand - q_near)
    return q_rand.copy() if d <= eta else q_near + (q_rand - q_near) * (eta / d)

def rrt(rng, goal_bias=0.05, eta=0.5, tol=0.5, max_iter=5000):
    goal = np.array(GOAL)
    nodes, parent = [np.array(START)], [-1]
    for it in range(1, max_iter + 1):
        q_rand = goal if rng.random() < goal_bias else rng.uniform(0, SIZE, 2)
        i = int(np.argmin(np.linalg.norm(np.array(nodes) - q_rand, axis=1)))   # nearest node
        q_new = steer(nodes[i], q_rand, eta)
        if segment_free(nodes[i], q_new):
            nodes.append(q_new); parent.append(i)
            if np.linalg.norm(q_new - goal) <= tol and segment_free(q_new, goal):
                path, j = [GOAL], len(nodes) - 1          # trace parent pointers back
                while j != -1:
                    path.append(tuple(nodes[j])); j = parent[j]
                return path[::-1], it, nodes
    return None, max_iter, nodes

path, iters, nodes = rrt(np.random.default_rng(3))
print(f"RRT: found a path after {iters} iterations, {len(nodes)} tree nodes, length {path_length(path):.2f}")
render(path, dots=[tuple(q) for q in nodes])


# ---- block 7 ----
rng = np.random.default_rng(7)
tree = np.array([tuple(q) for q in rrt(rng, max_iter=150)[2]])     # an early, small tree
samples = rng.uniform(0, SIZE, (20000, 2))
owner = np.argmin(((samples[:, None, :] - tree[None, :, :]) ** 2).sum(-1), axis=1)
share = np.bincount(owner, minlength=len(tree)) / len(samples)      # Voronoi cell areas
dist_from_start = np.linalg.norm(tree - np.array(START), axis=1)
order = np.argsort(dist_from_start)
tenth = max(1, len(tree) // 10)
print(f"tree with {len(tree)} nodes")
print(f"10% of nodes nearest the start own {share[order[:tenth]].sum():6.1%} of the space")
print(f"10% of nodes farthest out      own {share[order[-tenth:]].sum():6.1%} of the space")
print(f"largest single Voronoi cell: {share.max():.1%} of the space "
      f"(a uniform share would be {1 / len(tree):.1%})")


# ---- block 8 ----
print("goal bias   mean iterations   median   mean path length   (20 seeds each)")
for bias in (0.0, 0.05, 0.2, 0.5):
    its, lengths = [], []
    for seed in range(20):
        path, it, _ = rrt(np.random.default_rng(seed), goal_bias=bias)
        its.append(it); lengths.append(path_length(path))
    print(f"   {bias:4.2f}       {np.mean(its):8.1f}       {np.median(its):6.1f}       {np.mean(lengths):6.2f}")


# ---- block 9 ----
def rrt_plan(rng, n_iter, star, eta=0.5, radius=1.0, goal_bias=0.05, tol=0.5, report=()):
    """RRT (star=False) or RRT* (star=True). Returns the best goal cost at each `report` iteration."""
    nodes = np.zeros((n_iter + 1, 2)); nodes[0] = START
    parent, cost, children, n = [-1], [0.0], [set()], 1
    goal, out = np.array(GOAL), []
    for it in range(1, n_iter + 1):
        q_rand = goal if rng.random() < goal_bias else rng.uniform(0, SIZE, 2)
        i = int(np.argmin(np.linalg.norm(nodes[:n] - q_rand, axis=1)))
        q_new = steer(nodes[i], q_rand, eta)
        if segment_free(nodes[i], q_new):
            best_p, best_c = i, cost[i] + float(np.linalg.norm(q_new - nodes[i]))
            if star:                                   # (1) choose the cheapest parent nearby
                dn = np.linalg.norm(nodes[:n] - q_new, axis=1)
                near = [int(j) for j in np.nonzero(dn <= radius)[0]]
                for j in near:
                    if cost[j] + dn[j] < best_c and segment_free(nodes[j], q_new):
                        best_p, best_c = j, cost[j] + float(dn[j])
            k = n; n += 1
            nodes[k] = q_new; parent.append(best_p); cost.append(best_c); children.append(set())
            children[best_p].add(k)
            if star:                                   # (2) rewire neighbors through q_new
                for j in near:
                    if best_c + dn[j] < cost[j] - 1e-12 and segment_free(q_new, nodes[j]):
                        children[parent[j]].discard(j); parent[j] = k; children[k].add(j)
                        delta, stack = best_c + dn[j] - cost[j], [j]
                        while stack:                   # the whole subtree gets cheaper
                            u = stack.pop(); cost[u] += delta; stack.extend(children[u])
        if it in report:                               # best path to the goal so far
            d = np.linalg.norm(nodes[:n] - goal, axis=1)
            c = [cost[j] + d[j] for j in np.nonzero(d <= tol)[0] if segment_free(nodes[j], goal)]
            out.append(min(c) if c else None)
    return out

checkpoints = (250, 500, 1000, 2000, 4000)
print("iterations:      " + "".join(f"{c:>8d}" for c in checkpoints))
for star in (False, True):
    costs = rrt_plan(np.random.default_rng(1), 4000, star, report=checkpoints)
    print(("RRT* best cost:  " if star else "RRT  best cost:  ")
          + "".join(f"{c:8.2f}" if c else "    none" for c in costs))
print(f"(for reference: grid A* at cell size 0.1 found {path_length(grid_astar(0.1)[0]):.2f})")


# ---- block 10 ----
def build_roadmap(V, r, skip_same_component):
    """Connect every pair of samples within radius r by a free straight edge.
    skip_same_component=True is the ORIGINAL PRM rule (never join two nodes that are
    already connected); False is the simplified sPRM (Karaman & Frazzoli), which keeps them."""
    n = len(V)
    comp = list(range(n))                        # union-find over connected components
    def find(i):
        while comp[i] != i:
            comp[i] = comp[comp[i]]; i = comp[i]
        return i
    adj = {i: {} for i in range(n)}
    D = np.linalg.norm(V[:, None, :] - V[None, :, :], axis=2)
    for i in range(n):
        for j in np.argsort(D[i]):
            j = int(j)
            if j == i or j in adj[i]:
                continue
            if D[i, j] > r:
                break
            if skip_same_component and find(i) == find(j):
                continue                         # original PRM: a path already exists, skip
            if segment_free(V[i], V[j]):
                adj[i][j] = adj[j][i] = float(D[i, j])
                comp[find(i)] = find(j)
    return adj

print("   n   original PRM (skip same component)   sPRM (keep every free edge)")
for n in (250, 1000, 2500):
    rng = np.random.default_rng(5)
    V = []
    while len(V) < n:
        q = rng.uniform(0, SIZE, 2)
        if point_free(q):
            V.append(q)
    V = np.array(V)
    row = []
    for skip in (True, False):
        adj = build_roadmap(V, 1.2, skip)
        path = prm_query(V, adj, 10, START, GOAL)
        edges = sum(len(e) for e in adj.values()) // 2
        row.append(f"{edges:6d} edges, length {path_length(path):5.2f}")
    print(f"{n:5d}   {row[0]:31s}      {row[1]}")


# ---- block 11 ----
def corner_turns(path):
    """Heading change (degrees) at each interior vertex of a piecewise-straight path."""
    out = []
    for a, b, c in zip(path, path[1:], path[2:]):
        h1 = math.atan2(b[1] - a[1], b[0] - a[0])
        h2 = math.atan2(c[1] - b[1], c[0] - b[0])
        out.append(abs(math.degrees((h2 - h1 + math.pi) % (2 * math.pi) - math.pi)))
    return out

def fly(x, y, th, omega, T, v=1.0, steps=8):
    """Forward-simulate the fixed-wing model  x' = v cos th, y' = v sin th, th' = omega."""
    pts, dt = [(x, y)], T / steps
    for _ in range(steps):
        x += v * math.cos(th) * dt; y += v * math.sin(th) * dt; th += omega * dt
        pts.append((x, y))
    return pts, (x, y, th)

def kinodynamic_rrt(rng, w_max=1.0, T=0.6, tol=0.6, max_iter=20000):
    """RRT whose steer only proposes FLYABLE edges: try a few admissible turn rates
    |omega| <= w_max for time T and keep the one that ends closest to the sample."""
    nodes, parent, ctrl = [(START[0], START[1], math.pi / 4)], [-1], [0.0]
    xy = np.zeros((max_iter + 1, 2)); xy[0] = START
    for it in range(1, max_iter + 1):
        q_rand = np.array(GOAL) if rng.random() < 0.05 else rng.uniform(0, SIZE, 2)
        i = int(np.argmin(np.linalg.norm(xy[:len(nodes)] - q_rand, axis=1)))
        best = None
        for omega in np.linspace(-w_max, w_max, 5):
            pts, end = fly(*nodes[i], omega, T)
            ok = all(segment_free(p, q) for p, q in zip(pts, pts[1:]))   # check the WHOLE trajectory
            d = math.dist(end[:2], q_rand)
            if ok and (best is None or d < best[0]):
                best = (d, end, omega)
        if best is None:
            continue
        nodes.append(best[1]); parent.append(i); ctrl.append(best[2]); xy[len(nodes) - 1] = best[1][:2]
        if math.dist(best[1][:2], GOAL) <= tol:
            path, j = [], len(nodes) - 1
            while j != -1:
                path.append(j); j = parent[j]
            return path[::-1], nodes, parent, ctrl, it
    return None, nodes, parent, ctrl, max_iter

turns = corner_turns(p1)
print(f"PRM path (query 1): {len(turns)} corners, sharpest heading jump {max(turns):.0f} deg")
print("  quadrotor: stop, yaw, go -> flyable.  fixed-wing: a jump needs an infinite turn rate -> not flyable")
path_ids, nodes, kparent, ctrl, iters = kinodynamic_rrt(np.random.default_rng(2))
traj = [START]                                      # rebuild the flown trajectory, edge by edge
for j in path_ids[1:]:
    traj += fly(*nodes[kparent[j]], ctrl[j], 0.6)[0][1:]
def max_turn_rate(pts, dt):
    """Largest heading change between consecutive straight pieces, divided by the time step."""
    return max(math.radians(t) for t in corner_turns(pts)) / dt
print(f"kinodynamic RRT: reached goal after {iters} iterations, {len(nodes)} tree nodes, "
      f"{len(path_ids) - 1} edges, flight time {0.6 * (len(path_ids) - 1):.1f}")
print(f"  turn rate needed along the whole flown path: {max_turn_rate(traj, 0.6 / 8):.2f} rad/s (limit 1.00)")
render([nodes[j][:2] for j in path_ids])
