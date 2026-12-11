# Chapter 3 — Robots Are Not Points: Motion Planning

Here is a puzzle you have solved a hundred times without thinking. You're carrying a long couch through a doorway. Straight on, it won't fit. So you tilt it, swing one end through, rotate, back up a little, swing again. You are not just moving a *point* from one room to the other. You're moving a whole *shape*, and the shape can turn. The set of things you can do depends on where every part of the couch is, all at once.

In the first two chapters, a "state" was a node in a graph that somebody handed us. For a real robot, nobody hands you the graph. You have a body with some shape, a room full of obstacles, and a goal pose. Where do the states come from? Where do the edges come from? How do you check that a move doesn't put a corner of the robot through a wall? That is the problem of **motion planning**, and the beautiful trick at its heart is to turn the couch back into a point, by moving to a different space where it *is* one.

## Configuration space: turning a robot into a point

### The puzzle

To describe where a robot is, completely, how many numbers do you need? A disc-shaped vacuum robot on the floor: its center $(x, y)$. Two numbers. Does its rotation matter? It's a disc, so it looks the same however it's turned, and (if it can drive in any direction) its rotation doesn't affect what it can hit. Two numbers. A rectangular box sliding on the floor: $(x, y, \theta)$, three numbers. A drone: position $(x, y, z)$ plus roll, pitch, yaw: six. A robot arm bolted to a table with seven joints: seven joint angles.

A full specification of the position of every point on the robot is called a **configuration**, written $q = (q_1, \dots, q_n)$. The set of all configurations is the **configuration space**, or **C-space**. The number $n$ is the robot's **degrees of freedom (DOF)**, the dimension of the C-space. And here's the point: a robot of *any* shape, at a particular configuration, is a single *point* $q$ in C-space. Planning a motion for the couch becomes planning a path for a point, in a space with more dimensions.

### The code

```python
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
```

```text
disc robot in the plane      DOF = 2
rigid body in 2D             DOF = 3
car (nonholonomic)           DOF = 3
rigid body in 3D (drone)     DOF = 6
Baxter arm, fixed base       DOF = 7
Spot on stairs (F24 exam)    DOF = 9
Baxter grid with  10 values per joint: 1e+07 cells
Baxter grid with 100 values per joint: 1e+14 cells
```

### What just happened

Each row is just "count the independent numbers you need." A few of these are worth a second look, because they're exam favorites.

The **car** has 3 DOF, the same as a box sliding on ice. It can't drive sideways, but that limits how it can *move* between configurations, not which configurations exist. Its C-space is still $(x, y, \theta)$. A constraint on motion like that is called **nonholonomic**.

**Spot** gets $3 + 2 + 4 = 9$: body position, the yaw and pitch it needs on stairs, and four arm joints (counting the gripper). If you argue roll matters too, you get 10. The cheat sheet's point is that you must *justify* each number. Velocity is *not* a DOF here if the robot can start and stop instantly.

The last two lines are why we'll need cleverer methods than a grid. Ten values per joint is pitifully coarse (36-degree steps!), and it's already ten million cells. At 100 values per joint it's $10^{14}$. This exponential blow-up with dimension is the **curse of dimensionality**.

<div class="trap" markdown="1">
**Watch out (exam traps)**

- A disc or omnidirectional cylinder in the plane: **2** DOF. Its $\theta$ doesn't matter, because it is symmetric and holonomic (if a tray on top must keep its orientation, it becomes 3).
- Rigid body: **3** in 2D, **6** in 3D. An $n$-joint arm: **$n$** (plus 1 if a gripper counts).
- A car is still **3**: nonholonomic constraints restrict motion, not the C-space dimension.
- Velocity is not part of the configuration if the robot can start and stop instantly.
</div>

## C-obstacles: growing the obstacles instead of the robot

### The puzzle

If the robot is a point in C-space, what do obstacles become? Simple: a **C-obstacle** is the set of configurations where the robot would overlap a real obstacle. Everything else is $C_{\text{free}}$, and a valid motion is a path that stays in $C_{\text{free}}$.

For a robot that only translates, there's a neat way to compute it. Pick a reference point on the robot (say its center). Slide the robot all around the edge of the obstacle, keeping it just touching. The reference point traces the boundary of the C-obstacle. Mathematically this is a **Minkowski sum** of the obstacle $O$ with the *reflected* robot $-A$:

$$\mathcal{CO} = O \oplus (-A) = \{\, o - a \;:\; o \in O,\ a \in A \,\}.$$

Why reflected? If the robot's point $a$ (measured from the reference) touches obstacle point $o$, then the reference sits at $q = o - a$. For a disc robot of radius $r$, the reflection doesn't change anything and the sum just **grows every obstacle by $r$**. Then you plan for a point. That's the trick we'll use for the rest of the chapter.

### The code

For convex polygons, the Minkowski sum is the convex hull of all pairwise vertex sums. Let's compute one, then *check* that it's right by testing many robot placements with an exact polygon-overlap test.

```python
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
```

```text
C-obstacle vertices: [(3, 4), (4, 3), (6, 3), (6, 6), (3, 6)]
workspace test and C-space test agree on 5000/5000 random placements
```

### What just happened

The 2x2 square obstacle became a pentagon: the square stretched by one unit to the left and one unit down, with the bottom-left corner cut diagonally. That's the triangle robot's shape, flipped. It makes sense: the robot's body extends up and to the right of its reference corner, so the *reference point* must stay a full unit away on the left and bottom sides, but can come right up to the obstacle on the top and right sides (the robot is then on the far side of its reference point from the obstacle).

Then the check: for 5000 random robot placements, "does the robot's body overlap the obstacle?" (a geometry question in the workspace) gives exactly the same answer as "is the point $q$ inside the C-obstacle?" (a point question in C-space). That's the whole content of the C-space idea in one line of output.

What if the robot can also rotate? Then the C-space is 3D, $(x, y, \theta)$, and the C-obstacle is a different polygon at every $\theta$: a twisted 3D solid. Computing that exactly gets hard fast, and in 7 dimensions for an arm it's hopeless. That's what will push us to sampling methods, which never build C-obstacles at all. They only ask, "is *this one* configuration in collision?"

<div class="algo" markdown="1">
**Algorithm card — configuration space**

1. Configuration $q = (q_1, \dots, q_n)$: everything needed to place every point of the robot. DOF $= n$.
2. C-obstacle: all $q$ where the robot overlaps an obstacle. $C_\text{free}$ = the rest.
3. Translation-only robot: $\mathcal{CO} = O \oplus (-A)$. For convex polygons, the convex hull of vertex differences.
4. Disc robot of radius $r$: grow every obstacle by $r$, then plan for a point.

$$\mathcal{CO} = O \oplus (-A) = \{o - a : o \in O,\ a \in A\}$$

Rotation adds a dimension, and C-obstacles become hard to compute explicitly.
</div>

## Our world, and the one question every planner asks

### The puzzle

From here on, our robot is a disc of radius 0.25 in a 10 by 10 room with six round obstacles. Following the trick, we grow each obstacle by 0.25 and treat the robot as a point.

Every planner in this chapter needs exactly two primitives. First: **is this configuration free?** Second: **is the straight segment between two configurations free?** The second is subtler than it sounds. The general-purpose method is to walk along the segment checking points every $\delta$ apart. That works for any robot shape, but if $\delta$ is too big, you can step right over a thin obstacle. For disc obstacles, we can be exact: compute the closest point on the segment to each obstacle center.

### The code

```python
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
```

```text
........................................
.......................####.............
.....................#########......G...
.......##########...###########.........
......############..###########.........
.....##############..#########..#####...
.....##############....####...#########.
......################.......##########.
.......##################.....#########.
..............############.....#######..
.............##############.............
.....######..##############.............
....########..####################......
...##########...####################....
...##########..........#############....
.....######............#############....
........................###########.....
..........................#######.......
....S...................................
........................................
straight line S->G free? False
pole test, delta= 1.0: sampled says free=False, exact says free=False
pole test, delta= 0.5: sampled says free=True, exact says free=False
pole test, delta=0.05: sampled says free=False, exact says free=False
```

### What just happened

The map shows $C_\text{free}$ (dots) and the grown obstacles (`#`). The straight line from `S` to `G` is blocked, so we'll actually have to plan. Look at the map carefully: there's a wide route around the top-left, and a few narrow gaps between obstacles in the middle and on the right. Keep those narrow gaps in mind.

The pole test is the classic collision-checking bug. The segment from $(1,1)$ to $(9,9)$ passes straight through a pole of radius 0.1 at $(5,5)$. With $\delta = 1$ we got lucky: one of the sample points landed exactly on $(5, 5)$. With $\delta = 0.5$, a *finer* check, the samples happen to straddle the pole, the sampled checker says "free," and the robot would drive right through it. Read that again: making $\delta$ smaller made the answer *worse*. Sampled checking is only trustworthy when $\delta$ is smaller than the thinnest obstacle (here, its diameter 0.2), which is why $\delta = 0.05$ catches it. This is the slide's question "Is this a valid edge?": both endpoints free doesn't make the edge free.

## Grids plus A\*: resolution-complete

### The puzzle

The most obvious approach: lay a grid over C-space, mark each cell free or blocked, and run A\* from Chapter 2. The states are cells, the actions are moves to neighboring cells, the costs are distances, and the heuristic is straight-line distance. Everything you already know applies.

The catch is in the word "grid." A grid only sees the world at its resolution. If a gap is narrower than a cell, the grid may not see it at all. So a grid planner is **resolution-complete**: if a path exists, it will find it *provided the resolution is fine enough*; and **resolution-optimal**: its path is the best one available on that grid.

### The code

```python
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
```

```text
cell size  2.0:    14/   25 cells free, expanded    3, path length  none
cell size  1.0:    55/  100 cells free, expanded   35, path length 17.66
cell size  0.5:   239/  400 cells free, expanded  170, path length 17.07
cell size 0.25:   914/ 1600 cells free, expanded  506, path length 16.10
cell size  0.1:  5785/10000 cells free, expanded 3440, path length 15.93
........................................
.....................****************...
........*************#########......G...
......**#########...###########.........
....**############..###########.........
...*.##############..#########..#####...
...*.##############....####...#########.
...*..################.......##########.
...*...##################.....#########.
...*..........############.....#######..
..*..........##############.............
..*..######..##############.............
..*.########..####################......
..*##########...####################....
..*##########..........#############....
..*..######............#############....
..**....................###########.....
...**.....................#######.......
....S...................................
........................................
```

### What just happened

At cell size 2, the grid is so coarse that the free cells don't connect start to goal: "no path," even though one obviously exists. That's what resolution-complete means: no guarantee at a fixed coarse resolution. At 1.0 it finds a path. As the cells shrink, the path gets shorter (closer to the true optimum) and the number of cells grows as $1/\text{res}^2$. That's 2 dimensions. In $d$ dimensions it's $1/\text{res}^d$, and you saw in the Baxter example how that goes.

Look also at the shape of the path: it's made of horizontal, vertical, and 45-degree moves, because those are the only moves a grid has. Real grid planners often post-process a path by "shortcutting" (replacing stretches with straight segments that are collision-free).

So: grids are great in low dimensions (2 or 3) when you care about path quality and can afford the cells. For an arm, we need something that doesn't fill the whole space.

<div class="algo" markdown="1">
**Algorithm card — grid planning**

1. Discretize C-space into cells of size $r$. A cell is free if its configuration is collision-free (for a disc robot: farther than $R$ from every obstacle).
2. Connect neighboring free cells (4- or 8-connected), cost = distance.
3. Run A\* with an admissible heuristic (straight-line distance).

$$\#\text{cells} = O\big((1/r)^d\big)$$

*Resolution-complete* and *resolution-optimal*. Best for low dimension ($d \le 3$). Paths are forced to align with the grid.
</div>

## Probabilistic roadmaps (PRM): sample, connect, reuse

### The puzzle

Here's a lovely observation due to Kavraki and Latombe: computing the shape of $C_\text{free}$ is very hard, but checking whether *one* configuration is free is easy. So don't build $C_\text{free}$. Just throw darts.

Scatter random configurations over the space. Throw away those in collision. Connect each surviving sample to its nearby neighbors with straight segments, keeping only the segments that are collision-free. Now you have a graph, a *roadmap*, that hopefully captures the connectivity of free space. To answer a query, connect the start and goal to the roadmap and run A\* or Dijkstra on it.

The roadmap doesn't depend on the start or the goal. Build it once, and answer as many queries as you like. That's what makes PRM a **multi-query** planner.

### The code

```python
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
```

```text
roadmap: 300 nodes, 1759 edges
query 1  S -> G          : length 16.06 via 19 roadmap nodes
query 2 (1,9) -> (9,1)   : length 13.66 via 17 roadmap nodes
.......o...****************............o
...o....o***...........###*******....o..
...o...***.....o.....#########.o****G...
.o...***#########...##########o...o.....
o...**############..###########.....o..o
oo..*##############o.#########..#####.o.
o...*##############o..o###oo..#########.
..o.*.################.......##########.
...o*..##################.oo..#########.
....*..o......############...oo#######..
....*.o.....o##############..o..o.o..o..
...**######o.##############...o........o
...*########..####################.....o
..*##########oo.####################o...
.**##########..o.o.o...#############....
..**.######....o...o...#############....
.o.**.....o..o..o..oooo.###########..o..
.o..*o........o.........o.#######.o..o.o
..o.So.........o....o...................
.ooo.....o...oo.o.........o.....o..o..o.
```

### What just happened

We threw 300 darts that landed in free space, and tried to connect each to its 10 nearest neighbors. Then we answered two completely different queries using the *same* roadmap. The second query cost almost nothing: just linking two new points and running Dijkstra. (The map shows every third roadmap node as `o`, to keep it readable.)

The path isn't the optimum: it zigzags between random samples. PRM is **probabilistically complete**: as the number of samples goes to infinity, the probability of failing to find an existing path goes to zero. But plain PRM with a fixed $k$ is not optimal, even in the limit. Variants like PRM\* grow the connection radius like $\big(\log n / n\big)^{1/d}$ and become **asymptotically optimal**.

Look at where the samples are on the map, and where the path went: around the wide top-left route. The narrow gaps in the middle and on the right are thin slivers of $C_\text{free}$, so very few random samples land inside them, and the ones that do have to connect to something on *both* sides. That's PRM's great weakness: **narrow passages**. People fight it with smarter sampling: keep samples near obstacle boundaries (Gaussian sampling), or keep a free sample only if two samples on either side of it are in collision (bridge sampling), because that's precisely what the middle of a narrow passage looks like.

<div class="algo" markdown="1">
**Algorithm card — PRM (multi-query roadmap)**

*Build:*
1. Repeat $n$ times: sample $q$ uniformly; if $q \in C_\text{free}$, add it to $V$.
2. For each $q \in V$ and each $q'$ among its $k$ nearest neighbors (or within radius $r$): if the segment $q \to q'$ is free (checked every $\delta$, or exactly), add edge $(q, q')$ with cost $\|q - q'\|$.

*Query:*
3. Connect $q_\text{start}$ and $q_\text{goal}$ to nearby roadmap nodes with free segments.
4. Run A\* or Dijkstra on the roadmap.

*Probabilistically complete. Not optimal* (PRM\* with $r \propto (\log n/n)^{1/d}$ is asymptotically optimal). Reusable across queries; scales to high dimension; struggles in narrow passages. Assumes straight-line motion is possible (holonomic).
</div>

## Rapidly-exploring random trees (RRT): grow toward the unknown

### The puzzle

PRM spends a lot of effort building a roadmap of the *whole* space. If you have one query and you want an answer fast, that's wasteful. And PRM connects samples with straight lines, which is fine for a holonomic robot but useless for a car: a car can't drive along an arbitrary straight segment that requires sliding sideways.

RRT (LaValle and Kuffner) grows a single tree from the start. Each iteration: pick a random point $q_\text{rand}$. Find the tree node nearest to it, $q_\text{near}$. Take one small step, of length at most $\eta$, from $q_\text{near}$ toward $q_\text{rand}$; that's $q_\text{new}$. If the step is collision-free, add $q_\text{new}$ with parent $q_\text{near}$. Stop when a node lands near the goal, and read the path off the parent pointers. No graph search needed.

The "step toward" part is a function called **steer**. For a point robot it's a straight line. For a car it would be "apply some steering for a moment and see where you end up." Because RRT only ever needs to go *forward* from an existing node, it handles dynamics far more naturally than PRM, which needs to connect two *given* configurations exactly (a two-point boundary value problem, as hard as planning itself).

One more trick: **goal bias**. With probability $p_\text{goal}$, use the goal itself as $q_\text{rand}$. That tugs the tree toward the goal.

### The code

```python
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
```

```text
RRT: found a path after 463 iterations, 228 tree nodes, length 19.86
.........o.....o...**o..................
..o.....o..ooo.oo*******************....
.o...o..**********o..#########.**...G...
.oo.****#########o..###########.........
...o*.############.o###########.........
o.o.*##############o.#########..#####...
..o.**#############o.o.####...#########.
...oo*################o......##########.
.....***#################.....#########.
...o..o**....o############.....o####o#..
..ooooooo***.##############o....o..o....
.o.o.o#####**##############.oo.ooo.o.o..
....########**####################.oo.o.
.o.##########***####################o.o.
.o.##########oo*oo.....#############o...
o.ooo######.oo.*..o.ooo#############o...
..oooo..oo.o****..o.o...o##########.oo..
..o.oooo.o***o..ooo..oo..o#######.o.o...
..ooS*****.oooooo..oo.o..o.oo.o.ooo..o.o
.ooo.o..o............o.oo..o.ooo.ooo..o.
```

### What just happened

The tree (the `o`s) sprawls out from `S`. It doesn't fill the space evenly; it has pushed long branches out into open regions. Eventually one branch reached within 0.5 of `G`, and the path is just the chain of parent pointers. Notice the path is jagged and long compared to the grid's: RRT returns the *first* path it finds, and that path is shaped by random samples.

Run it with a different seed and you get a different tree and a different path. And if no path exists, RRT (like PRM) never tells you so; it just keeps sampling until you stop it. In practice you set a time limit.

## Why "rapidly exploring"? The Voronoi bias

### The puzzle

Which node gets extended in each iteration? The one nearest to a uniformly random point. So the chance that node $v$ gets picked is the area of the region of space that is closer to $v$ than to any other node: $v$'s **Voronoi cell**. Nodes deep inside the tree are hemmed in by their neighbors and have small cells. Nodes on the outer edge, facing a big empty region, own huge cells. So the tree is pulled outward, into unexplored space. Let's measure it.

### The code

```python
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
```

```text
tree with 53 nodes
10% of nodes nearest the start own   1.9% of the space
10% of nodes farthest out      own  29.1% of the space
largest single Voronoi cell: 22.1% of the space (a uniform share would be 1.9%)
```

### What just happened

The outermost tenth of the tree owns about fifteen times as much of the space as the innermost tenth, so those frontier nodes are about fifteen times more likely to be extended in the next iteration. One lonely node at the edge of a big empty region owns more than a fifth of the whole room by itself. That's the Voronoi bias, measured. It's why RRT explores so "rapidly": it automatically pours effort into the biggest unexplored regions, without anyone telling it where they are.

Be careful about what this does *not* say. It's not "leaves are equally likely to be extended" (cell sizes vary hugely). And it's not that nodes near the start have few children: they've existed the longest, so they've had the most chances to get picked, and they tend to have *more* children.

## Goal bias: how much is too much?

### The puzzle

The Voronoi bias pulls the tree toward empty space, which is not the same as pulling it toward the goal. Goal bias adds that second pull. So why not crank it up? If sampling the goal 5% of the time is good, isn't 50% better? Let's try it, averaging over 20 random seeds so we aren't fooled by one lucky run.

### The code

```python
print("goal bias   mean iterations   median   mean path length   (20 seeds each)")
for bias in (0.0, 0.05, 0.2, 0.5):
    its, lengths = [], []
    for seed in range(20):
        path, it, _ = rrt(np.random.default_rng(seed), goal_bias=bias)
        its.append(it); lengths.append(path_length(path))
    print(f"   {bias:4.2f}       {np.mean(its):8.1f}       {np.median(its):6.1f}       {np.mean(lengths):6.2f}")
```

```text
goal bias   mean iterations   median   mean path length   (20 seeds each)
   0.00          614.2        614.5        20.65
   0.05          508.8        472.0        20.04
   0.20          563.2        553.5        20.19
   0.50          733.1        695.5        19.68
```

### What just happened

A little goal bias helps: the tree occasionally lunges straight at the goal, and in open space that lunge often succeeds. But too much hurts. With $p_\text{goal} = 0.5$, half of all iterations try to extend toward the goal from whichever node is closest to it, and when that node is stuck behind an obstacle, the extension is blocked again and again. Those iterations are wasted, and the tree explores less. In a world with narrow passages, heavy goal bias keeps pushing the tree into the wall.

Notice also that sampling the goal repeatedly *does* help RRT, because the goal is a target the tree steers toward. For PRM, adding the goal as a sample many times is pointless: one copy in the roadmap is as good as a hundred.

<div class="algo" markdown="1">
**Algorithm card — RRT (single-query tree)**

1. Tree $T = \{q_\text{start}\}$.
2. Repeat:
   1. $q_\text{rand} \leftarrow q_\text{goal}$ with probability $p_\text{goal}$, else a uniform sample.
   2. $q_\text{near} \leftarrow$ nearest node of $T$ to $q_\text{rand}$.
   3. $q_\text{new} \leftarrow \mathrm{steer}(q_\text{near}, q_\text{rand}, \eta)$.
   4. If the edge $q_\text{near} \to q_\text{new}$ is free: add $q_\text{new}$ with parent $q_\text{near}$.
   5. If $\|q_\text{new} - q_\text{goal}\| \le \varepsilon$: return the path by following parents.

$$q_\text{new} = q_\text{near} + \min\!\Big(\eta,\ \|q_\text{rand} - q_\text{near}\|\Big)\,\frac{q_\text{rand} - q_\text{near}}{\|q_\text{rand} - q_\text{near}\|}$$

*Probabilistically complete. Not optimal* (converges to a suboptimal path with probability 1). Doesn't detect infeasibility. Single-query. Handles dynamics via steer. Voronoi bias drives exploration.
</div>

## RRT\*: two small changes that buy optimality

### The puzzle

Here's a theorem from Karaman and Frazzoli that sounds paradoxical: if you keep running plain RRT forever, the cost of its best path converges, with probability one, to something *worse* than optimal. More samples don't help. Why? Because once a node is attached to its parent, that connection is never reconsidered. The tree's early, random, zigzag structure is frozen in place.

RRT\* fixes this with two extra steps each time a new node arrives:

1. **Choose parent.** Instead of automatically attaching $q_\text{new}$ to $q_\text{near}$, look at all tree nodes within a radius $r$, and attach it to the one that gives the *lowest cost-to-come* (the cost from the start through that node to $q_\text{new}$), as long as the edge is free.
2. **Rewire.** Then look at those same neighbors again, and for each one ask: "would *you* be cheaper to reach if you went through $q_\text{new}$?" If yes, change its parent to $q_\text{new}$.

The tree keeps reorganizing itself into a better and better tree of shortest paths.

### The code

```python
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
```

```text
iterations:           250     500    1000    2000    4000
RRT  best cost:      none   19.93   19.93   19.93   19.93
RRT* best cost:      none   17.33   15.31   15.03   14.97
(for reference: grid A* at cell size 0.1 found 15.93)
```

### What just happened

Both runs use the same random seed and the same steering. Plain RRT finds a path around iteration 500 and then its best cost *never changes*, no matter how many more samples it draws. It's stuck with its first tree.

RRT\* finds its first path at about the same time, and it's already better, because choose-parent has been smoothing the tree all along. Then the cost keeps falling as iterations go by. With enough samples it even beats our fine grid, because it isn't restricted to 45-degree moves. That's **asymptotic optimality**: as the number of samples goes to infinity, the cost converges to the optimum.

The price: each iteration now does a neighborhood search and several extra collision checks, so RRT\* is slower per iteration. (We used a fixed radius $r = 1$. The theory says to shrink it like $r_n = \gamma\,(\log n / n)^{1/d}$: big enough that the tree stays connected, small enough that the work per iteration stays manageable.)

<div class="algo" markdown="1">
**Algorithm card — RRT\***

Same as RRT, but after computing a free $q_\text{new}$:

1. $Q_\text{near} \leftarrow$ tree nodes within radius $r$ of $q_\text{new}$.
2. **Choose parent:** $q_\text{parent} = \arg\min_{q \in Q_\text{near},\ \text{edge free}} \big[\mathrm{cost}(q) + \|q - q_\text{new}\|\big]$.
3. **Rewire:** for each $q \in Q_\text{near}$: if $\mathrm{cost}(q_\text{new}) + \|q_\text{new} - q\| < \mathrm{cost}(q)$ and the edge is free, set parent$(q) = q_\text{new}$ (and update the subtree's costs).

$$r_n = \gamma \left(\frac{\log n}{n}\right)^{1/d}$$

*Probabilistically complete* and *asymptotically optimal*. More work per iteration than RRT.
</div>

## Which planner, when?

Here's how I'd summarize the guarantees, from strongest to weakest:

- **Complete**: always finds a path if one exists, and reports failure otherwise. Exact methods like cell decomposition and visibility graphs. Practical only in low dimension with simple geometry.
- **Resolution-complete** (and resolution-optimal): grid + A\*. Complete if the grid is fine enough.
- **Probabilistically complete**: the probability of failing (when a path exists) goes to 0 as samples go to infinity. PRM and RRT. Neither can prove a path doesn't exist.
- **Asymptotically optimal**: the path cost converges to optimal as samples go to infinity. PRM\* and RRT\*.

| | Grid + A\* | PRM | RRT | RRT\* |
|---|---|---|---|---|
| Guarantee | resolution-complete, resolution-optimal | probabilistically complete | probabilistically complete | prob. complete, asymptotically optimal |
| Queries | one per search | many (reuse the roadmap) | single | single |
| After building | search the grid | graph search on roadmap | trace parents back | trace parents back |
| Dimension | low ($\le 3$) | high is fine | high is fine | high is fine |
| Dynamics | hard | hard (needs exact connections) | natural, via steer | via steer (rewiring needs exact connections) |
| Weak spot | curse of dimensionality | narrow passages | jagged, suboptimal paths | slower per iteration |

And some rules of thumb, in the spirit of the exam:

- **Narrow corridor, single query** → RRT (the tree can creep down the corridor one step at a time).
- **Open space with scattered obstacles, many queries** → PRM (build once, query cheaply).
- **Maze with many alternative routes** → PRM (the roadmap captures many routes; RRT is acceptable if you justify it).
- **Low dimension and path quality matters** → grid + A\*.
- **Want good paths from a sampling planner** → RRT\* (or PRM\*).
- **Goal completely enclosed** → infeasible, and *no* sampling planner will tell you. It just runs until you stop it.

<div class="world" markdown="1">
**Out in the world**

- **Industrial and research manipulators** — The Open Motion Planning Library (OMPL), used by MoveIt for ROS robot arms, provides PRM, RRT, RRT\*, and many variants. A 6- or 7-joint arm is exactly the high-dimensional case where sampling wins over grids.
- **Autonomous driving** — Teams in the DARPA Urban Challenge used sampling-based and lattice planners; MIT's entry used a closed-loop RRT variant that steered with a vehicle model, which is the "handle dynamics via steer" advantage in action.
- **Mobile robots and vacuums** — Planar robots with 2 or 3 DOF commonly plan on grid costmaps with obstacles inflated by the robot's radius, exactly our "grow by $r$" trick (the ROS navigation stack's costmap has an explicit inflation layer).
- **Computational biology** — PRM-style roadmaps have been used to explore protein and ligand motions, where the "robot" is a molecule with many torsional degrees of freedom.
</div>

<div class="trap" markdown="1">
**Watch out (exam traps)**

- PRM and RRT are **probabilistically complete**, not complete, and **not optimal**. Neither detects infeasibility.
- **Goal bias:** sampling the goal more than once **never helps PRM** (true) but **does help RRT**. More goal bias: faster in open space, worse coverage and success in narrow passages.
- **Voronoi bias:** a node's chance of extension is proportional to its Voronoi cell volume. Leaves are *not* equally likely to be extended. Nodes near the start tend to have *more* children (they've existed longest).
- Different random seeds give different RRT paths. RRT keeps sampling after reaching the goal unless you stop it.
- Connecting to the **farthest** node instead of the nearest makes long edges that hit obstacles more often: the valid-extension rate drops. It's not "more uniform" and not optimal.
- Grids are resolution-complete; cost grows like $(1/r)^d$. Use for low dimension.
- Edge validity: both endpoints free does not make the edge free; check every $\delta$ (smaller than the thinnest obstacle) or exactly.
</div>

## Recitation workout: which PRM is optimal, and who can fly the plan?

Recitation 3 adds two refinements to this chapter that are easy to get wrong on an exam. Let's settle both with code.

### The puzzle, part 1: "PRM" is really two algorithms

The lecture's PRM recipe says "sample, connect nearby samples, query", and leaves the connection rule open. The *original* PRM paper had an extra rule: **don't add an edge between two nodes that are already in the same connected component.** That sounds thrifty. If there's already a path between them, why spend a collision check? The *simplified* PRM (**sPRM**, as Karaman and Frazzoli call it) drops that rule: it tests *every* pair of samples within radius $r$ and keeps every free edge.

Here's the question. Both are probabilistically complete. But as $n \to \infty$, does the best path on the roadmap approach the true shortest path? Think about it before you run the code. The thrifty rule means the roadmap can never contain a cycle.

### The code

```python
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
```

```text
   n   original PRM (skip same component)   sPRM (keep every free edge)
  250      249 edges, length 19.78             1479 edges, length 15.74
 1000      999 edges, length 21.18            24724 edges, length 15.23
 2500     2499 edges, length 25.59           154405 edges, length 14.96
```

### What just happened

Look at the edge counts on the left: exactly $n - 1$ every time. The skip-same-component rule builds a **tree** (a spanning tree once everything is connected). A tree has exactly one route between any two nodes, and that route is whatever zigzag the random insertion order happened to produce. More samples don't fix it; here the path even got *longer* (19.8, 21.2, 25.6). Nothing pulls the tree toward short routes, so the one route it offers is just whatever chain of small hops the insertion order produced. Same disease as plain RRT: early connections are frozen and shortcuts are thrown away.

The sPRM roadmap keeps the cycles, the shortcuts. Its path length falls steadily, 15.7, 15.2, 15.0, toward the same optimum RRT\* was approaching. That's **asymptotic optimality**:

$$\lim_{n\to\infty} \Pr\big(|c_n - c^*| > \epsilon\big) = 0 \quad \text{for every } \epsilon > 0,$$

where $c_n$ is the best cost found with $n$ samples. The price shows in the right column too: with a fixed radius, the number of edges grows like $n^2$ (154,405 edges for 2,500 nodes). That's the reason for PRM\*: shrink $r$ like $(\log n/n)^{1/d}$ so each node keeps only about $\log n$ neighbors, and you keep asymptotic optimality at far lower cost. (And the $k$-nearest PRM we built earlier, with a fixed $k$, is *not* asymptotically optimal.) So when the lecture's table puts an optimality checkmark next to "PRM", read it as sPRM/PRM\*, not the original component-skipping PRM.

| Algorithm | Prob. complete | Asymp. optimal | Queries |
|---|---|---|---|
| PRM (original, skip same component) | yes | no | multi |
| sPRM (all pairs within $r$) / PRM\* | yes | yes | multi |
| RRT | yes | no | single |
| RRT\* | yes | yes | single |

### The puzzle, part 2: a quadrotor and a fixed-wing plane

Same warehouse, two aircraft (treat our 2D room as a slice of the sky). The recitation asks a string of yes/no questions. Configuration space first: both are rigid bodies in 3D, so **6** dimensions, $(x, y, z, \text{roll}, \text{pitch}, \text{yaw})$. Remember, C-space asks which poses exist, not how you can move between them.

Then: will PRM or RRT *eventually* find a plan each vehicle can actually fly? Here's the physics that matters.

- The **quadrotor** can hover, stop, yaw in place, and fly off in a new direction. It has no real limit on which direction it moves next (only bounded acceleration, which we can mostly ignore). People call that **quasiholonomic**. A path made of straight segments is fine: stop at each corner, turn, go.
- The **fixed-wing** plane can't stop or hover, can't slide sideways, and has a minimum turning radius. A sharp corner in a path needs an infinite turn rate. That's a **differential (nonholonomic) constraint**.

PRM's local planner just checks "is the straight segment free?" It never asks "can the vehicle fly this segment?" RRT's steer function can do better: instead of drawing a line, it *simulates* an admissible control, so every edge is flyable by construction. Let's model the plane as $\dot x = v\cos\theta$, $\dot y = v\sin\theta$, $\dot\theta = \omega$ with $|\omega| \le 1$, and compare.

### The code

```python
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
```

```text
PRM path (query 1): 19 corners, sharpest heading jump 53 deg
  quadrotor: stop, yaw, go -> flyable.  fixed-wing: a jump needs an infinite turn rate -> not flyable
kinodynamic RRT: reached goal after 1162 iterations, 358 tree nodes, 33 edges, flight time 19.8
  turn rate needed along the whole flown path: 1.00 rad/s (limit 1.00)
........****........******..............
......***..*********...###**********....
......*..............#########......G...
.....**##########...###########.........
.....*############..###########.........
....**#############..#########..#####...
...**##############....####...#########.
..*...################.......##########.
..*....##################.....#########.
..***.........############.....#######..
....*********##############.............
.....######.*##############.............
....########**####################......
...##########**.####################....
...##########.*........#############....
.....######.***........#############....
.........****...........###########.....
....*****.................#######.......
....S...................................
........................................
```

### What just happened

First, our old PRM path from query 1. It has 19 corners, the sharpest a 53-degree kink. The quadrotor shrugs: stop, yaw 53 degrees, continue. The fixed-wing can't do it, because turning 53 degrees in zero time is an infinite turn rate. So PRM (any PRM, with a straight-line local planner) will eventually find a **kinematically** feasible path for both aircraft, and that path is also **dynamically** feasible for the quadrotor, but **not** for the fixed-wing.

Then the kinodynamic RRT. Its steer doesn't draw lines. It takes the nearest node, which now has a heading as well as a position, tries five turn rates between $-1$ and $1$ for 0.6 seconds each, simulates the flight, collision-checks the *whole simulated trajectory* (not just the endpoint), and keeps whichever one ends nearest the random sample. Every edge is a piece of real flight. We then rebuilt the entire flown path and measured the turn rate it requires: exactly the limit, 1.00 rad/s, never more. Notice the path in the picture is smooth, with long arcs instead of kinks. That's what "RRT handles dynamics through steer" really means: if steer only proposes feasible edges, any root-to-leaf path is executable, for the quadrotor *and* the fixed-wing.

Why can't PRM just use the same trick? Because PRM has to connect two *given* configurations, $(x, y, \theta)$ to $(x', y', \theta')$. For the plane, that's a **two-point boundary value problem**: find a control that starts exactly here and ends exactly there. In general that's as hard as the planning problem itself. RRT only needs to roll forward from a node and land *somewhere* useful, which is easy. (Designing a steer that lands *exactly* on a target is the hard version, which is why "generating an efficient steer function is as hard as any planning problem" is a true statement.)

So the recitation's answers, in one breath: C-space 6; PRM eventually finds kinematically feasible plans for both (yes) and dynamically feasible plans for the quadrotor (yes) but not the fixed-wing (no); RRT with a dynamics-aware steer finds dynamically feasible plans for both (yes, yes). True statements: "PRM is efficient because the roadmap can be reused" (multi-query) and "an efficient steer for RRT is as hard as any planning problem". False: the RRT tree is easily reused (it's rooted at one start), and "steer is easy". "Gaussian sampling is efficient because it samples near obstacles" is a distractor: Gaussian sampling's point is to put samples near obstacle boundaries so narrow passages get covered, not query reuse or steering.

<div class="algo" markdown="1">
**Algorithm card — sPRM and kinodynamic RRT**

*sPRM:* $V \leftarrow n$ free samples; for every $v \in V$ and every $u \in \mathrm{Near}(v, r)\setminus\{v\}$: if $\mathrm{CollisionFree}(v, u)$, add edges $(v,u),(u,v)$. Keep edges even inside one component. Query: connect start and goal, run Dijkstra/A\*.

*Kinodynamic RRT:* as RRT, but $x_\text{new}$ is the state reached by simulating $\dot x = f(x, u)$ from $x_\text{nearest}$ with an admissible $u$ (chosen to head toward $x_\text{rand}$) for a time $\Delta t$; collision-check the *entire* simulated trajectory.

$$\text{Prob. complete: } \Pr(\text{solution found after } n \text{ samples}) \to 1 \qquad \text{Asymp. optimal: } \Pr(|c_n - c^*| > \epsilon) \to 0$$

Original PRM: prob. complete, not asymptotically optimal. sPRM, PRM\*, RRT\*: both. RRT: complete in probability only. None of them can prove infeasibility.
</div>

<div class="trap" markdown="1">
**Watch out (recitation traps)**

- "No solution found after $n$ samples" proves nothing. No fixed sample budget guarantees success.
- Original PRM skips edges inside a component: a forest, frozen routes, **not** asymptotically optimal. sPRM keeps them: asymptotically optimal (but $O(n^2)$ edges with fixed $r$).
- C-space dimension ignores dynamics: quadrotor and fixed-wing are both 6-D; a car is still 3-D.
- PRM's straight-line local planner ignores kinodynamic constraints: fine for holonomic or quasiholonomic robots (quadrotor), wrong for a fixed-wing or a car.
- RRT with a dynamically feasible steer (forward-simulating admissible controls) yields executable paths for any vehicle. Exact steering to a target is a two-point BVP, as hard as planning.
</div>

## The whole chapter on one napkin

- A configuration $q$ pins down every point of the robot; DOF = dimension of C-space. Disc in the plane: 2. Rigid body: 3 (2D), 6 (3D). Arm: number of joints. Car: still 3.
- C-obstacle $= O \oplus (-A)$. For a disc robot: grow obstacles by its radius, then plan for a point.
- Every sampling planner needs only two primitives: "is this $q$ free?" and "is this segment free?".
- Grid + A\*: resolution-complete and resolution-optimal; cost explodes like $(1/r)^d$.
- PRM: sample, connect $k$-nearest with free edges, then graph-search. Multi-query, high-dimension friendly, hates narrow passages.
- RRT: nearest node, steer a step toward a random sample, add if free. Single-query, handles dynamics, Voronoi bias makes it explore; goal bias helps in moderation.
- PRM and RRT: probabilistically complete, not optimal, can't prove infeasibility.
- RRT\*: choose the cheapest parent within $r$, then rewire neighbors through the new node. Asymptotically optimal.
- Original PRM (skip edges within a component) builds a tree: not asymptotically optimal. sPRM keeps every free edge within $r$: asymptotically optimal.
- Quadrotor (quasiholonomic) can fly PRM's straight segments; a fixed-wing can't. RRT with a steer that simulates admissible controls gives flyable plans for both.
