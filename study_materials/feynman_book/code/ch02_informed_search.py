"""Runnable code for ch02_informed_search of the PADM Feynman-style book.
All code blocks from the chapter, in order. Run: python ch02_informed_search.py"""
# ---- block 1 ----
import heapq
from itertools import count

class Node:
    def __init__(self, state, parent=None, g=0):
        self.state, self.parent, self.g = state, parent, g
    def path(self):
        n, out = self, []
        while n is not None:
            out.append(n.state)
            n = n.parent
        return out[::-1]

def best_first(problem, priority):
    """Graph search that always pops the node with the smallest priority(node).
    Goal test on POP. Returns (goal node or None, list of expanded states)."""
    tie = count()                                  # FIFO tie-breaking
    start = Node(problem.start)
    frontier = [(priority(start), next(tie), start)]
    closed, expanded = set(), []
    while frontier:
        _, _, node = heapq.heappop(frontier)
        if node.state in closed:
            continue                               # stale duplicate: skip
        closed.add(node.state)
        if problem.is_goal(node.state):
            return node, expanded
        expanded.append(node.state)
        for nxt, cost in problem.successors(node.state):
            if nxt not in closed:
                child = Node(nxt, node, node.g + cost)
                heapq.heappush(frontier, (priority(child), next(tie), child))
    return None, expanded

class GridMap:
    """4-connected grid parsed from ASCII art. '#' = wall, S = start, G = goal."""
    def __init__(self, art):
        self.rows = art.strip("\n").splitlines()
        self.walls = set()
        for r, row in enumerate(self.rows):
            for c, ch in enumerate(row):
                if ch == "#": self.walls.add((r, c))
                if ch == "S": self.start = (r, c)
                if ch == "G": self.goal = (r, c)
    def is_goal(self, s):
        return s == self.goal
    def successors(self, s):
        r, c = s
        for nxt in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
            if nxt not in self.walls:
                yield nxt, 1                       # every step costs 1
    def manhattan(self, s):
        return abs(s[0] - self.goal[0]) + abs(s[1] - self.goal[1])
    def show(self, path, expanded):
        grid = [list(row) for row in self.rows]
        for (r, c) in expanded:
            if grid[r][c] == ".": grid[r][c] = "o"     # o = expanded
        for (r, c) in path:
            if grid[r][c] in ".o": grid[r][c] = "*"    # * = on the returned path
        print("\n".join("".join(row) for row in grid))

WAREHOUSE = """
######################
#........##....#.#.###
#..##..............#.#
#.....#........###..##
##S......#.#.#...#..##
####....##..#.##..G#.#
#.#.....#.#....#.....#
#.#....#..#..#.#....##
#.#...##.....#.......#
######################
"""
world = GridMap(WAREHOUSE)
h = world.manhattan
for name, prio in [("UCS    f=g  ", lambda n: n.g),
                   ("Greedy f=h  ", lambda n: h(n.state)),
                   ("A*     f=g+h", lambda n: n.g + h(n.state))]:
    node, expanded = best_first(world, prio)
    print(f"{name}: path cost {node.g:2d}, expanded {len(expanded):2d}")


# ---- block 2 ----
for name, prio in [("GREEDY", lambda n: h(n.state)),
                   ("A*", lambda n: n.g + h(n.state))]:
    node, expanded = best_first(world, prio)
    print(f"{name}: cost {node.g}   (* = path, o = expanded but not on path)")
    world.show(node.path(), expanded)


# ---- block 3 ----
class EdgeProblem:
    """A small graph given as a list of (u, v, cost) edges."""
    def __init__(self, edges, start, goal, directed=False):
        self.start, self.goal, self.adj = start, goal, {}
        for u, v, c in edges:
            self.adj.setdefault(u, []).append((v, c))
            self.adj.setdefault(v, [])
            if not directed:
                self.adj[v].append((u, c))
    def is_goal(self, s):
        return s == self.goal
    def successors(self, s):
        return self.adj[s]

def astar_tree(problem, h):
    """A* TREE search: no closed set, a state may be expanded many times."""
    tie, start = count(), Node(problem.start)
    frontier = [(h[start.state], next(tie), start)]
    while frontier:
        _, _, node = heapq.heappop(frontier)
        if problem.is_goal(node.state):
            return node
        for nxt, cost in problem.successors(node.state):
            child = Node(nxt, node, node.g + cost)
            heapq.heappush(frontier, (child.g + h[nxt], next(tie), child))

# The lecture's classic: admissible but NOT consistent (h drops by 3 across the
# edge A -> C, which only costs 1).
edges = [("S", "A", 1), ("S", "B", 1), ("A", "C", 1), ("B", "C", 2), ("C", "G", 3)]
h_bad = {"S": 2, "A": 4, "B": 1, "C": 1, "G": 0}
prob = EdgeProblem(edges, "S", "G", directed=True)

node, expanded = best_first(prob, lambda n: n.g + h_bad[n.state])
print("A* graph search:", "-".join(node.path()), "cost", node.g, " expanded", expanded)
node = astar_tree(prob, h_bad)
print("A* tree  search:", "-".join(node.path()), "cost", node.g)


# ---- block 4 ----
def true_costs(problem):
    """h*(n) for every n: Dijkstra from the goal over REVERSED edges."""
    rev = {s: [] for s in problem.adj}
    for u in problem.adj:
        for v, c in problem.adj[u]:
            rev[v].append((u, c))
    dist, pq = {problem.goal: 0}, [(0, problem.goal)]
    while pq:
        d, v = heapq.heappop(pq)
        if d > dist[v]:
            continue
        for u, c in rev[v]:
            if d + c < dist.get(u, float("inf")):
                dist[u] = d + c
                heapq.heappush(pq, (d + c, u))
    return dist

def check(problem, h):
    hstar = true_costs(problem)
    admissible = all(0 <= h[n] <= hstar.get(n, float("inf")) for n in h)
    bad_edges = [(u, v) for u in problem.adj for v, c in problem.adj[u] if h[u] > c + h[v]]
    return admissible, not bad_edges and h[problem.goal] == 0, bad_edges

def consistent_range(problem, h, B):
    """Interval of h(B) values that keep h consistent (all other h fixed)."""
    lo, hi = 0, float("inf")
    for X, c in problem.adj[B]:                     # edge B -> X:  h(B) <= c + h(X)
        hi = min(hi, c + h[X])
    for u in problem.adj:                           # edge X -> B:  h(X) <= c + h(B)
        for v, c in problem.adj[u]:
            if v == B:
                lo = max(lo, h[u] - c)
    return lo, hi

print("lecture example: admissible=%s consistent=%s violated=%s" % check(prob, h_bad))

# The F25 exam shape: B has neighbors A (h=10, c=1), C (h=9, c=1), D (h=7, c=5).
# We give each neighbor a direct road to G so the h values are exact.
f25 = EdgeProblem([("B", "A", 1), ("B", "C", 1), ("B", "D", 5),
                   ("A", "G", 10), ("C", "G", 9), ("D", "G", 7)], "B", "G")
h25 = {"A": 10, "C": 9, "D": 7, "G": 0, "B": None}
for X, c in f25.adj["B"]:
    print(f"  neighbor {X}: h={h25[X]:2d}, c={c}  ->  {h25[X] - c} <= h(B) <= {h25[X] + c}")
print("consistent range for h(B):", consistent_range(f25, h25, "B"),
      "  admissible range: (0, %d)" % true_costs(f25)["B"])

# F24-style directed triangle: A->B (2), B->G (3), A->G (6). Try several (h(A), h(B)).
f24 = EdgeProblem([("A", "B", 2), ("B", "G", 3), ("A", "G", 6)], "A", "G", directed=True)
for hA, hB in [(4, 1), (5, 4), (4, 3), (5, 2)]:
    adm, con, _ = check(f24, {"A": hA, "B": hB, "G": 0})
    print(f"  h=({hA},{hB}): admissible={adm!s:5}  consistent={con}")


# ---- block 5 ----
import random

GOAL8 = (1, 2, 3, 4, 5, 6, 7, 8, 0)          # flat tuple, 0 = blank
GOAL_POS = {tile: divmod(i, 3) for i, tile in enumerate(GOAL8)}

class Puzzle:
    def __init__(self, start):
        self.start = start
    def is_goal(self, s):
        return s == GOAL8
    def successors(self, s):
        i = s.index(0); r, c = divmod(i, 3)
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            if 0 <= r + dr < 3 and 0 <= c + dc < 3:
                j = (r + dr) * 3 + (c + dc)
                t = list(s); t[i], t[j] = t[j], t[i]
                yield tuple(t), 1

def h_zero(s):       return 0
def h_misplaced(s):  return sum(1 for i, t in enumerate(s) if t and t != GOAL8[i])
def h_manhattan(s):
    return sum(abs(i // 3 - GOAL_POS[t][0]) + abs(i % 3 - GOAL_POS[t][1])
               for i, t in enumerate(s) if t)

def scramble(k, rng):
    """Random walk of k moves from the goal (so the puzzle is solvable)."""
    s, prev = GOAL8, None
    for _ in range(k):
        options = [t for t, _ in Puzzle(s).successors(s) if t != prev]
        prev, s = s, rng.choice(options)
    return s

rng = random.Random(0)
starts = [scramble(30, rng) for _ in range(5)]
print("heuristic            avg expanded   solution lengths")
for name, hf, w in [("h = 0 (UCS)", h_zero, 1), ("misplaced tiles", h_misplaced, 1),
                    ("Manhattan", h_manhattan, 1),
                    ("max(misplaced, Manh.)", lambda s: max(h_misplaced(s), h_manhattan(s)), 1),
                    ("weighted A*, w=2", h_manhattan, 2)]:
    lengths, total = [], 0
    for s in starts:
        node, expanded = best_first(Puzzle(s), lambda n: n.g + w * hf(n.state))
        lengths.append(node.g); total += len(expanded)
    print(f"{name:22s} {total / len(starts):10,.0f}     {lengths}")
