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


# ---- block 6 ----
from itertools import combinations, product
from collections import deque
from math import comb

ROWS, COLS = 3, 4
CELLS = [(r, c) for r in range(ROWS) for c in range(COLS)]
GHOSTS = [(1, 1), (1, 2), (1, 3)]          # three ghosts in a row (they never move)
MOVES = [(-1, 0), (1, 0), (0, -1), (0, 1)]

def pac_step(pacs, ghosts, moves):
    """Apply one joint move. Walls (grid edge) block a move; Pacmen whose
    targets collide stay where they are. Ghosts under a Pacman are eaten."""
    pacs = list(pacs)
    target = []
    for (r, c), (dr, dc) in zip(pacs, moves):
        nr, nc = r + dr, c + dc
        target.append((nr, nc) if 0 <= nr < ROWS and 0 <= nc < COLS else (r, c))
    while len(set(target)) < len(target):              # collision: those Pacmen don't move
        clash = {t for t in target if target.count(t) > 1}
        target = [p if t in clash else t for p, t in zip(pacs, target)]
    return frozenset(target), ghosts - frozenset(target)

def pac_states(P):
    """Every legal state: P indistinguishable Pacmen + which ghosts are still alive."""
    out = []
    for pacs in combinations(CELLS, P):
        for k in range(len(GHOSTS) + 1):
            for alive in combinations(GHOSTS, k):
                if not set(pacs) & set(alive):          # no Pacman standing on a live ghost
                    out.append((frozenset(pacs), frozenset(alive)))
    return out

def pac_true_costs(P):
    """h*(s) for every state: BFS backwards from all goal states (no ghosts left)."""
    states = pac_states(P)
    succ = {s: {pac_step(sorted(s[0]), s[1], m) for m in product(MOVES, repeat=P)} for s in states}
    pred = {s: [] for s in states}
    for s in states:
        for t in succ[s]:
            pred[t].append(s)
    hstar = {s: 0 for s in states if not s[1]}
    queue = deque(hstar)
    while queue:
        t = queue.popleft()
        for s in pred[t]:
            if s not in hstar:
                hstar[s] = hstar[t] + 1
                queue.append(s)
    return states, succ, hstar

def md(a, b): return abs(a[0] - b[0]) + abs(a[1] - b[1])

def audit(P, heuristics):
    states, succ, hstar = pac_true_costs(P)
    G = len(GHOSTS)
    size = COLS * ROWS * 2 ** G if P == 1 else comb(ROWS * COLS, P) * 2 ** G
    print(f"P={P}: formula says {size} states ({len(states)} legal: no Pacman on a live ghost)")
    for name, h in heuristics:
        over = [s for s in states if h(s) > hstar[s]]
        jumps = [(s, t) for s in states for t in succ[s] if h(s) > 1 + h(t)]
        verdict = {(True, True): "both", (True, False): "admissible only",
                   (False, True): "consistent only", (False, False): "neither"}[(not over, not jumps)]
        line = f"  {name:34s} {verdict}"
        if over:
            s = max(over, key=lambda s: h(s) - hstar[s])
            line += f"  e.g. Pacmen {sorted(s[0])}, ghosts {sorted(s[1])}: h={h(s):g} > h*={hstar[s]}"
        print(line)

nearest = lambda pacs, ghosts: [min(md(p, g) for g in ghosts) for p in pacs]
audit(1, [("(ii)  sum of distances to ghosts", lambda s: sum(md(p, g) for p in s[0] for g in s[1])),
          ("(iii) #ghosts x max distance", lambda s: len(s[1]) * max([md(p, g) for p in s[0] for g in s[1]], default=0)),
          ("(iv)  #ghosts left", lambda s: len(s[1]))])
audit(3, [("(ii)  max over Pacmen of nearest", lambda s: max(nearest(s[0], s[1])) if s[1] else 0),
          ("(iii) min over Pacmen of nearest", lambda s: min(nearest(s[0], s[1])) if s[1] else 0),
          ("(iv)  #ghosts left", lambda s: len(s[1])),
          ("(v)   #ghosts left / P", lambda s: len(s[1]) / 3)])
