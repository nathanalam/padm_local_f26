"""Runnable code for ch01_search of the PADM Feynman-style book.
All code blocks from the chapter, in order. Run: python ch01_search.py"""
# ---- block 1 ----
# A tiny weighted, directed state-space graph.
# GRAPH[s] maps each successor of s to the cost of the edge s -> successor.
GRAPH = {
    "S": {"d": 3, "e": 9, "p": 1},
    "a": {},
    "b": {"a": 2},
    "c": {"a": 2},
    "d": {"b": 1, "c": 8, "e": 2},
    "e": {"h": 8, "r": 2},
    "f": {"c": 3, "G": 2},
    "h": {"p": 4, "q": 4},
    "p": {"q": 15},
    "q": {},
    "r": {"f": 1},
    "G": {},
}

class GraphProblem:
    """The four ingredients of a search problem, wrapped up in one object."""
    def __init__(self, graph, start, goal):
        self.graph, self.start, self.goal = graph, start, goal

    def is_goal(self, s):                 # the goal test
        return s == self.goal

    def successors(self, s):              # the successor function
        # Returns a list of (action, next_state, step_cost) triples.
        return [(f"{s}->{t}", t, c) for t, c in self.graph[s].items()]

problem = GraphProblem(GRAPH, "S", "G")
print("start:", problem.start, " goal test on G:", problem.is_goal("G"))
for triple in problem.successors("S"):
    print("  successor of S:", triple)


# ---- block 2 ----
from math import comb, prod

def num_states(factors):
    """factors: dict name -> number of values that thing can take.
    The state count is simply the product."""
    return prod(factors.values())

world      = {"pacman cell": 120, "dots": 2**30, "ghost cells": 12**2, "facing": 4}
pathing    = {"pacman cell": 120}
eat_dots   = {"pacman cell": 120, "dots": 2**30}
print(f"world states       : {num_states(world):,}")
print(f"pathing states     : {num_states(pathing):,}")
print(f"eat-all-dots states: {num_states(eat_dots):,}")

# A delivery robot: 5x5 grid on 2 floors, battery level 0..C-1, P packages.
# Each package is either delivered or not (2^P). Separately, the robot may be
# carrying at most K of the P packages: the number of such subsets is
# C(P,0) + C(P,1) + ... + C(P,K).
P, K, C = 3, 2, 4
carry_sets = sum(comb(P, k) for k in range(K + 1))
robot = {"cell": 5 * 5 * 2, "battery": C, "delivered": 2**P, "carrying": carry_sets}
print("carrying subsets with P=3, K=2:", carry_sets)
print(f"delivery-robot states: {num_states(robot):,}  = {' x '.join(map(str, robot.values()))}")


# ---- block 3 ----
import heapq
from collections import deque
from itertools import count

class Node:
    """A node is a PLAN: a state plus the path (via parent links) that reached it."""
    def __init__(self, state, parent=None, action=None, g=0):
        self.state, self.parent, self.action, self.g = state, parent, action, g
        self.depth = 0 if parent is None else parent.depth + 1

    def path(self):
        n, states = self, []
        while n is not None:
            states.append(n.state)
            n = n.parent
        return states[::-1]

class Stack:                      # DFS: last in, first out
    def __init__(self): self.items = []
    def push(self, node): self.items.append(node)
    def pop(self): return self.items.pop()
    def __len__(self): return len(self.items)

class Queue:                      # BFS: first in, first out
    def __init__(self): self.items = deque()
    def push(self, node): self.items.append(node)
    def pop(self): return self.items.popleft()
    def __len__(self): return len(self.items)

class PriorityQueue:              # UCS: smallest key first (key = g by default)
    def __init__(self, key=lambda node: node.g):
        self.heap, self.key, self.tie = [], key, count()
    def push(self, node):         # the counter breaks ties first-in-first-out
        heapq.heappush(self.heap, (self.key(node), next(self.tie), node))
    def pop(self): return heapq.heappop(self.heap)[2]
    def __len__(self): return len(self.heap)

def search(problem, frontier, graph_search=True, max_expansions=100_000):
    """Generic search. The frontier's pop order IS the algorithm."""
    frontier.push(Node(problem.start))
    closed = set()                       # states already expanded (graph search)
    expanded = 0
    while len(frontier) > 0:
        node = frontier.pop()
        if graph_search:
            if node.state in closed:     # a cheaper/earlier copy was already expanded
                continue
            closed.add(node.state)
        if problem.is_goal(node.state):  # goal test when a node is POPPED
            return node, expanded
        if expanded == max_expansions:
            return None, expanded        # give up (protects tree search from loops)
        expanded += 1
        for action, nxt, cost in problem.successors(node.state):
            if not (graph_search and nxt in closed):
                frontier.push(Node(nxt, node, action, node.g + cost))
    return None, expanded                # frontier empty: no solution exists

def report(name, result):
    node, expanded = result
    if node is None:
        print(f"{name:4s} no solution found, expanded {expanded}")
    else:
        print(f"{name:4s} path {'-'.join(node.path()):14s} cost {node.g:3}  "
              f"steps {node.depth}  expanded {expanded}")

report("DFS", search(problem, Stack()))
report("BFS", search(problem, Queue()))
report("UCS", search(problem, PriorityQueue()))


# ---- block 4 ----
class GridProblem:
    """An open W x H grid, 4-connected, unit step costs, no walls."""
    MOVES = {"U": (0, -1), "D": (0, 1), "L": (-1, 0), "R": (1, 0)}
    def __init__(self, W, H, start, goal):
        self.W, self.H, self.start, self.goal = W, H, start, goal
    def is_goal(self, s):
        return s == self.goal
    def successors(self, s):
        out = []
        for a, (dx, dy) in self.MOVES.items():
            x, y = s[0] + dx, s[1] + dy
            if 0 <= x < self.W and 0 <= y < self.H:
                out.append((a, (x, y), 1))
        return out

grid = GridProblem(4, 4, (0, 0), (3, 3))
for name, make in [("BFS", Queue), ("DFS", Stack)]:
    for gs in (True, False):
        node, n = search(grid, make(), graph_search=gs, max_expansions=100_000)
        kind = "graph" if gs else "tree "
        if node:
            print(f"{name} {kind} search: steps {node.depth:2d}, expanded {n:6d}")
        else:
            print(f"{name} {kind} search: gave up after {n} expansions")

# The diamond-chain quiz: how many distinct paths (search-tree leaves)
# does a chain of k diamonds have, versus how many states?
for k in (1, 5, 10, 20):
    print(f"{k:2d} diamonds: {3 * k + 1:3d} states, {2**k:>9,} root-to-end paths")


# ---- block 5 ----
def depth_limited(problem, node, limit, stats, on_path):
    """Recursive DFS that refuses to go deeper than `limit` more steps."""
    if problem.is_goal(node.state):
        return node
    if limit == 0:
        return None
    stats["expanded"] += 1
    for action, nxt, cost in problem.successors(node.state):
        if nxt in on_path:            # cheap cycle check: don't revisit a state on THIS path
            continue
        on_path.add(nxt)
        found = depth_limited(problem, Node(nxt, node, action, node.g + cost),
                              limit - 1, stats, on_path)
        on_path.discard(nxt)
        if found:
            return found
    return None

def iterative_deepening(problem, max_depth=50):
    stats = {"expanded": 0}
    for limit in range(max_depth + 1):
        found = depth_limited(problem, Node(problem.start), limit, stats, {problem.start})
        if found:
            return found, stats["expanded"], limit
    return None, stats["expanded"], None

node, n, limit = iterative_deepening(problem)
print(f"IDS on the graph: path {'-'.join(node.path())}, cost {node.g}, "
      f"found at limit {limit}, total expanded {n}")

# The lecture's arithmetic: b = 10, solution at depth d = 5.
b, d = 10, 5
bfs_nodes = sum(b**k for k in range(1, d + 1))
ids_nodes = sum((d + 1 - k) * b**k for k in range(1, d + 1))
print(f"BFS generates {bfs_nodes:,} nodes; IDS generates {ids_nodes:,} "
      f"({ids_nodes / bfs_nodes - 1:.1%} more)")


# ---- block 6 ----
GOAL8 = ((1, 2, 3), (4, 5, 6), (7, 8, 0))

class PuzzleProblem:
    def __init__(self, start, goal=GOAL8):
        self.start, self.goal = start, goal
    def is_goal(self, s):
        return s == self.goal
    def successors(self, s):
        cells = [list(row) for row in s]
        r, c = next((i, j) for i in range(3) for j in range(3) if s[i][j] == 0)
        out = []
        for a, (dr, dc) in {"up": (-1, 0), "down": (1, 0),
                            "left": (0, -1), "right": (0, 1)}.items():
            nr, nc = r + dr, c + dc
            if 0 <= nr < 3 and 0 <= nc < 3:
                new = [row[:] for row in cells]
                new[r][c], new[nr][nc] = new[nr][nc], new[r][c]   # slide the tile
                out.append((a, tuple(map(tuple, new)), 1))
        return out

# Exhaustive BFS from the goal: how many states are reachable at all?
seen, frontier = {GOAL8}, deque([GOAL8])
while frontier:
    s = frontier.popleft()
    for _, t, _ in PuzzleProblem(GOAL8).successors(s):
        if t not in seen:
            seen.add(t)
            frontier.append(t)
print(f"reachable 8-puzzle states: {len(seen):,} (9!/2 = {362880 // 2:,})")

start8 = ((4, 1, 3), (7, 2, 6), (0, 5, 8))   # 6 moves from the goal
puzzle = PuzzleProblem(start8)
for name, run in [("BFS", lambda: search(puzzle, Queue())),
                  ("UCS", lambda: search(puzzle, PriorityQueue())),
                  ("DFS", lambda: search(puzzle, Stack(), max_expansions=200_000))]:
    node, n = run()
    print(f"{name}: solution length {node.depth:5d}, expanded {n:6d}")
node, n, limit = iterative_deepening(puzzle)
print(f"IDS: solution length {node.depth:5d}, expanded {n:6d} (summed over all limits)")
