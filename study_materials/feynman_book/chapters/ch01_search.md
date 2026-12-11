# Chapter 1 — Getting from Here to There: Search

Suppose I drop you in a city you have never seen, hand you a paper map, and say: "Get to the train station." You would not start walking at random. You would sit down with the map and *try things in your head*. "If I go down this street, then I reach that square, then from the square I can take..." You are building little imagined futures and checking whether any of them ends at the station.

That is all search is. A machine that plans ahead does exactly what you did with the map: it imagines sequences of actions, follows each one forward using a model of how the world responds, and stops when one of those imagined futures satisfies the goal. The whole art is in *which* future to imagine next. Do you follow one street as far as it goes? Do you look at everything one block away, then everything two blocks away? Do you always extend the cheapest route found so far? Those three choices are, respectively, depth-first search, breadth-first search, and uniform-cost search, and the surprising thing I want to show you is that they are *the same program* with a different kind of waiting line plugged in.

## What is a search problem, really?

### The puzzle

Before we can search we have to say precisely what we are searching over. A course on autonomy is full of robots, and a robot's "world" has an enormous amount of detail in it: the color of the walls, the temperature, where every crumb on the floor is. A planner cannot carry all that around, and it does not need to. So the first thing to learn is to throw away everything that does not matter.

Here is the question to ask yourself: *what do I need to know to decide which actions are legal, and to decide whether I've won?* Whatever you need for that goes in the **state**. Nothing else does. If you are path-planning Pacman to a spot, the state is just his $(x, y)$. If he has to eat every dot, you need his position *and* one yes/no bit per dot, because the goal test ("are all dots eaten?") depends on them.

A **search problem** is then four things:

- a **state space** (the set of states you just decided on),
- a **successor function**: from state $s$, which actions are available, which state each one leads to, and what each costs,
- a **start state**,
- a **goal test**: a yes/no function on states.

A **solution** is a sequence of actions (a *plan*) that takes the start state to a state that passes the goal test.

### The code

Let's build the smallest interesting example: a directed graph with weighted edges, in the spirit of the little graph in the lecture slides. The states are letters, the start is `S`, the goal is `G`.

```python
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
```

```text
start: S  goal test on G: True
  successor of S: ('S->d', 'd', 3)
  successor of S: ('S->e', 'e', 9)
  successor of S: ('S->p', 'p', 1)
```

### What just happened

Nothing clever yet, and that is the point. The problem object doesn't know anything about *how* to search. It only answers two questions: "is this a goal?" and "what can I do from here, where does it take me, and what does it cost?" Every algorithm in this chapter and the next talks to the problem only through those two functions. If you can write `is_goal` and `successors` for your robot, you can hand it to any of them.

## Counting states: the product of everything that changes

### The puzzle

How big is a state space? This is an exam favorite, and there's one rule that answers nearly all of it: **the number of states is the product of the number of values of each thing that changes.** A factor that never changes (the walls, where the stairs are, where the charger is, which cell is the goal) contributes a factor of 1. It's part of the *problem*, not the *state*.

Think about Pacman in the lecture example: 120 positions he could stand on, 30 dots that can each be eaten or not, 12 positions for each of 2 ghosts, and 4 directions he could be facing. The full *world* state is all of that multiplied together. But for the pathing problem, only his position matters. For eat-all-dots, position and the dot bits matter, but not the ghosts or his facing direction.

### The code

```python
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
```

```text
world states       : 74,217,034,874,880
pathing states     : 120
eat-all-dots states: 128,849,018,880
carrying subsets with P=3, K=2: 7
delivery-robot states: 11,200  = 50 x 4 x 8 x 7
```

### What just happened

The arithmetic is trivial; the *thinking* is the part that earns points. Three habits:

1. **Only count what changes and matters.** A charger location is fixed: factor 1, exponent 0. If the goal is "deliver the packages," the robot's paint color is irrelevant: drop it.
2. **Don't count the same information twice.** A package the robot is carrying is wherever the robot is. Its location is not a separate factor.
3. **Separate facts get separate factors.** "Which packages have been delivered" and "which am I carrying right now" are different questions, so they multiply. With $P=3$ and a carrying limit $K=2$, the carrying factor is $\binom{3}{0}+\binom{3}{1}+\binom{3}{2} = 1+3+3 = 7$, not $2^3 = 8$, because carrying all three is illegal.

There's a sibling question: the **branching factor** $b$, the maximum number of actions available in any state. "Maximum" means you go find the *worst* state. But be careful with features that can't happen together: if a stair cell never has a charger on it, then "climb" and "recharge" never both apply, and you shouldn't add them both. And a toggle (like "open/close the gripper") is a single action from any given state, because you can only do the one that applies.

<div class="algo" markdown="1">
**Algorithm card — sizing a search problem**

1. List every quantity that can change during the task *and* is needed for the goal test or to decide which actions are legal.
2. For each, count its possible values $n_i$. Fixed quantities have $n_i = 1$.
3. Multiply.

$$|S| = \prod_i n_i \qquad b = \max_{s \in S} |\mathrm{Actions}(s)|$$

Useful counts: $k$ binary flags give $2^k$; "carrying at most $K$ of $P$" gives $\sum_{k=0}^{K}\binom{P}{k}$; a battery with levels $0,\dots,C-1$ gives $C$.
</div>

<div class="trap" markdown="1">
**Watch out (exam traps)**

- Walls, stairs, charger locations, goal cells: factor 1. They are part of the map, not the state.
- A carried item's location equals the robot's location; don't multiply it in again.
- The branching factor is a *maximum over states*, and you must check which actions can actually co-occur in one state.
- Velocity is not part of the state if the robot can start and stop instantly.
</div>

## One search program to rule them all

### The puzzle

Now the main event. Take the graph above and imagine searching it by hand. You start at `S`. You look at its successors `d`, `e`, `p`. You now have three partial plans in your hand: "go to d", "go to e", "go to p". You pick one, look at *its* successors, and now you have more partial plans. The pile of partial plans you haven't looked inside yet is called the **frontier** (the slides also call it the *fringe*). Looking inside a plan, meaning generating its successors, is called **expanding** it.

Every algorithm does the same loop: take a plan off the frontier, check if it reaches the goal, and if not, expand it and put the children on the frontier. The *only* question is: which plan do you take off next?

- Take the **newest** one: that's a stack (last in, first out). You keep diving deeper. That's **depth-first search (DFS)**.
- Take the **oldest** one: that's a queue (first in, first out). You finish each level before going deeper. That's **breadth-first search (BFS)**.
- Take the **cheapest** one so far: that's a priority queue keyed on the path cost $g$. That's **uniform-cost search (UCS)**.

One more idea before the code. Notice that a "node" on the frontier is a *whole plan*, a path from the start, not just a state. The same state can be reached by many paths. If we treat every path as distinct we are doing **tree search**, and on a graph with cycles we might go around and around forever. If we keep a **closed set** of states we've already expanded and refuse to expand them again, we are doing **graph search**.

### The code

```python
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
```

```text
DFS  path S-e-r-f-G      cost  14  steps 4  expanded 6
BFS  path S-e-r-f-G      cost  14  steps 4  expanded 11
UCS  path S-d-e-r-f-G    cost  10  steps 5  expanded 8
```

### What just happened

Look at how little changed between the three lines at the bottom: only the frontier object. That is the deep idea of this chapter. The slides call it "the one queue": conceptually every frontier is a priority queue, and DFS and BFS are just priority queues whose priority happens to be "newest" or "oldest."

Now trace them.

**DFS** pushed `d`, `e`, `p` and then popped the *last* one pushed, `p`. From `p` it went to `q`, a dead end. Back up: pop `e`. From `e` it pushed `h` and `r` and dove into `r`, then `f`, then popped `G`. It found the goal after expanding just a handful of nodes, by luck of the ordering. It returned a path of cost 14 without ever considering whether there was something cheaper. DFS doesn't care about cost at all.

**BFS** looked at everything one step away, then everything two steps away, and so on. Its answer `S-e-r-f-G` has 4 steps, the fewest possible. But it also costs 14, because BFS minimizes the *number of actions*, not the sum of the costs. That edge `S->e` costs 9, and BFS doesn't notice.

**UCS** always pulled the cheapest partial plan off the frontier. It found `S-d-e-r-f-G`: five steps, one more than BFS, but total cost 10. That is the optimal answer, and UCS is the only one of the three that is guaranteed to find it.

Notice also where the goal test happens: right after `pop`, not when a child is pushed. For BFS it doesn't matter much (you could test at push time and save a level of work, and the course allows that for BFS). For UCS it matters enormously. When `G` is first *pushed*, it might be via an expensive path; a cheaper path to `G` may still be sitting in the frontier behind it. Only when `G` comes off a cost-ordered queue do we know nothing cheaper is left. In this graph, `G` is pushed once with cost 10. But change `f->G` to cost 7 and add a direct edge `e->G` of cost 12: testing on push would return the cost-17 path `S-d-e-G` the moment `e` is expanded, while testing on pop returns the cost-15 route through `f`.

Here's a subtlety in the code worth noticing. When UCS pushes a state that's already on the frontier with a worse cost, we don't go find and update the old copy. We just push a second copy. The cheaper copy pops first, the state goes into `closed`, and when the stale copy pops later the `continue` throws it away. The lecture pseudocode does the "update the child in the fringe if cheaper" bookkeeping instead; both give the same answer. This "lazy deletion" is what most real implementations do.

<div class="algo" markdown="1">
**Algorithm card — generic graph search**

1. Put a node for the start state on the frontier. Set closed $= \emptyset$.
2. If the frontier is empty, return failure.
3. Pop a node $n$ according to the strategy (LIFO = DFS, FIFO = BFS, lowest $g(n)$ = UCS).
4. If $n$'s state is closed, skip it (go to 2). Otherwise add it to closed.
5. If $n$'s state passes the goal test, return the path to $n$.
6. Expand $n$: for each $(a, s', c)$ in successors, push a child with $g = g(n) + c(s, a, s')$.
7. Go to 2.

$$g(n') = g(n) + c(s, a, s')$$

Tree search is the same loop without the closed set.
</div>

## Tree search versus graph search

### The puzzle

Why bother with the closed set? Here's a question from the lecture: take a tiny graph where `S` connects to two states, each of which connects to the same next state, and repeat that "diamond" a few times. The *graph* has only a handful of states. How big is the *search tree*?

Each node in the search tree is a *path*, and every time you pass through a diamond you can go left or right, so the number of distinct paths doubles at each diamond. The graph grows linearly; the tree grows exponentially. And if the graph has a cycle, the tree is infinite.

### The code

Let's see this on an open grid: four moves (up, down, left, right), every step costs 1, start in one corner, goal in the opposite corner. A grid is full of cycles: go right then left and you're back where you started.

```python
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
```

```text
BFS graph search: steps  6, expanded     15
BFS tree  search: steps  6, expanded    375
DFS graph search: steps 12, expanded     12
DFS tree  search: gave up after 100000 expansions
 1 diamonds:   4 states,         2 root-to-end paths
 5 diamonds:  16 states,        32 root-to-end paths
10 diamonds:  31 states,     1,024 root-to-end paths
20 diamonds:  61 states, 1,048,576 root-to-end paths
```

### What just happened

The grid has only 16 states. BFS *graph* search expands about all of them and stops. BFS *tree* search, which forgets where it's been, re-expands the same cells over and over via different paths. It still finds the 6-step answer (BFS is complete even as tree search, as long as $b$ is finite), but it does far more work.

DFS *tree* search is a disaster: it happily walks right, left, right, left... forever, and only our `max_expansions` safety valve stops it. With the closed set, DFS terminates on any finite graph. But look at its path: 12 steps, twice the optimal 6, because it snaked across the grid instead of heading for the corner. (Funny enough, it expanded *fewer* nodes than BFS here. DFS can get lucky.) Completeness and optimality are different things.

The diamond count shows the general principle: **failure to detect repeated states can cause exponentially more work.** The price of graph search is memory: you must store the closed set. That's usually a good trade.

## Iterative deepening: DFS's memory with BFS's answers

### The puzzle

BFS finds shallow solutions, but its frontier holds an entire level of the tree, roughly $b^d$ nodes. That's what kills BFS in practice: not time, memory. DFS only holds the current path plus the siblings along it, about $b \cdot m$ nodes, but it can dive forever down a wrong branch.

Can we get both? Here's a trick that sounds silly at first. Run DFS but forbid it from going deeper than 0. No goal? Run it again with limit 1. Then limit 2. And so on. Each run is a DFS, so memory is small. And because we try every limit in order, the first time we find the goal it's at the shallowest depth, just like BFS.

"But you're redoing all the shallow work every time!" Yes. Let's count how much that actually costs.

### The code

```python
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
```

```text
IDS on the graph: path S-e-r-f-G, cost 14, found at limit 4, total expanded 30
BFS generates 111,110 nodes; IDS generates 123,450 (11.1% more)
```

### What just happened

On our little graph, IDS returned the same 4-step, cost-14 path as BFS: it finds the *shallowest* goal. Like BFS, it is blind to edge costs.

The second line is the punchline. With branching factor 10 and the goal at depth 5, nodes at depth $k$ get regenerated once for every limit from $k$ to $d$, which is $d+1-k$ times. The deepest level is generated once, the one above it twice, and so on. But the deepest level is *ten times bigger* than everything above it combined, so the repeats barely matter: about 11% extra work, in exchange for memory that grows like $b\,d$ instead of $b^d$. In a tree that grows exponentially, almost all the work is at the bottom.

<div class="algo" markdown="1">
**Algorithm card — iterative deepening search (IDS)**

1. For $\ell = 0, 1, 2, \dots$:
2. Run depth-limited DFS with limit $\ell$ (don't expand nodes at depth $\ell$).
3. If it finds a goal, return it. Otherwise increase $\ell$.

$$\text{work} = \sum_{k=1}^{d} (d+1-k)\, b^k = O(b^d), \qquad \text{memory} = O(b\,d)$$

*Complete:* yes (finite $b$). *Optimal:* only when all step costs are equal (it finds the shallowest goal).
</div>

## Putting it all together on the 8-puzzle

### The puzzle

Problem Set 1 asks you to solve the 8-puzzle: a 3x3 frame with tiles 1 to 8 and one blank, and you slide tiles into the blank until the board reads 1 2 3 / 4 5 6 / 7 8 _. Like PS1, we'll store a state as a tuple of three row-tuples with 0 for the blank. The actions are "move the blank up/down/left/right," so the branching factor is at most 4 (blank in the center) and as low as 2 (blank in a corner).

How many states are there? Nine things in nine slots is $9! = 362{,}880$ arrangements. But it turns out exactly half of them can be reached from any given state (sliding tiles preserves a certain parity), so the reachable state space is $9!/2 = 181{,}440$. Let's check that, and then race our searches.

### The code

```python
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
```

```text
reachable 8-puzzle states: 181,440 (9!/2 = 181,440)
BFS: solution length     6, expanded     52
UCS: solution length     6, expanded     52
DFS: solution length 59736, expanded  62073
IDS: solution length     6, expanded     63 (summed over all limits)
```

### What just happened

First, the count: our exhaustive sweep confirms the reachable space is exactly $9!/2$. You could never draw that state-space graph on paper, but a computer can sweep it in a second. (The 15-puzzle has about $10^{13}$ reachable states; there, no.)

Then the race. BFS and UCS find the same shortest solution, because every move costs 1, and with equal costs UCS orders the frontier exactly the way BFS does. They even expand exactly the same nodes. DFS with a closed set also "succeeds," but look at that solution length: tens of thousands of moves to solve a puzzle that needs only a handful. It wandered deep into the state space and happened to stumble on the goal. That's what "complete but not optimal" looks like.

IDS finds the same optimal length as BFS. It expands more nodes in total (it repeats the shallow levels and it only remembers the current path, not a closed set) but its memory is tiny: only the current path.

This is exactly what PS1 has you discover, and what the "DFS vs BFS" question at the end of PS1 is about.

## The properties table

Here is the table you want burned into your memory. Let $b$ be the branching factor, $d$ the depth of the shallowest goal, $m$ the maximum depth of the tree, $C^*$ the cost of the optimal solution, and $\varepsilon$ the smallest edge cost.

| Algorithm | Frontier | Complete? | Optimal? | Time | Space |
|---|---|---|---|---|---|
| DFS | stack (LIFO) | No if $m=\infty$ or loops (tree search); yes on a finite graph with a closed set | No | $O(b^m)$ | $O(b\,m)$ |
| BFS | queue (FIFO) | Yes (finite $b$) | Only if all step costs are equal | $O(b^d)$ | $O(b^d)$ |
| IDS | DFS with limit $0,1,2,\dots$ | Yes | Only if all step costs are equal | $O(b^d)$ | $O(b\,d)$ |
| UCS | priority queue by $g$ | Yes if $\varepsilon > 0$ and $C^*$ finite | Yes | $O(b^{C^*/\varepsilon})$ | $O(b^{C^*/\varepsilon})$ |

Where do these come from? A tree with branching $b$ and depth $m$ has $1 + b + b^2 + \dots + b^m = O(b^m)$ nodes. DFS might visit all of them, but it only stores the siblings along one path, $b$ per level for $m$ levels. BFS stops at depth $d$ but must hold the whole last tier. UCS is like BFS with "depth" measured in cost: it expands everything cheaper than $C^*$, and since every step costs at least $\varepsilon$, that's about $C^*/\varepsilon$ "tiers." That's also why UCS needs $\varepsilon > 0$: with zero-cost loops, it could expand forever without its cost going up.

<div class="algo" markdown="1">
**Algorithm card — uniform-cost search (UCS)**

1. Frontier = priority queue keyed by $g(n)$, the cost of the path so far. Closed $= \emptyset$.
2. Pop the node with the smallest $g$. If its state is closed, skip it; otherwise close it.
3. **Goal test on pop.** If goal, return the path.
4. Push every successor with $g(n') = g(n) + c(s,a,s')$. (If a state is already on the frontier, keep only the smaller $g$, or push a copy and let the closed set discard the stale one.)

$$\text{priority}(n) = g(n) = \sum_{\text{edges on path}} c(s,a,s')$$

*Complete:* yes if $\varepsilon > 0$. *Optimal:* yes. *Time/space:* $O(b^{C^*/\varepsilon})$. Explores in cost "contours" equally in every direction, because it has no idea where the goal is (that's what the next chapter fixes).
</div>

<div class="world" markdown="1">
**Out in the world**

- **Network routing** — The OSPF routing protocol used inside many large networks has each router run Dijkstra's algorithm (which is UCS without a specific goal) over the link-state graph to build its forwarding table.
- **Web crawlers and social graphs** — "Degrees of separation" queries, like finding the shortest chain of connections between two people, are BFS: every edge costs the same, so fewest hops is the right answer.
- **Garbage collectors** — Mark-and-sweep collectors in language runtimes traverse the graph of object references (with a "marked" set playing the role of our closed set) to find everything reachable from the roots. Some use a depth-first stack, some a breadth-first queue.
- **Puzzle and game solvers** — Iterative deepening is the backbone of many chess engines' search loop, because it gives a usable answer at every depth and fits in tiny memory.
</div>

<div class="trap" markdown="1">
**Watch out (exam traps)**

- **BFS = fewest actions, not lowest cost.** If one action (say, "Recharge") costs 2, BFS can return a more expensive plan.
- **Goal test timing:** BFS may test when a node is *generated*. UCS (and A\*) must test when a node is *popped*, or they can return a suboptimal path.
- **Tie-breaking:** if asked "which paths could DFS return?", the answer is any simple path to the goal (depends on ordering). BFS: any path with the fewest edges. UCS: any minimum-cost path. Mark all that apply.
- **UCS stays optimal with extra state**, like a battery level: the battery just becomes part of the state.
- **"DFS always expands at least as many nodes as A\*"** is false. DFS can get lucky, as it did on our little graph.
- **BFS still expands everything within the same number of steps**, including parts of the map (other floors, dead ends) that are obviously useless.
- DFS tree search can loop forever on a graph with cycles. With a closed set, DFS is complete on finite graphs, but still not optimal.
</div>

## The whole chapter on one napkin

- A search problem = states, successor function (actions, results, costs), start state, goal test. A solution is a plan.
- The state keeps only what changes *and* matters. Size of the state space = product of the number of values of each such thing. Fixed features contribute a factor of 1.
- Branching factor $b$ = max over states of the number of legal actions.
- Every uninformed search is one loop: pop from the frontier, goal-test, expand, push. The frontier's order *is* the algorithm: LIFO = DFS, FIFO = BFS, lowest $g$ = UCS.
- A search-tree node is a whole path. Tree search can repeat states exponentially (or forever); graph search's closed set prevents that at the cost of memory.
- BFS: complete, fewest actions, memory $O(b^d)$. DFS: memory $O(bm)$, not optimal, not complete with loops or infinite depth. IDS: BFS's answers with DFS's memory, for about 11% extra work when $b=10$.
- UCS: complete and optimal for positive costs; goal test on **pop**.
- UCS spreads out equally in all directions. To aim it, we need a hunch about where the goal is. That's the next chapter.
