# Chapter 2 — Search with a Hunch: Heuristics and A*

At the end of the last chapter, uniform-cost search had a problem that you'd notice the moment you watched it run. Ask it to find a route from Boston to New York and it will dutifully consider every road that leaves Boston: the cheap ones going toward New York, sure, but equally the cheap ones going toward Maine, Vermont, and out into the Atlantic on a ferry. UCS spreads out in rings of equal cost, like ripples in a pond, until one ripple touches the goal. It's optimal, but it's dumb, because it has no idea where the goal *is*.

You are not that dumb. If I asked you to drive to New York, you'd know it was roughly southwest, and you'd give a road heading southwest the benefit of the doubt. You have a *hunch*: an estimate of how far you still have to go from any place. That hunch is called a **heuristic**, written $h(n)$. This chapter is about how to use a hunch without letting it fool you. The two big questions are: how should a hunch be combined with the cost you've already paid, and what property must the hunch have so that you still get the *best* answer?

## The setup: one best-first search, three priorities

### The puzzle

Remember the punchline of Chapter 1: every search is the same loop, and the order of the frontier *is* the algorithm. UCS ordered nodes by $g(n)$, the cost already paid to get there (the "backward" cost). A heuristic gives us a second number, $h(n)$, an estimate of the cost still to go (the "forward" cost). So there are three natural things to sort by:

- $g(n)$ alone: **uniform-cost search**. Careful, but blind.
- $h(n)$ alone: **greedy best-first search**. Eager: always expand whatever *looks* closest to the goal.
- $f(n) = g(n) + h(n)$: **A\* search**. The estimated cost of the *whole* trip through $n$: what I've paid plus what I think is left.

Let's write the loop once, with the priority as a plug-in, and run all three on a cluttered grid. The heuristic will be Manhattan distance, $|\Delta \text{row}| + |\Delta \text{col}|$: on a 4-connected grid with unit steps, you can't possibly get there in fewer moves than that, walls or no walls.

### The code

```python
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
```

```text
UCS    f=g  : path cost 19, expanded 97
Greedy f=h  : path cost 27, expanded 29
A*     f=g+h: path cost 19, expanded 36
```

### What just happened

Three algorithms, one loop, three different priority functions. Look at the numbers.

UCS finds the optimal path (cost 19) but expands a lot of the map: it has no idea which way to go, so it explores every free cell that's cheaper to reach than the goal.

A\* finds the *same* optimal cost, while expanding barely a third as many cells (36 versus 97). It isn't magic: it still has to rule out every route that *might* be better. But it doesn't waste time on cells that are cheap to reach but obviously in the wrong direction, because their $f = g + h$ is already above 19.

Greedy expands the fewest cells of all (29), and returns a path of cost 27, more than 40% longer than necessary. It is the fastest, and it is wrong. Let's look at where it went.

## Greedy search: fast, confident, and wrong

### The puzzle

Greedy best-first is the friend who, when you're lost, insists, "The restaurant is *that* way!" and walks straight at it, through the parking lot, into the fence, along the fence, around the building... It always does whatever looks closest *right now* and never asks, "how much have I already spent getting here?"

### The code

```python
for name, prio in [("GREEDY", lambda n: h(n.state)),
                   ("A*", lambda n: n.g + h(n.state))]:
    node, expanded = best_first(world, prio)
    print(f"{name}: cost {node.g}   (* = path, o = expanded but not on path)")
    world.show(node.path(), expanded)
```

```text
GREEDY: cost 27   (* = path, o = expanded but not on path)
######################
#........##....#.#.###
#..##..............#.#
#.....#.***....###..##
##S**..**#*#.#...#..##
####****##**#o##**G#.#
#.#....o#.#****#*....#
#.#....#..#..#*#*...##
#.#...##.....#***....#
######################
A*: cost 19   (* = path, o = expanded but not on path)
######################
#........##....#.#.###
#..##..............#.#
#.oooo#o*******###..##
##S******#o#o#***#..##
####oooo##oo#.##**G#.#
#.#.oooo#.#....#.....#
#.#....#..#..#.#....##
#.#...##.....#.......#
######################
```

### What just happened

Look at greedy's path. From `S` it steps east and then *down*, because moving down-and-right lowers the Manhattan distance to `G` just as well as moving right does. It bumps into walls, hops up over one, drops back down through a gap, and keeps sliding south-east until it's in the bottom corridor, *below* the goal. Then it has to climb back up to reach `G`. Every individual step looked like progress (or at least not like a loss). The sum of those steps was a bad route.

A\* instead goes up one row and runs straight east along the open corridor, then drops down to the goal. That route *also* looks fine to the heuristic. The difference is that every time greedy's style of wiggling starts to add cost, A\* sees $g$ rising and switches to the cheaper candidate. The `o` marks show A\* did peek at a few cells on either side of its path (it hedges its bets), but nothing like the full flood that UCS needed.

Greedy's failure is structural, not bad luck. Because it ignores $g$, nothing ever tells it that the path it's building has become expensive. In the worst case, greedy behaves like a badly guided DFS. And as tree search (no closed set), it can even go back and forth between two states forever, each one looking closer than the other from the other's side.

<div class="algo" markdown="1">
**Algorithm card — greedy best-first search**

1. Generic best-first search with priority $h(n)$ only.

$$\text{priority}(n) = h(n)$$

*Complete:* not as tree search (can loop); yes as graph search on a finite graph. *Optimal:* no. Often fast, because it heads straight for the goal; but "fast" is about nodes expanded, not path quality.
</div>

## A\*: paying attention to the past and the future

### The puzzle

A\* is just UCS that's been given a hint. With $h = 0$ everywhere, $f = g$ and A\* *is* UCS, line for line. With a good $h$, the ripples of UCS get stretched into ovals that point at the goal.

But here's a worry. In UCS we argued: the frontier is sorted by true cost so far; when the goal pops, nothing cheaper can still be waiting. A\* sorts by $g + h$, and $h$ is a *guess*. What if the guess is wrong? Picture two routes to the goal. The good one costs 10, but its last step passes through a node whose heuristic is a wildly pessimistic 50. The bad route costs 12 and its heuristic is honest. A\* pulls the bad route's goal node off the queue at $f = 12$ while the good route sits there with $f$ around 50. It returns 12. The pessimistic guess *trapped the good plan on the frontier*.

So we need a rule about the guesses.

### Admissibility

A heuristic is **admissible** if it never overestimates:

$$0 \le h(n) \le h^*(n) \quad \text{for every node } n,$$

where $h^*(n)$ is the true cost of the cheapest path from $n$ to a goal. Admissible heuristics are *optimistic*. An optimistic heuristic can make a bad plan look better than it is, which just slows you down (you explore it, discover it's bad, move on). It can never make a good plan look worse than it really is, so it never buries the right answer.

That gives the optimality proof for A\* **tree search**, and it's short enough to remember. Let $A$ be an optimal goal node, $B$ a suboptimal one sitting on the frontier. Some ancestor $n$ of $A$ is also on the frontier (maybe $A$ itself). Then

$$f(n) = g(n) + h(n) \le g(n) + h^*(n) \le g(A) = f(A) < g(B) = f(B),$$

using admissibility for the first inequality, the fact that $n$ lies on the optimal path to $A$ for the second, $h = 0$ at goals for the equalities, and "$B$ is suboptimal" for the strict one. So $n$ pops before $B$. That holds for every ancestor of $A$ in turn, and then for $A$ itself. So $A$ pops before $B$.

### Consistency, and why graph search needs more

Now the subtle part, which the exam loves. In *graph* search we keep a closed set and never re-expand a state. That's a promise: "the first time I pop a state, I've found the cheapest way to it." For UCS that promise is true. For A\* with a merely admissible heuristic, it can be false.

A stronger property fixes it. A heuristic is **consistent** (or *monotone*) if, for every edge $n \to n'$ with cost $c(n, n')$,

$$h(n) \le c(n, n') + h(n').$$

In words: the heuristic can't drop by more than the cost of a step. It's the triangle inequality: the estimate from $n$ shouldn't exceed "take this step, then use the estimate from there." Consistency plus $h(\text{goal}) = 0$ implies admissibility (sum the inequality along the optimal path). The converse is false.

Here's why it works. Along any path, consistency gives

$$f(n') = g(n) + c(n, n') + h(n') \ge g(n) + h(n) = f(n).$$

So $f$ never decreases along a path. A\* pops nodes in non-decreasing order of $f$, so by the time a state pops, every cheaper route to it would have had a smaller $f$ and been popped earlier. The first pop is the best pop. The closed set's promise holds.

Let me show you the promise being broken.

### The code

```python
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
```

```text
A* graph search: S-B-C-G cost 6  expanded ['S', 'B', 'C', 'A']
A* tree  search: S-A-C-G cost 5
```

### What just happened

Trace it by hand; it's the best five minutes you can spend on this chapter.

- Pop `S` ($f=2$). Push `A` with $f = 1 + 4 = 5$, and `B` with $f = 1 + 1 = 2$.
- Pop `B` ($f=2$). Push `C` with $g = 3$, $f = 3 + 1 = 4$.
- Pop `C` ($f=4$) **and close it**, with $g=3$. Push `G` with $f = 6 + 0 = 6$.
- Pop `A` ($f=5$). Its child `C` would have $g = 2$, a better route! But `C` is closed. Graph search throws it away.
- Pop `G` ($f=6$). Return cost 6. The optimal cost is 5, via `S-A-C-G`.

The heuristic was admissible: every $h$ is at most the true remaining cost ($h^*(A) = 4$, $h^*(C) = 3$, $h^*(B) = 5$, $h^*(S) = 5$). But it was inconsistent: across the edge $A \to C$ it drops from 4 to 1 though the edge costs only 1. That made `A` look expensive, so `C` got popped and closed via the worse route first.

Tree search has no closed set, so when `A` is finally expanded it pushes a fresh copy of `C` with $g = 2$, and that copy leads to the optimal goal. Admissible is enough for tree search; graph search with a closed set and no reopening needs consistent.

<div class="algo" markdown="1">
**Algorithm card — A\* search**

1. Frontier = priority queue keyed by $f(n) = g(n) + h(n)$. Closed $= \emptyset$.
2. Pop the lowest-$f$ node (break ties as instructed). If its state is closed, skip it; else close it.
3. **Goal test on pop.** If goal, return the path.
4. Push each successor with $g(n') = g(n) + c(n, n')$ and $f(n') = g(n') + h(n')$. If a state is already on the frontier, keep the smaller $g$.

$$f(n) = g(n) + h(n)$$
$$\text{admissible: } 0 \le h(n) \le h^*(n) \qquad \text{consistent: } h(n) \le c(n,n') + h(n'),\ h(\text{goal}) = 0$$

*Optimal:* tree search if $h$ is admissible; graph search if $h$ is consistent. *Complete:* yes (positive step costs, finite branching). A\* expands every node with $f < C^*$, some with $f = C^*$, none with $f > C^*$. With $h \equiv 0$ it is UCS.
</div>

## Checking a heuristic, and the "unknown h(B)" recipe

### The puzzle

A favorite exam question hands you a graph with a table of heuristic values and asks: is this admissible? Consistent? And then: one value, $h(B)$, is missing; what range of values keeps the heuristic consistent?

To check admissibility you need the true costs $h^*(n)$. Those come from running Dijkstra (UCS without a goal) *backwards* from the goal: on the reversed graph, the distance from $G$ to $n$ is the cost from $n$ to $G$ in the real graph. To check consistency you just loop over edges.

For the unknown $h(B)$, write the consistency inequality for every edge touching $B$. For an undirected edge between $B$ and a neighbor $X$ with cost $c$, both directions must hold:

$$h(B) \le c + h(X) \quad\text{and}\quad h(X) \le c + h(B) \;\Longrightarrow\; h(X) - c \le h(B) \le h(X) + c.$$

Intersect over all neighbors. Admissibility adds $0 \le h(B) \le h^*(B)$.

### The code

```python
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
```

```text
lecture example: admissible=True consistent=False violated=[('A', 'C')]
  neighbor A: h=10, c=1  ->  9 <= h(B) <= 11
  neighbor C: h= 9, c=1  ->  8 <= h(B) <= 10
  neighbor D: h= 7, c=5  ->  2 <= h(B) <= 12
consistent range for h(B): (9, 10)   admissible range: (0, 10)
  h=(4,1): admissible=True   consistent=False
  h=(5,4): admissible=False  consistent=False
  h=(4,3): admissible=True   consistent=True
  h=(5,2): admissible=True   consistent=False
```

### What just happened

The first line confirms our diagnosis of the lecture example: admissible, but the edge $A \to C$ violates consistency.

The F25 shape reproduces the course's cheat-sheet answer. Each neighbor gives a window: $A$ says $[9, 11]$, $C$ says $[8, 10]$, $D$ says $[2, 12]$. The lower bound is the largest lower bound, 9. The upper bound is the smallest upper bound, 10. So $h(B) \in [9, 10]$. Notice the consistent range is *narrower* than the admissible range $[0, 10]$, as it must be, since consistent implies admissible. (In the graph I built, $h^*(B) = 10$ through $C$; the exam's graph had other edges, but the neighbor windows are the same.)

The F24 triangle shows the four possible combinations. $h^*(A) = 5$ and $h^*(B) = 3$.
- $(4,1)$: both are under the true costs, so admissible. But on edge $A \to B$, $4 > 2 + 1$: inconsistent.
- $(5,4)$: $h(B) = 4 > 3$ overestimates. Neither.
- $(4,3)$: both.
- $(5,2)$: admissible, but $5 > 2 + 2$, so inconsistent.

For a **directed** edge you only get the one inequality that points along the edge. That's why `consistent_range` treats the "out" edges as upper bounds and the "in" edges as lower bounds. For an undirected edge, both apply.

<div class="algo" markdown="1">
**Algorithm card — allowed range for an unknown $h(B)$**

1. Admissible: $0 \le h(B) \le h^*(B)$, where $h^*(B)$ is the true shortest distance from $B$ to the goal.
2. Consistent: for every edge $B \to X$: $h(B) \le c(B,X) + h(X)$. For every edge $X \to B$: $h(B) \ge h(X) - c(X,B)$. (Undirected edge: both.)
3. Intersect:

$$\max_{X}\big(h(X) - c(B,X)\big) \;\le\; h(B) \;\le\; \min_{X}\big(h(X) + c(B,X)\big)$$

Also check $h(G) = 0$. Example (F25): $\max(9, 8, 2) = 9$, $\min(11, 10, 12) = 10$, so $h(B) \in [9, 10]$.
</div>

## Where do good heuristics come from?

### The puzzle

"Fine," you say, "admissible heuristics are wonderful. Where do I get one?" Here is the trick, and it's a lovely one: **solve an easier problem exactly.** Take your problem and remove some of the rules. The relaxed problem has *more* options, so its optimal cost can only be lower or equal. That makes it an admissible heuristic for the real problem automatically. (It's also consistent, because exact costs in the relaxed problem obey the triangle inequality.)

The 8-puzzle shows it beautifully. The real rule is: "a tile can slide into an adjacent square, *if that square is empty*."

- Drop "adjacent" and "if empty": any tile can teleport anywhere in one move. The cost of the relaxed problem is the **number of misplaced tiles**.
- Drop only "if empty": tiles slide one square at a time but can pass through each other. The cost is the **sum of Manhattan distances** of the tiles from their goal positions.

The second relaxation is less relaxed, so its estimates are larger, but still never too large. When $h_a(n) \ge h_c(n)$ for every $n$ and both are admissible, we say $h_a$ **dominates** $h_c$. A\* with the dominating heuristic expands no more nodes (up to ties). And if you have two admissible heuristics and neither dominates, take the **max**: it's still admissible, and it dominates both.

### The code

```python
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
```

```text
heuristic            avg expanded   solution lengths
h = 0 (UCS)                67,638     [18, 16, 22, 26, 20]
misplaced tiles            10,119     [18, 16, 22, 26, 20]
Manhattan                   1,135     [18, 16, 22, 26, 20]
max(misplaced, Manh.)       1,135     [18, 16, 22, 26, 20]
weighted A*, w=2              130     [18, 18, 24, 26, 20]
```

### What just happened

Five scrambled puzzles, five heuristics, same A\* code.

With $h = 0$ (plain UCS), A\* grinds through tens of thousands of states. Misplaced tiles cuts that a lot. Manhattan, which dominates misplaced tiles, cuts it far more. All three find exactly the same (optimal) solution lengths, as admissibility promises. The slides quote the same pattern from Andrew Moore's experiments: at 12-step solutions, around 227 nodes with misplaced tiles but 73 with Manhattan, and 3.6 million with no heuristic at all.

The "max" row is identical to Manhattan. That's not a bug: every misplaced tile is at least one square from home, so Manhattan $\ge$ misplaced everywhere. The max of a dominated pair is just the dominating one. The max trick pays off when two heuristics each win on different states.

And then the last row, which breaks the rules on purpose.

### Weighted A\*: trading optimality for speed

If you multiply the heuristic by a weight $w > 1$, so $f = g + w\,h$, you make A\* greedier. It trusts the hunch more than the receipt. The heuristic $w\,h$ is no longer admissible, so you lose the optimality guarantee, but you get a *bounded* one in return: the path found costs at most $w$ times the optimum. Look at the table: weighted A\* expands far fewer nodes, and its solutions are a little longer than optimal on some puzzles, but never more than twice as long.

As $w \to \infty$, $f$ is dominated by $h$ and you get greedy search. At $w = 1$ you get A\*. At $w = 0$ you get UCS. One knob, three algorithms.

<div class="algo" markdown="1">
**Algorithm card — designing heuristics**

1. **Relax** the problem (remove constraints). Its exact optimal cost is admissible *and* consistent.
2. **Dominance:** if $h_a(n) \ge h_c(n)$ for all $n$ and both admissible, A\* with $h_a$ expands no more nodes.
3. **Combine:** $h(n) = \max(h_1(n), h_2(n))$ is admissible if both are, consistent if both are. A *sum* is not admissible in general.
4. **Weighted A\*:** $f = g + w\,h$, $w \ge 1$: solution cost $\le w \cdot C^*$.

$$h_{\max}(n) = \max_i h_i(n) \qquad f_w(n) = g(n) + w\,h(n)$$

Trivial heuristics bound the lattice: $h \equiv 0$ (gives UCS) at the bottom, $h = h^*$ (expands only the optimal path) at the top. Better heuristics expand fewer nodes but may cost more to compute per node.
</div>

<div class="world" markdown="1">
**Out in the world**

- **Video game pathfinding** — A\* on grids or navigation meshes is the standard way game characters find routes; it's built into engines such as Unity's and Unreal's navigation systems in various forms.
- **Road navigation** — Route planners use A\*-like search with lower bounds such as straight-line distance divided by the top speed (an admissible time estimate), plus heavy precomputation (for example landmark-based "ALT" heuristics that use the triangle inequality, exactly our consistency argument).
- **Robot motion planning** — Grid- and lattice-based planners in mobile robotics (for example the planners in the ROS navigation stack) run A\* or its relatives on a costmap.
- **Puzzle solving** — Optimal solvers for the 15-puzzle and Rubik's Cube use IDA\* (iterative-deepening A\*) with *pattern database* heuristics: exact costs of a relaxed problem that only tracks some of the pieces.
</div>

<div class="trap" markdown="1">
**Watch out (exam traps)**

- **Greedy is not optimal**, and greedy *tree* search can loop forever.
- **A\* with $h \equiv 0$ is UCS.** "A\* is optimal with any $h$" is false: e.g. a huge inadmissible $h$ makes it behave like greedy (or like DFS).
- **Admissible is enough for tree search; graph search needs consistent** (if you never reopen closed nodes). An inconsistent $h$ *may* still happen to find the optimum on a given graph, so if asked, actually trace $f$.
- **Consistent $\Rightarrow$ admissible** (given $h(\text{goal}) = 0$). Not the other way round.
- For an **undirected** edge, check consistency in both directions: $|h(u) - h(v)| \le c(u,v)$. A directed edge gives one inequality.
- **Max** of admissible heuristics is admissible; max of consistent ones is consistent. The **sum** is not admissible in general.
- A\* expands all nodes with $f < C^*$, some with $f = C^*$, none with $f > C^*$.
- **Stop when the goal is popped, not when it's pushed.**
- When hand-tracing, keep a table of node, $g$, $h$, $f$, parent. If a node already on the frontier is reached again, keep the smaller $g$. Skip anything already closed.
</div>

## The whole chapter on one napkin

- A heuristic $h(n)$ estimates remaining cost. UCS uses $g$, greedy uses $h$, A\* uses $f = g + h$: same loop, different priority.
- Greedy is fast but not optimal; it ignores what it has already paid.
- **Admissible** ($h \le h^*$): optimistic, never buries the best plan. Enough for A\* tree search to be optimal.
- **Consistent** ($h(n) \le c(n,n') + h(n')$): $f$ never decreases along a path, so the first pop of a state is its best. Needed for graph search with a closed set.
- Consistent implies admissible. Check undirected edges both ways.
- Unknown $h(B)$: intersect $h(X) - c \le h(B) \le h(X) + c$ over neighbors; admissibility adds $h(B) \le h^*(B)$.
- Good heuristics are exact costs of **relaxed problems**. Dominating heuristics expand fewer nodes. Max of admissibles is admissible.
- Weighted A\* ($f = g + w h$) is faster and costs at most $w\,C^*$.
