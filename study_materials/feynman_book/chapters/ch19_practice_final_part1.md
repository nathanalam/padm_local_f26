# Chapter 19 — Final Prep II: Practice Final, Problems 1–7

Here's a game I like to play with an exam. Before I read the official answer, I solve the problem in code. If my program and the answer key agree, good: I now understand the problem two ways. If they disagree, even better: one of us is wrong, and finding out who teaches me more than ten problems that went smoothly.

That's a good game for this document in particular. The course's 2024 practice final opens with a warning in big letters: *"Danger—Warning—Not carefully debugged."* Fair enough. So we'll treat every official answer as a claim to be checked, not as gospel. This chapter covers the first seven problems: search, path planning, MDPs, reinforcement learning, games, probabilistic inference and HMMs. Problems 8–14 are in the next chapter.

For each problem, I'll paraphrase the setup (with every number you need), solve it in Python, then show how you'd do it **by hand in the exam**, where you have a calculator and two sheets of notes but no interpreter. Each section ends with the official answer, my verdict on it, and a trap box: what changes if they change the numbers.

A spoiler on the verdict: the numerical answers hold up. Every number I could recompute matches. What I found is a typo in a table label, a few explanations that are thinner than they look, and one or two places where the "obvious" answer would cost you points. I'll point them out as we go.

## Problem 1 — Search: Squirrel Shenanigans

### The problem

A squirrel lives on an $M \times N$ grid. Every square holds between $0$ and $A$ nuts, and so can the squirrel's paws (it starts with $0$). Every action costs 1:

- **Pick up** any number of nuts from the current square, as long as the squirrel ends up carrying at most $A$.
- **Drop off** any number of carried nuts, as long as the square ends up holding at most $A$.
- **Move**: carrying $C$ nuts, the squirrel can jump $1$ to $A - C + 1$ squares in one of the four directions. Heavy squirrels are slow.

The goal is to have $A$ nuts on the nest, the top-left square. The handout's example: a $5 \times 5$ board, $A = 4$, the squirrel in the centre carrying $C = 2$, standing on a square with 3 nuts. It can pick up 1 or 2, drop off 1, or move to the shaded squares, which the handout describes as "$A - C + 1 = 2$ squares in each of the cardinal directions." Wait: $4 - 2 + 1 = 3$, not 2. Let's let the code settle it.

The questions: (a) the maximum branching factor when the board is huge; (b) must the location be in the state? (c) a tight upper bound on the state space in the form $p \cdot q^r$; (d) which of three heuristics are admissible; (e) if the squirrel can only move one nut per action, which search setups still find optimal plans?

### The code

```python
from collections import deque
from itertools import product
import heapq

MOVES4 = [(-1, 0), (1, 0), (0, -1), (0, 1)]   # up, down, left, right

def squirrel_actions(A, carry, here, pos, M, N, single=False):
    """Every legal action for a squirrel holding `carry` nuts on a square holding `here` nuts."""
    most_pick = min(A - carry, here)          # can't overfill paws, can't take what isn't there
    most_drop = min(carry, A - here)          # can't overfill the square
    if single:                                # the modified problem of part (e): one nut per action
        most_pick, most_drop = min(most_pick, 1), min(most_drop, 1)
    acts = [("pick", n) for n in range(1, most_pick + 1)]
    acts += [("drop", n) for n in range(1, most_drop + 1)]
    r, c = pos
    for dr, dc in MOVES4:
        for step in range(1, A - carry + 2):  # jump 1 .. A-C+1 squares
            rr, cc = r + dr * step, c + dc * step
            if 0 <= rr < M and 0 <= cc < N:
                acts.append(("move", (rr, cc)))
    return acts

for M in (5, 21):                             # the handout's 5x5 board, then a big one
    ex = squirrel_actions(A=4, carry=2, here=3, pos=(M // 2, M // 2), M=M, N=M)
    print(f"handout example on {M}x{M}:", {k: sum(a[0] == k for a in ex) for k in ("pick", "drop", "move")})
for A in range(1, 7):
    worst = max((len(squirrel_actions(A, C, k, (50, 50), 101, 101)), C, k)
                for C in range(A + 1) for k in range(A + 1))
    print(f"A={A}: max branching {worst[0]:3d} at carry={worst[1]}, square={worst[2]};  5A+4 = {5 * A + 4}")
```

```text
handout example on 5x5: {'pick': 2, 'drop': 1, 'move': 8}
handout example on 21x21: {'pick': 2, 'drop': 1, 'move': 12}
A=1: max branching   9 at carry=0, square=1;  5A+4 = 9
A=2: max branching  14 at carry=0, square=2;  5A+4 = 14
A=3: max branching  19 at carry=0, square=3;  5A+4 = 19
A=4: max branching  24 at carry=0, square=4;  5A+4 = 24
A=5: max branching  29 at carry=0, square=5;  5A+4 = 29
A=6: max branching  34 at carry=0, square=6;  5A+4 = 34
```

### What just happened

On the handout's $5 \times 5$ board the example has 2 pick-ups, 1 drop-off and 8 moves, which is exactly the shaded cross in its figure. But the reason is the *board edge*: from the centre of a $5 \times 5$ board there are only 2 squares in each direction. The rule allows 3, and on a big board you get 12 moves. So the handout's parenthetical "$A - C + 1 = 2$" is an arithmetic slip ($= 3$) that happens to give the right picture. It doesn't affect any graded answer, but if you were checking your understanding of the move rule against it, it would confuse you.

For part (a), I brute-forced every (carry, square) pair on a huge board. The maximum is always $5A + 4$, at "empty paws on a full square." Why there? Picks plus drops can never exceed $A$ together: picks are at most $A - C$ and drops at most $C$. Moves are $4(A - C + 1)$, largest when $C = 0$. With $C = 0$ there are no drops, so you want all $A$ picks available, which needs a full square. Total $A + 4(A + 1) = 5A + 4$. The official answer agrees.

### The state space, counted

Part (b) asks whether location must be in the state, and part (c) asks for the size. A state has to hold everything the successor function needs. Let's count it on a tiny board, and also check what happens if we forget the location.

```python
def successor(state, action, N):
    pos, carry, nuts = state
    kind, arg = action
    if kind == "move":
        return (arg, carry, nuts)
    i = pos[0] * N + pos[1]
    n = arg if kind == "pick" else -arg
    return (pos, carry + n, nuts[:i] + (nuts[i] - n,) + nuts[i + 1:])

def successors(state, A, M, N, single=False):
    pos, carry, nuts = state
    here = nuts[pos[0] * N + pos[1]]
    for a in squirrel_actions(A, carry, here, pos, M, N, single):
        yield a, successor(state, a, N)

M, N, A = 2, 2, 2
legal = [(pos, carry, nuts) for pos in product(range(M), range(N))
         for carry in range(A + 1) for nuts in product(range(A + 1), repeat=M * N)]
print("legal states on 2x2, A=2:", len(legal), "  bound MN(A+1)^(MN+1) =", M * N * (A + 1) ** (M * N + 1))

start = ((1, 1), 0, (0, 1, 0, 2))           # 3 nuts in total
seen, frontier = {start}, deque([start])
while frontier:
    s = frontier.popleft()
    for _, s2 in successors(s, A, M, N):
        if s2 not in seen:
            seen.add(s2); frontier.append(s2)
print("reachable from one start:", len(seen), "(total nuts is conserved)")

# Two states that differ ONLY in the squirrel's square have different successors:
a = ((0, 1), 0, (0, 2, 0, 0)); b = ((1, 0), 0, (0, 2, 0, 0))
print("can pick up from", a[0], ":", any(x[0] == "pick" for x, _ in successors(a, A, M, N)),
      "| from", b[0], ":", any(x[0] == "pick" for x, _ in successors(b, A, M, N)))
```

```text
legal states on 2x2, A=2: 972   bound MN(A+1)^(MN+1) = 972
reachable from one start: 120 (total nuts is conserved)
can pick up from (0, 1) : True | from (1, 0) : False
```

Every combination of (square, carried, nuts-on-each-square) is a legal state, so the count is exactly

$$\underbrace{MN}_{\text{where}} \cdot \underbrace{(A+1)^{MN}}_{\text{nuts on squares}} \cdot \underbrace{(A+1)}_{\text{in paws}} = MN\,(A+1)^{MN+1}.$$

That's the official $p = MN$, $q = A + 1$, $r = MN + 1$. From any one start, far fewer states are reachable because nuts are never created or destroyed, which is why the question says "upper bound." And the last line shows why location is in the state: with identical nut counts, the squirrel at one square can pick up and at another can't. The *goal test* doesn't need location (it only looks at the nest), but the *successor function* does. That's precisely the official option "True, because it's needed for the successor function."

### Admissible heuristics, tested against the truth

Part (d)'s three candidates: (1) $A$ minus the nuts on the nest; (2) $0$ at the goal, else Manhattan distance to the *closest* non-nest square with nuts; (3) the same with the *furthest*. The honest test of admissibility is to compute the true cost-to-go $h^*$ and compare.

```python
def ucs(start, A, M, N, single=False, cost_k=False):
    """Uniform-cost search to any state whose nest square holds A nuts. Returns (cost, plan)."""
    frontier, best, parent, tie = [(0, 0, start)], {start: 0}, {start: None}, 0
    while frontier:
        g, _, s = heapq.heappop(frontier)
        if s[2][0] == A:                                  # goal test on pop
            plan = []
            while parent[s] is not None:
                s, act = parent[s]; plan.append(act)
            return g, plan[::-1]
        if g > best[s]:
            continue
        for act, s2 in successors(s, A, M, N, single):
            g2 = g + (act[1] if cost_k and act[0] != "move" else 1)
            if g2 < best.get(s2, float("inf")):
                best[s2], parent[s2], tie = g2, (s, act), tie + 1
                heapq.heappush(frontier, (g2, tie, s2))
    return None, None

def h_nest(s, A):
    return A - s[2][0]

def h_dist(s, A, N, pick=min):
    pos, _, nuts = s
    if nuts[0] == A:
        return 0
    d = [abs(pos[0] - i // N) + abs(pos[1] - i % N) for i in range(1, len(nuts)) if nuts[i] > 0]
    return pick(d) if d else 0

M, N, A = 8, 1, 3                                         # a tall, thin campus
s1 = ((0, 0), 3, (0,) * 8)                                # on the nest, paws full, nest empty
s2 = ((1, 0), 1, (2, 0, 0, 0, 0, 0, 0, 1))                # one south of nest, nest needs 1 nut
for name, s in [("s1", s1), ("s2", s2)]:
    true_cost, plan = ucs(s, A, M, N)
    print(f"{name}: h* = {true_cost} via {plan};  h1 = {h_nest(s, A)}, "
          f"h2 = {h_dist(s, A, N, min)}, h3 = {h_dist(s, A, N, max)}")
```

```text
s1: h* = 1 via [('drop', 3)];  h1 = 3, h2 = 0, h3 = 0
s2: h* = 2 via [('move', (0, 0)), ('drop', 1)];  h1 = 1, h2 = 6, h3 = 6
```

All three heuristics overestimate somewhere, so none is admissible. The official answer, "None of the above," checks out. The intuition: heuristic 1 counts *nuts*, but a single drop-off moves up to $A$ nuts at once. Heuristics 2 and 3 count *squares*, but a single move jumps up to $A + 1$ squares, and anyway the squirrel may already be holding what it needs. An admissible heuristic has to be a cost the *relaxed* problem could actually achieve; counting the wrong unit breaks that.

### Part (e): one nut at a time

Now picking up or dropping off moves a single nut per action. Three proposals: (1) run UCS on the *original* successor function; (2) change the successor function to single-nut actions and run BFS; (3) keep multi-nut actions but charge $k$ for moving $k$ nuts, and run UCS.

```python
A, M, N = 2, 1, 4
start = ((0, 3), 0, (0, 0, 0, 2))          # both nuts at the far end of a 1x4 strip

def bfs_cost(start, A, M, N, single):
    depth, frontier = {start: 0}, deque([start])
    while frontier:
        s = frontier.popleft()
        if s[2][0] == A:
            return depth[s]
        for _, s2 in successors(s, A, M, N, single):
            if s2 not in depth:
                depth[s2] = depth[s] + 1; frontier.append(s2)

c1, plan1 = ucs(start, A, M, N)                       # option 1: old successor function
print("option 1 (UCS, old rules):", c1, plan1)
print("option 2 (BFS, single-nut successors):", bfs_cost(start, A, M, N, single=True))
c3, plan3 = ucs(start, A, M, N, cost_k=True)          # option 3: moving k nuts costs k
print("option 3 (UCS, cost k):", c3, plan3)
```

```text
option 1 (UCS, old rules): 5 [('pick', 2), ('move', (0, 2)), ('move', (0, 1)), ('move', (0, 0)), ('drop', 2)]
option 2 (BFS, single-nut successors): 7
option 3 (UCS, cost k): 7 [('pick', 2), ('move', (0, 2)), ('move', (0, 1)), ('move', (0, 0)), ('drop', 2)]
```

Option 1 returns a plan containing `("pick", 2)`, an action that no longer exists. It's solving a different problem, so its cost (5) is a lie about the new world. Options 2 and 3 agree on 7: in the modified problem moving $k$ nuts really does take $k$ actions, and option 3 just bundles those $k$ unit steps into one edge of cost $k$. Option 2 has all unit costs, so BFS is optimal. Official answer: options 2 and 3. Confirmed.

### By hand in the exam

- **Branching factor**: write actions as a function of the state variables ($C$, nuts here), then maximize. Ask: which actions trade off against each other (picks vs. drops share a budget of $A$), and which are independent (moves)?
- **State space**: list what the successor function and goal test read. Multiply the number of values each one can take.
- **Admissibility**: hunt for a counterexample where one action does a lot of "work." One drop moves $A$ nuts; one move jumps many squares.

<div class="algo" markdown="1">
**Algorithm card — formulating a search problem**

1. State = everything the successor function *and* goal test need, nothing more.
2. Size = product of the ranges of the state variables: here $MN \cdot (A+1)^{MN+1}$.
3. Branching factor = max over states of the number of legal actions: here $A + 4(A+1) = 5A + 4$.
4. Admissible: $0 \le h(s) \le h^*(s)$ for all $s$. To disprove it, give one state where $h > h^*$.
5. BFS is optimal only if all step costs are equal. UCS is optimal for any nonnegative costs, provided the successor function models the *real* costs and actions.
</div>

<div class="trap" markdown="1">
**Watch out (if they change the numbers)**

- If moves become "exactly 1 square" the branching factor becomes $A + 4$: picks (up to $A$) + 4 moves.
- If the goal test started depending on the squirrel's position ("return home"), location would be needed for *both* reasons, and you should tick the successor option anyway, because it's true regardless.
- "Tight upper bound" does not mean "reachable count." Don't subtract states using conservation of nuts unless they ask for reachable states.
- Option 1-type traps ("leave the successor function unchanged") are always wrong when the rules of the world change: the search will happily use actions that no longer exist.
</div>

## Problem 2 — Path Planning: Drones over Boulder

### The problem

One drone at fixed altitude delivers packages from a single fulfilment centre to a known set of subscribed houses, one delivery per trip, returning to recharge. Mountains are obstacles in the plane. The drone is holonomic, flies 10 m/s, hovers fine, and ignores wind. (a) What planning strategy gives the fastest deliveries? (b) What changes if we may pick up packages anywhere in town? (c) What if the drone is a tailsitter, whose speed depends on heading relative to the wind and which needs time (or a turning radius $r$) to change heading? (d) What if we have two drones?

These are essay questions, but the planning ideas behind them are easy to run.

### The code

```python
import math, random

MOUNTAINS = [(400, 380, 160), (720, 650, 140), (250, 800, 110)]   # (x, y, radius), metres
MARGIN = 30.0                                                     # stay this far from rock
SPEED = 10.0                                                      # m/s

def seg_clear(p, q):
    """True if the straight segment p-q keeps at least MARGIN away from every mountain."""
    (px, py), (qx, qy) = p, q
    dx, dy = qx - px, qy - py
    L2 = dx * dx + dy * dy
    for cx, cy, r in MOUNTAINS:
        t = 0.0 if L2 == 0 else max(0.0, min(1.0, ((cx - px) * dx + (cy - py) * dy) / L2))
        if math.hypot(px + t * dx - cx, py + t * dy - cy) < r + MARGIN:
            return False
    return True

def build_graph(nodes):
    adj = {n: {} for n in nodes}
    names = list(nodes)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            if seg_clear(nodes[a], nodes[b]):
                d = math.dist(nodes[a], nodes[b])
                adj[a][b] = adj[b][a] = d
    return adj

def dijkstra(adj, src):
    dist, parent, pq = {src: 0.0}, {src: None}, [(0.0, src)]
    while pq:
        d, u = heapq.heappop(pq)
        if d > dist[u]:
            continue
        for v, w in adj[u].items():
            if d + w < dist.get(v, math.inf):
                dist[v], parent[v] = d + w, u
                heapq.heappush(pq, (d + w, v))
    return dist, parent

def path_to(parent, v):
    out = []
    while v is not None:
        out.append(v); v = parent[v]
    return out[::-1]

NODES = {"FC": (100, 100), "H1": (900, 900), "H2": (600, 450), "H3": (150, 950),
         "H4": (950, 200), "H5": (720, 830), "H6": (350, 625)}   # H6 sits in a valley
dist, parent = dijkstra(build_graph(NODES), "FC")
print("houses only, unreachable:", [h for h in NODES if h not in dist])

rng = random.Random(0)                    # PRM: sprinkle extra waypoints in free space
k = 0
while "H6" not in dist:
    x, y = rng.uniform(0, 1000), rng.uniform(0, 1000)
    if seg_clear((x, y), (x, y)):
        NODES[f"s{k}"] = (x, y); k += 1
        dist, parent = dijkstra(build_graph(NODES), "FC")
print("PRM samples needed:", k)
for h in ["H1", "H3", "H6"]:
    print(f"{h}: {' -> '.join(path_to(parent, h))}   one-way {dist[h] / SPEED:5.1f} s")
```

```text
houses only, unreachable: ['H6']
PRM samples needed: 2
H1: FC -> H4 -> H1   one-way 155.8 s
H3: FC -> H4 -> H1 -> H3   one-way 230.9 s
H6: FC -> H4 -> s1 -> H6   one-way 159.8 s
```

### What just happened

This is the official answer to part (a), running. Put the fulfilment centre and the houses in a graph; connect two nodes when the straight segment between them keeps a safety margin from every mountain; run graph search. The house in the valley (H6) can't see anything directly, so the graph is disconnected, and we do what the official solution says: sprinkle probabilistic-roadmap samples until it connects. Because there's one source, a single Dijkstra run from FC gives the shortest path to *every* house at once, and since the houses are known ahead of time this is computed once and reused for every delivery. The return trip is the same path reversed. No dynamics, so an RRT would be overkill, and an MILP would be using a sledgehammer.

One honest caveat the official answer skips: a graph whose vertices are only houses plus random samples gives *good* paths, not provably *fastest* ones. For a point robot among polygonal obstacles the true shortest path bends only at obstacle corners, which is what a visibility graph captures. With round mountains and a safety margin, a dense roadmap gets you arbitrarily close. Mention that and you've answered "why" as well as "what."

### Parts (b)–(d): change the world, change the graph

```python
# (b) pick up anywhere: add the pickup point as a node, connect it, search FC -> P -> house.
NODES["P"] = (880, 420)
adj = build_graph(NODES)
dP, parP = dijkstra(adj, "P")
dist, parent = dijkstra(adj, "FC")
print(f"(b) FC->P->H6: {' -> '.join(path_to(parent, 'P') + path_to(parP, 'H6')[1:])}"
      f"  {(dist['P'] + dP['H6']) / SPEED:.1f} s")

# (c) tailsitter: speed depends on heading (wind blowing east), and turning costs time.
def edge_time(a, b):
    (ax, ay), (bx, by) = NODES[a], NODES[b]
    heading = math.atan2(by - ay, bx - ax)
    return math.dist(NODES[a], NODES[b]) / (SPEED + 3.0 * math.cos(heading))

def heading_aware(src, goal, t_change=20.0):
    """Dijkstra over (node, previous node): a turn penalty depends on TWO consecutive edges."""
    pq, best = [(0.0, src, None, [src])], {}
    while pq:
        t, u, prev, path = heapq.heappop(pq)
        if u == goal:
            return t, path
        if best.get((u, prev), math.inf) <= t:
            continue
        best[(u, prev)] = t
        for v in adj[u]:
            turn = 0.0
            if prev is not None:
                h1 = math.atan2(NODES[u][1] - NODES[prev][1], NODES[u][0] - NODES[prev][0])
                h2 = math.atan2(NODES[v][1] - NODES[u][1], NODES[v][0] - NODES[u][0])
                turn = t_change if abs(math.remainder(h2 - h1, 2 * math.pi)) > 0.01 else 0.0
            heapq.heappush(pq, (t + turn + edge_time(u, v), v, u, path + [v]))

for goal in ["H1", "H3"]:
    t, p = heading_aware("FC", goal)
    print(f"(c) tailsitter FC->{goal}: {' -> '.join(p)}  {t:.1f} s")

# (d) two drones leave FC together: individually optimal paths collide at the start.
def position(path, t):
    for a, b in zip(path, path[1:]):
        leg = math.dist(NODES[a], NODES[b]) / SPEED
        if t <= leg:
            f = t / leg
            return tuple(NODES[a][i] + f * (NODES[b][i] - NODES[a][i]) for i in range(2))
        t -= leg
    return NODES[path[-1]]

pa, pb = path_to(parent, "H6"), path_to(parent, "H1")
for delay in range(0, 200, 10):            # simplest space-time fix: stagger the launch
    sep = min(math.dist(position(pa, t), position(pb, t - delay)) if t >= delay else math.inf
              for t in range(0, 600))
    if sep >= 50:
        break
print(f"(d) H6 path {pa}, H1 path {pb}: launch drone 2 after {delay} s -> min separation {sep:.0f} m")
```

```text
(b) FC->P->H6: FC -> H4 -> P -> H2 -> s1 -> H6  168.3 s
(c) tailsitter FC->H1: FC -> H4 -> H1  157.7 s
(c) tailsitter FC->H3: FC -> H4 -> H1 -> H3  284.9 s
(d) H6 path ['FC', 'H4', 's1', 'H6'], H1 path ['FC', 'H4', 'H1']: launch drone 2 after 20 s -> min separation 78 m
```

Part (b) is cheap: the pickup point just becomes one more node, connected into the roadmap, and the trip becomes two searches glued together. That's the official answer. Part (c) is more interesting. The official answer says edge costs become heading-dependent and vertices get a heading-change time. That's right, but notice what my code had to do: a turn penalty depends on the *incoming* and *outgoing* edge together, so a plain node isn't a big enough search state any more. The search state is (node, where I came from). This is the same lesson as Problem 1(b): the state must contain whatever the cost/successor function reads. With a turning radius $r$, the official answer adds the refinement that you may only curve (instead of hovering to turn) at vertices at least $r$ from an obstacle.

Part (d): two drones that each follow their own shortest path collide at the fulfilment centre, both at $t = 0$. The fix is to plan in *joint* state-and-time. The official answer proposes a mixed-integer linear program over departure and arrival times. My code does the cheapest thing that works, prioritized planning: plan drone 1, then delay drone 2 until the space-time tubes never come within 50 m. That's not optimal in general, which is exactly why the official answer reaches for an MILP.

### By hand in the exam

There are no numbers to grind. Graders look for: (1) a named method (roadmap/visibility graph + Dijkstra/A\*), (2) the *reason* it fits (static obstacles, known goals, no dynamics, so precompute and reuse), (3) what's added when the problem changes (a node; heading-dependent costs and an expanded state; joint space-time planning and collision constraints).

<div class="algo" markdown="1">
**Algorithm card — choosing a planner**

1. Static obstacles, holonomic, many queries, known goals → roadmap (visibility graph or PRM) + Dijkstra/A\*. Build once, query many times.
2. Disconnected roadmap → add PRM samples until the needed components join.
3. Dynamics/kinodynamic constraints, single query → RRT (or RRT\*).
4. Time, discrete choices, multiple vehicles, coupling constraints → MILP over joint states and times.
5. Costs that depend on consecutive edges (turns) → augment the search state to (node, incoming edge).
</div>

<div class="trap" markdown="1">
**Watch out (if they change the numbers)**

- "Fastest" with constant speed = shortest length. If speed varies (wind, heading), the edge cost is time $= \ell / v(\theta)$, not $\ell$.
- Battery limits: here one hour at 10 m/s is 36 km, "more than enough." If the range were tight, you'd need charging stops: the battery level would enter the state.
- Edges that merely don't *intersect* mountains graze the rock. The official answer prefers a safety margin. Say so.
- Multi-robot: planning each robot alone and hoping is not a plan. Mention joint state *and time*.
</div>

## Problem 3 — MDPs: Pacman Loses Control

### The problem

Four states in a row, $A\,B\,C\,D$. Actions: left or right. The chosen direction happens with probability $p$, the *opposite* direction with probability $q$, and Pacman stays put otherwise. Physically moving right off $D$ earns $3000$ and ends the game; moving left off $A$ earns $0$ and ends the game. All other rewards are $0$.

(a) $p = 0.5$, $q = 0$, $\gamma = 2/3$: find $V^*(D)$ and $V^*(C)$. (b) Five pairs of parameter sets: which gives larger $V^*(D)$? (c) $p = 0$, $q = 0.5$, $\gamma = 0.5$, policy iteration from $\pi = (A{:}R, B{:}L, C{:}L, D{:}L)$: which states change after one improvement, and how many more changes follow? (d) Approximate Q-learning with four given features: which weights must be nonzero to produce each policy as a *strictly* greedy policy?

### The code

```python
import numpy as np

def outcomes(s, a, p, q):
    """(prob, next state or None for exit, reward) for action a in 'LR' from state index s (A=0..D=3)."""
    d = 1 if a == "R" else -1
    res = []
    for prob, move in [(p, d), (q, -d), (1 - p - q, 0)]:
        if prob > 0:
            n = s + move
            res.append((prob, None, 0.0) if n < 0 else (prob, None, 3000.0) if n > 3 else (prob, n, 0.0))
    return res

def q_value(V, s, a, p, q, gamma):
    return sum(pr * (r + (gamma * V[n] if n is not None else 0.0)) for pr, n, r in outcomes(s, a, p, q))

def value_iteration(p, q, gamma, tol=1e-10):
    V = np.zeros(4)
    while True:
        V2 = np.array([max(q_value(V, s, a, p, q, gamma) for a in "LR") for s in range(4)])
        if np.max(np.abs(V2 - V)) < tol:
            return V2
        V = V2

V = value_iteration(0.5, 0.0, 2 / 3)
print(f"(a) V*(D) = {V[3]:.2f}, V*(C) = {V[2]:.2f}")
pairs = [((0.5, 0, 0.5), (0.6, 0, 0.5)), ((0.5, 0, 1), (0.6, 0, 1)), ((0.6, 0.1, 0.5), (0.1, 0.6, 0.5)),
         ((0.1, 0, 1), (0.8, 0.1, 1)), ((0.5, 0, 0.5), (0.5, 0.1, 0.5))]
for i, (s1, s2) in enumerate(pairs, 1):
    v1, v2 = value_iteration(*s1)[3], value_iteration(*s2)[3]
    verdict = "equal" if abs(v1 - v2) < 1e-6 else ("Set I" if v1 > v2 else "Set II")
    print(f"(b{i}) I{s1}: {v1:8.2f}   II{s2}: {v2:8.2f}   -> {verdict}")
```

```text
(a) V*(D) = 2250.00, V*(C) = 1125.00
(b1) I(0.5, 0, 0.5):  2000.00   II(0.6, 0, 0.5):  2250.00   -> Set II
(b2) I(0.5, 0, 1):  3000.00   II(0.6, 0, 1):  3000.00   -> equal
(b3) I(0.6, 0.1, 0.5):  2163.54   II(0.1, 0.6, 0.5):  2163.54   -> equal
(b4) I(0.1, 0, 1):  3000.00   II(0.8, 0.1, 1):  2999.36   -> Set I
(b5) I(0.5, 0, 0.5):  2000.00   II(0.5, 0.1, 0.5):  1913.13   -> Set I
```

### What just happened

Every official answer in (a) and (b) is confirmed: $2250$ and $1125$; then Set II, equal, equal, Set I, Set I.

Part (a) by hand is one Bellman equation per state, solved like algebra. In $D$ the best action is obviously right: $V(D) = 0.5 \cdot 3000 + 0.5 \cdot \tfrac23 V(D)$, so $\tfrac23 V(D) = 1500$ and $V(D) = 2250$. Then $C$: $V(C) = 0.5 \cdot \tfrac23 \cdot 2250 + 0.5 \cdot \tfrac23 V(C)$, giving $V(C) = 1125$. Notice the 3000 isn't discounted: the reward comes with the transition $R(s,a,s')$, and $\gamma$ only multiplies the *future* value $V(s')$.

Part (b) is about intuition, and the code tells you where intuition is enough. With $\gamma = 1$ and $q = 0$, nothing bad can ever happen to you, so you get the full 3000 *eventually*: speed doesn't matter. With $q > 0$ you can be dragged left across the board, and from $A$ there's a chance of falling off the 0-reward end. (Not a large chance: $2999.4$ versus $3000$. But not zero.) And swapping $p$ and $q$ changes nothing, because you can just press the opposite button.

### Part (c): policy iteration, exactly

```python
def evaluate(pi, p, q, gamma):
    """Exact policy evaluation: solve (I - gamma P_pi) V = R_pi."""
    P, R = np.zeros((4, 4)), np.zeros(4)
    for s in range(4):
        for pr, n, r in outcomes(s, pi[s], p, q):
            R[s] += pr * r
            if n is not None:
                P[s, n] += pr
    return np.linalg.solve(np.eye(4) - gamma * P, R)

p, q, gamma = 0.0, 0.5, 0.5
pi, rounds = list("RLLL"), 0
while True:
    V = evaluate(pi, p, q, gamma)
    Q = {(s, a): q_value(V, s, a, p, q, gamma) for s in range(4) for a in "LR"}
    new = [pi[s] if Q[(s, pi[s])] >= max(Q[(s, a)] for a in "LR") - 1e-12
           else max("LR", key=lambda a: Q[(s, a)]) for s in range(4)]
    changed = ["ABCD"[s] for s in range(4) if new[s] != pi[s]]
    print(f"round {rounds}: V = {np.round(V, 1)}  Q(A,L)={Q[(0, 'L')]:.1f} Q(A,R)={Q[(0, 'R')]:.1f}"
          f"  changed: {changed or 'none'}")
    if not changed:
        break
    pi, rounds = new, rounds + 1
print("final policy:", "".join(pi))
```

```text
round 0: V = [   0.   222.2  666.7 2000. ]  Q(A,L)=55.6 Q(A,R)=0.0  changed: ['A']
round 1: V = [  74.1  222.2  666.7 2000. ]  Q(A,L)=74.1 Q(A,R)=18.5  changed: none
final policy: LLLL
```

Official answers: only $A$ changes, and then 0 more changes. Both confirmed. With $p = 0$, the button you press always does the *opposite* (half the time) or nothing. So "left" is the button that carries you toward the 3000. The initial policy already presses left in $B, C, D$; only $A$ is pressing right, which (half the time) flings Pacman off the 0-reward edge, so $V(A) = 0$. One improvement fixes $A$, and the next evaluation confirms nobody wants to change. Note the tie-breaking rule in my code: keep the current action unless another is *strictly* better. Without it, policy iteration can flip-flop between equally good actions forever.

### Part (d): which features can express which policy?

Features: $f_1 = [s = C]$, $f_2 = [a = R \wedge s = A]$, $f_3 = [a = L]$, $f_4 = [a = L \wedge s \in \{A, B\}]$. The Q-function is $Q(s,a) = \sum_i w_i f_i(s,a)$.

```python
def feats(s, a):
    return np.array([s == "C", a == "R" and s == "A", a == "L", a == "L" and s in "AB"], dtype=float)

def strictly_greedy(w, policy):
    return all(w @ feats(s, policy[i]) > w @ feats(s, "R" if policy[i] == "L" else "L")
               for i, s in enumerate("ABCD"))

grid = [np.array(w, dtype=float) for w in product(range(-3, 4), repeat=4)]
for label, policy in [("i", "RRRR"), ("ii", "RLLL"), ("iii", "LRLR"), ("iv", "RLRR")]:
    sols = [w for w in grid if strictly_greedy(w, policy)]
    if not sols:
        print(f"({label}) {policy}: Not Possible")
        continue
    must = [f"w{i + 1}" for i in range(4) if all(w[i] != 0 for w in sols)]
    print(f"({label}) {policy}: {len(sols):3d} weight vectors work; always nonzero: {must}; "
          f"e.g. w = {sols[0].astype(int).tolist()}")
```

```text
(i) RRRR: 609 weight vectors work; always nonzero: ['w3']; e.g. w = [-3, -3, -3, -3]
(ii) RLLL:  63 weight vectors work; always nonzero: ['w2', 'w3']; e.g. w = [-3, 2, 1, 0]
(iii) LRLR: Not Possible
(iv) RLRR:  35 weight vectors work; always nonzero: ['w2', 'w3', 'w4']; e.g. w = [-3, 2, -2, 3]
```

The search agrees with all four official answers: (i) $w_3$; (ii) $w_2, w_3$; (iii) not possible; (iv) $w_2, w_3, w_4$. But a grid search is evidence, not proof, so here's the two-line proof. The policy only cares about the *difference* $\Delta(s) = Q(s,R) - Q(s,L)$:

$$\Delta(A) = w_2 - w_3 - w_4,\quad \Delta(B) = -w_3 - w_4,\quad \Delta(C) = \Delta(D) = -w_3.$$

$f_1$ fires for both actions in $C$, so it cancels: $w_1$ never matters. $C$ and $D$ have the same $\Delta$, so they must choose the same action: policy (iii) is impossible. For (iv): $C, D$ right needs $w_3 < 0$; $B$ left needs $w_3 + w_4 > 0$, forcing $w_4 > 0$; $A$ right needs $w_2 > w_3 + w_4 > 0$. All three forced nonzero.

### By hand in the exam

<div class="algo" markdown="1">
**Algorithm card — MDP chain problems**

1. Write one Bellman equation per state, using the obviously best action: $V(s) = \sum_{s'} T(s,a,s')\,[R(s,a,s') + \gamma V(s')]$, with $V(\text{terminal}) = 0$.
2. Self-loops: $V = c + \gamma\,(1-p-q)\,V$ solves to $V = c / (1 - \gamma(1-p-q))$.
3. Policy iteration: evaluate (linear equations), improve ($\pi'(s) = \arg\max_a Q(s,a)$, ties keep the old action), repeat until no change.
4. Linear Q: the action choice depends only on $\Delta(s) = \sum_i w_i\,[f_i(s,R) - f_i(s,L)]$. Features equal for both actions are useless for control; states with identical $\Delta$ must act alike.
</div>

<div class="trap" markdown="1">
**Watch out (if they change the numbers)**

- $\gamma = 1$ with no risk: every policy that eventually reaches 3000 has value 3000. Speed only matters when $\gamma < 1$.
- If $q > p$, the optimal policy presses the *opposite* button. Don't assume "right is good."
- The exit reward is not discounted (it's in $R(s,a,s')$), but everything after one step is.
- "Strictly greedy" means ties are not allowed: $\Delta(s) = 0$ fails. That's why $w_3$ can't be zero in (i).
</div>

## Problem 4 — RL: Rest and ReLaxation

### The problem

A $3 \times 3$ grid world, rows $ABC$ / $DEF$ / $GHI$, with unknown $T$ and $R$. Five observed samples, all from $E$ with reward $-1$: (E, East, F), (E, East, H), (E, South, H), (E, South, H), (E, South, D). Grid-world rules: an action succeeds with probability $p$; otherwise it slides to one of the two perpendicular neighbours, each equally likely, never backwards.

Strategy 1 estimates $T$ by counting. Strategy 2 knows the rules and estimates the single number $p$, then derives $T$. Strategy 3 estimates $p$ with an exponential moving average. The questions: $\hat T(E,S,H)$ and $\hat T(E,W,D)$ under Strategy 1; $\hat p$ and $\hat T(E,W,D)$ under Strategy 2; comparisons; the EMA target; and how many Q-values Q-learning makes nonzero.

### The code

```python
from fractions import Fraction as Fr

GRID = ["ABC", "DEF", "GHI"]
POS = {ch: (r, c) for r, row in enumerate(GRID) for c, ch in enumerate(row)}
DIRS = {"North": (-1, 0), "South": (1, 0), "East": (0, 1), "West": (0, -1)}
SAMPLES = [("E", "East", "F", -1), ("E", "East", "H", -1), ("E", "South", "H", -1),
           ("E", "South", "H", -1), ("E", "South", "D", -1)]

def neighbour(s, d):
    r, c = POS[s]; dr, dc = DIRS[d]
    return GRID[r + dr][c + dc]

def perpendicular(d):
    return ["East", "West"] if d in ("North", "South") else ["North", "South"]

def T_count(s, a, s2):                                        # Strategy 1
    rel = [x for x in SAMPLES if x[0] == s and x[1] == a]
    return Fr(sum(x[2] == s2 for x in rel), len(rel)) if rel else "not enough information"

successes = [x[2] == neighbour(x[0], x[1]) for x in SAMPLES]
p_hat = Fr(sum(successes), len(successes))                    # Strategy 2

def T_rules(s, a, s2, p):
    prob = p if neighbour(s, a) == s2 else 0
    prob += sum((1 - p) / 2 for d in perpendicular(a) if neighbour(s, d) == s2)
    return prob

print("Strategy 1: T(E,South,H) =", T_count("E", "South", "H"), "| T(E,West,D) =", T_count("E", "West", "D"))
print("Strategy 2: p_hat =", p_hat, "| T(E,West,D) =", T_rules("E", "West", "D", p_hat),
      "| T(E,West,A) =", T_rules("E", "West", "A", p_hat))

# Strategy 2 vs 3: estimate a true p = 0.6 from 50 samples, many times over.
rng = np.random.default_rng(0)
flips = rng.random((20000, 50)) < 0.6
count_est = flips.mean(axis=1)
ema, ema_n = np.full(20000, 0.5), np.full(20000, 0.5)
for n in range(50):
    ema = 0.9 * ema + 0.1 * flips[:, n]                         # constant alpha = 0.1
    ema_n = (1 - 1 / (n + 1)) * ema_n + (1 / (n + 1)) * flips[:, n]   # alpha = 1/n
print(f"RMSE  count: {np.sqrt(np.mean((count_est - 0.6) ** 2)):.4f}   EMA(0.1): "
      f"{np.sqrt(np.mean((ema - 0.6) ** 2)):.4f}   EMA(1/n) equals count: {np.allclose(ema_n, count_est)}")

# Q-learning on the five samples, alpha = 0.5, gamma = 1, Q starts at 0.
Qtab = {}
for sweep in range(1, 501):
    for s, a, s2, r in SAMPLES:
        target = r + max(Qtab.get((s2, b), 0.0) for b in DIRS)
        Qtab[(s, a)] = 0.5 * Qtab.get((s, a), 0.0) + 0.5 * target
    if sweep in (1, 500):
        print(f"after {sweep} sweep(s): nonzero Q-values = "
              f"{ {k: round(v, 3) for k, v in Qtab.items() if v != 0} }")
```

```text
Strategy 1: T(E,South,H) = 2/3 | T(E,West,D) = not enough information
Strategy 2: p_hat = 3/5 | T(E,West,D) = 3/5 | T(E,West,A) = 0
RMSE  count: 0.0691   EMA(0.1): 0.1125   EMA(1/n) equals count: True
after 1 sweep(s): nonzero Q-values = {('E', 'East'): -0.75, ('E', 'South'): -0.875}
after 500 sweep(s): nonzero Q-values = {('E', 'East'): -1.0, ('E', 'South'): -1.0}
```

### What just happened

All of the official answers check out: $\hat T(E,S,H) = 2/3$; $\hat T(E,W,D)$ is not estimable by counting (no samples); $\hat p = 3/5$; $\hat T(E,W,D) = 3/5$ with the rules; option 3 for Strategy 1 vs 2; the EMA target $x$ is the success indicator; options 1 and 3 for Strategy 2 vs 3; and 2 nonzero Q-values both after one pass and at convergence.

The key move is classifying each sample as success or failure. "E, East, H" is a failure: East from $E$ is $F$, and $H$ is a perpendicular slide. "E, South, D" is also a failure. Three successes out of five: $\hat p = 3/5$. And this is the maximum-likelihood estimate even with the grid rules, since the likelihood is $p^3\left(\frac{1-p}{2}\right)^2$, maximized at $p = 3/5$; the $\frac12$ factors don't move the maximum.

Strategy 2 can say something about West although it has never seen West, because it learns *one* parameter shared by every $(s,a)$ pair. That's the whole point of the comparison question: Strategy 1 has many more parameters (one per $(s, a, s')$), needs samples of every state-action pair, and overfits (from three samples of South it concludes West-sliding from $E$ happens 1/3 of the time and East-sliding never).

The simulation makes the Strategy 2 vs 3 question concrete. The counting estimate has lower error than a constant-$\alpha$ EMA, which never stops jittering, because it keeps weighting the last few samples heavily. With $\alpha_n = 1/n$ the EMA *becomes* the count estimate, which is a nice way to remember why both claims 1 and 3 are true: the running average is a streaming way of computing the same thing.

Last, Q-learning. It only ever writes to the $(s,a)$ pair in the sample, and every sample starts at $E$ with East or South. So exactly two Q-values ever change, and they converge to $-1$ (the max over the never-updated next states stays 0).

### By hand in the exam

<div class="algo" markdown="1">
**Algorithm card — model-based estimation and Q-learning bookkeeping**

1. Direct count: $\hat T(s,a,s') = \dfrac{\#(s,a,s')}{\#(s,a)}$; undefined if $\#(s,a) = 0$.
2. Parametric: classify each sample as success/failure, $\hat p = \#\text{success}/\#\text{samples}$; then $\hat T(s,a,s') = \hat p$ for the intended cell, $(1-\hat p)/2$ for each perpendicular cell.
3. Streaming: $\hat p \leftarrow (1-\alpha)\hat p + \alpha\,x$, $x = 1$ if success else $0$. With $\alpha_n = 1/n$ this equals the count.
4. Q-learning: $Q(s,a) \leftarrow (1-\alpha)Q(s,a) + \alpha\,[r + \gamma \max_{a'} Q(s',a')]$ touches only the sampled $(s,a)$.
</div>

<div class="trap" markdown="1">
**Watch out (if they change the numbers)**

- If a sample lands *backwards* (e.g., E, South, B), it's impossible under the stated rules: your model is wrong, not just unlucky.
- If a slide would hit a wall, the agent stays put. Then $\hat T(s,a,s)$ picks up that $(1-p)/2$.
- If rewards were $0$ instead of $-1$, Q-learning would leave *every* Q-value at zero: the count of nonzero Q-values depends on the rewards, not just on which pairs were sampled.
- With $\gamma < 1$ and a nonzero reward, it's still 2. The number of Q-states that can change is the number of distinct $(s,a)$ pairs in the data.
</div>

## Problem 5 — Games: Coin Stars

### The problem

Two players walk around a grid collecting hidden coins and power pellets; the higher-power player steals coins in a collision. (a) A minimax tree: MIN at the root, three MAX children, leaves $(10, 6, -3, -1)$, $(8, -4, 2, 1)$, $(-6, -2, 4, -7)$. Which branches does alpha-beta prune? (b) If each player is paid their own coin count, is minimax still right? (c)–(f) Training an RL agent against different opponents, self-play, and when a "distance to visible coin" feature helps. (g) Features $f_1 = |x_1 - x_2| + |y_1 - y_2|$, $f_2 = l_1 - l_2$, $f_3 = 1/(\text{distance to closest pellet})$, weights $(1, 4, 2)$; P1 at $(1,1)$ with power 7, P2 at $(5,4)$ with power 3, closest pellet at $(2,1)$. Compute $Q(s,a)$. (h) After a sample with $r = 23$, $\alpha = 0.5$, $\gamma = 0.5$, what is the new $w_1$?

### The code

```python
def alphabeta(node, is_max, alpha, beta, path, seen):
    """Alpha-beta that records every leaf it evaluates, by its path from the root."""
    if not isinstance(node, list):
        seen.append(path); return node
    v = -math.inf if is_max else math.inf
    for i, child in enumerate(node):
        val = alphabeta(child, not is_max, alpha, beta, path + (i,), seen)
        if is_max:
            v = max(v, val)
            if v > beta: return v
            alpha = max(alpha, v)
        else:
            v = min(v, val)
            if v < alpha: return v
            beta = min(beta, v)
    return v

def pruned(tree):
    seen = []
    val = alphabeta(tree, False, -math.inf, math.inf, (), seen)    # MIN at the root
    leaves = [(i, j) for i, sub in enumerate(tree) for j in range(len(sub))]
    return val, [tree[i][j] for i, j in leaves if (i, j) not in seen]

TREE = [[10, 6, -3, -1], [8, -4, 2, 1], [-6, -2, 4, -7]]
print("given tree:   value = %s, pruned leaves = %s" % pruned(TREE))
print("change 8->12: value = %s, pruned leaves = %s" % pruned([[10, 6, -3, -1], [12, -4, 2, 1], [-6, -2, 4, -7]]))
print("change -6->11: value = %s, pruned leaves = %s" % pruned([[10, 6, -3, -1], [8, -4, 2, 1], [11, -2, 4, -7]]))

# (e) self-play: always best-respond to your previous self in rock-paper-scissors.
BEATS = {"rock": "paper", "paper": "scissors", "scissors": "rock"}
me, history = "rock", []
for _ in range(7):
    history.append(me); me = BEATS[me]
print("self-play best responses:", " -> ".join(history))

# (g) linear Q-value
p1, p2, l1, l2, pellet = (1, 1), (5, 4), 7, 3, (2, 1)
f = np.array([abs(p1[0] - p2[0]) + abs(p1[1] - p2[1]), l1 - l2,
              1 / (abs(p1[0] - pellet[0]) + abs(p1[1] - pellet[1]))])
w = np.array([1.0, 4.0, 2.0])
print("features:", f.tolist(), " Q(s,a) =", w @ f)

# (h) the update needs max_a' Q(s',a'), which the sample doesn't give us
for maxQ_next in [0, 10, 25]:
    diff = 23 + 0.5 * maxQ_next - w @ f
    print(f"if max Q(s',a') = {maxQ_next:2d}: w1_new = {w[0] + 0.5 * diff * f[0]:.2f}")
```

```text
given tree:   value = 4, pruned leaves = []
change 8->12: value = 4, pruned leaves = [-4, 2, 1]
change -6->11: value = 8, pruned leaves = [-2, 4, -7]
self-play best responses: rock -> paper -> scissors -> rock -> paper -> scissors -> rock
features: [7.0, 4.0, 1.0]  Q(s,a) = 25.0
if max Q(s',a') =  0: w1_new = -6.00
if max Q(s',a') = 10: w1_new = 11.50
if max Q(s',a') = 25: w1_new = 37.75
```

### What just happened

Part (a): no pruning at all, which matches the official answer "None." But the official explanation, "all possible paths must be considered to determine the optimal strategy," is wrong as a *reason*: that sentence would be true of every game tree, and yet alpha-beta prunes in plenty of them. The real reason is the numbers. After the first MAX child, MIN at the root knows it can hold MAX to $10$ ($\beta = 10$). A later MAX node could be cut off only if one of its leaves reached at least $10$, proving MIN would never go there. The middle subtree's leaves are $8, -4, 2, 1$, all below $10$, and its value $8$ lowers $\beta$ to $8$. The last subtree's leaves $-6, -2, 4, -7$ never reach $8$. So every leaf must be looked at. Change the $8$ to $12$, and the instant MAX sees 12 the rest of that subtree is pruned (three leaves). Put an $11$ first in the last subtree, and its three siblings are pruned. That's the explanation you want in your head.

Part (b): paying each player their own coins makes the game *not zero-sum*. Your opponent gaining doesn't mean you lose. You can still draw a game tree, but each node carries a pair of utilities, and minimax (one number, opposite goals) no longer applies. So "No, but not for the reason above." Correct.

Parts (c) and (d) are about distribution shift: train against the opponent you'll face. Training against Oswald's own policy is the best preparation for playing Oswald. Against novices who are bad in unknown ways, no fixed sub-optimal sparring partner is *guaranteed* to be better.

Part (e) is the rock-paper-scissors loop the code prints: in self-play, the best response to your current self keeps changing, so the weights need not converge. The other three options are false: a bad opponent still teaches you basics; the best response *does* change over training; and you still need exploration because your initial Q-values can be arbitrarily wrong.

Part (f): the "closest visible coin" feature is most valuable when coins are *sparse* (you won't stumble on them by luck) and *frequently revealed* (there's information to act on). The official answer picks that option, and also accepted "equally useful" with a reasonable argument about relative advantage.

Part (g): $Q = 1 \cdot 7 + 4 \cdot 4 + 2 \cdot 1 = 25$. Confirmed.

Part (h): "not enough information." Confirmed, and the code shows why it's a nasty trap. If you forget the $\gamma \max_{a'} Q(s',a')$ term (equivalently set it to 0), you get $w_1 = 1 + 0.5 \cdot (23 - 25) \cdot 7 = -6$, and $-6$ is one of the listed options! The sample $(s, a, r)$ doesn't tell us $s'$, so we can't compute the target. Unless the problem says the episode ended, you can't assume the next value is 0.

### By hand in the exam

<div class="algo" markdown="1">
**Algorithm card — alpha-beta and approximate Q-learning**

1. Alpha-beta: MAX nodes raise $\alpha$, MIN nodes lower $\beta$. At a MAX node, stop as soon as $v > \beta$ (CS188 convention; some versions use $\ge$). At a MIN node, stop as soon as $v < \alpha$.
2. A child subtree is pruned only when a value inside it crosses the bound set by its *earlier siblings*. Check each leaf against the current bound.
3. Approximate Q: $Q(s,a) = \sum_i w_i f_i(s,a)$.
4. Update: $\text{diff} = [r + \gamma \max_{a'} Q(s',a')] - Q(s,a)$, then $w_i \leftarrow w_i + \alpha\,\text{diff}\,f_i(s,a)$.
</div>

<div class="trap" markdown="1">
**Watch out (if they change the numbers)**

- Ties: with leaves equal to the bound, whether you prune depends on $>$ versus $\ge$. State your convention.
- Root is MIN here (inverted triangle). If you run it as MAX you get a different value and different pruning.
- In the update, $f_i$ is the feature at $(s,a)$, not $(s',a')$. Here $f_1 = 7$, which turns a diff of $-2$ into a change of $-7$.
- A sample written $(s, a, r)$ without $s'$ is a warning sign: you can't build the TD target.
</div>

## Problem 6 — Probabilistic Inference

### The problem

(a) Two Bayes nets over $A, B, C, D$. Net 1: $D \to B \leftarrow A \to C$. Net 2: $A \to B$, $A \to C$, $B \to D$, $C \to D$. Write $P(A{=}1, B{=}0, C{=}1, D{=}0)$ using only CPT entries.

(b) Net: $A \to C \leftarrow B$, $B \to D$, $C \to E$, $C \to F$. With $P(a) = 0.9$, $P(b) = 0.2$, $P(c \mid a,b) = 0.1$, $P(c \mid a,\neg b) = 0.8$, $P(c \mid \neg a,b) = 0.7$, $P(c \mid \neg a,\neg b) = 0.4$, $P(d \mid b) = 0.1$, $P(d \mid \neg b) = 0.8$, $P(e \mid c) = 0.7$, $P(e \mid \neg c) = 0.2$, $P(f \mid c) = 0.2$, $P(f \mid \neg c) = 0.9$. Compute $P(e)$ by variable elimination.

### The code

```python
def factorization(parents, assignment):
    """Product of CPT entries for a full assignment, in topological order."""
    order, done = [], set()
    while len(order) < len(parents):
        for v in sorted(parents):
            if v not in done and all(p in done for p in parents[v]):
                order.append(v); done.add(v)
    terms = []
    for v in order:
        given = ",".join(f"{p}={assignment[p]}" for p in parents[v])
        terms.append(f"P({v}={assignment[v]}" + (f"|{given})" if given else ")"))
    return " ".join(terms)

x = {"A": 1, "B": 0, "C": 1, "D": 0}
print("net 1:", factorization({"A": [], "D": [], "B": ["D", "A"], "C": ["A"]}, x))
print("net 2:", factorization({"A": [], "B": ["A"], "C": ["A"], "D": ["B", "C"]}, x))

# ---- (b) variable elimination with explicit factors ----
def cpt(var, parents, p_true):
    """p_true maps a tuple of parent values to P(var=True | parents)."""
    table = {}
    for pa in product([True, False], repeat=len(parents)):
        pt = p_true[pa]
        table[pa + (True,)], table[pa + (False,)] = pt, 1 - pt
    return (tuple(parents) + (var,), table)

def multiply(f, g):
    vars_ = f[0] + tuple(v for v in g[0] if v not in f[0])
    table = {}
    for vals in product([True, False], repeat=len(vars_)):
        a = dict(zip(vars_, vals))
        table[vals] = f[1][tuple(a[v] for v in f[0])] * g[1][tuple(a[v] for v in g[0])]
    return (vars_, table)

def sum_out(var, f):
    i = f[0].index(var)
    table = {}
    for vals, p in f[1].items():
        key = vals[:i] + vals[i + 1:]
        table[key] = table.get(key, 0.0) + p
    return (f[0][:i] + f[0][i + 1:], table)

FACTORS = [cpt("A", [], {(): 0.9}), cpt("B", [], {(): 0.2}),
           cpt("C", ["A", "B"], {(True, True): 0.1, (True, False): 0.8, (False, True): 0.7, (False, False): 0.4}),
           cpt("D", ["B"], {(True,): 0.1, (False,): 0.8}),
           cpt("E", ["C"], {(True,): 0.7, (False,): 0.2}),
           cpt("F", ["C"], {(True,): 0.2, (False,): 0.9})]

factors = list(FACTORS)
for var in ["D", "F", "A", "B", "C"]:
    used = [f for f in factors if var in f[0]]
    joined = used[0]
    for g in used[1:]:
        joined = multiply(joined, g)
    new = sum_out(var, joined)
    factors = [f for f in factors if var not in f[0]] + [new]
    pretty = {k: round(v, 4) for k, v in new[1].items()}
    print(f"eliminate {var}: join {len(used)} factor(s) over {joined[0]} -> f{new[0]} = {pretty}")
print("P(e) =", round(factors[0][1][(True,)], 6))

brute = 0.0                                    # sanity check: sum the full joint over 32 worlds
for a, b, c, d, fv in product([True, False], repeat=5):
    world = {"A": a, "B": b, "C": c, "D": d, "E": True, "F": fv}
    term = 1.0
    for vars_, table in FACTORS:
        term *= table[tuple(world[v] for v in vars_)]
    brute += term
print("P(e) by enumeration =", round(brute, 6))
```

```text
net 1: P(A=1) P(C=1|A=1) P(D=0) P(B=0|D=0,A=1)
net 2: P(A=1) P(B=0|A=1) P(C=1|A=1) P(D=0|B=0,C=1)
eliminate D: join 1 factor(s) over ('B', 'D') -> f('B',) = {(True,): 1.0, (False,): 1.0}
eliminate F: join 1 factor(s) over ('C', 'F') -> f('C',) = {(True,): 1.0, (False,): 1.0}
eliminate A: join 2 factor(s) over ('A', 'B', 'C') -> f('B', 'C') = {(True, True): 0.16, (True, False): 0.84, (False, True): 0.76, (False, False): 0.24}
eliminate B: join 3 factor(s) over ('B', 'C') -> f('C',) = {(True,): 0.64, (False,): 0.36}
eliminate C: join 3 factor(s) over ('C', 'E') -> f('E',) = {(True,): 0.52, (False,): 0.48}
P(e) = 0.52
P(e) by enumeration = 0.52
```

### What just happened

Part (a) is mechanical: one factor per node, each conditioned on exactly its parents. My output matches the official answers (the order of the factors doesn't matter, and $P(B{=}0 \mid D{=}0, A{=}1)$ is the same as $P(B{=}0 \mid A{=}1, D{=}0)$).

Part (b): the official answer is $P(e) = 0.52$, and both variable elimination and brute-force enumeration agree. But look at how *little* work VE needs once you choose a good order. Eliminating $D$ first gives a factor of all ones: $\sum_d P(d \mid B) = 1$. Same with $F$. These are *barren* nodes: non-evidence leaves below the query contribute nothing, and you can delete them before you start. Then eliminate $A$ and $B$ to get $P(C) = \langle 0.64, 0.36 \rangle$, and finally

$$P(e) = P(e \mid c)P(c) + P(e \mid \neg c)P(\neg c) = 0.7 \cdot 0.64 + 0.2 \cdot 0.36 = 0.448 + 0.072 = 0.52.$$

A remark on the official solution: the question says "show the factors for a given elimination ordering," but the official write-up expands everything into eight products of four numbers. That's enumeration, not variable elimination. It gets the right number, but it's the method VE was invented to avoid. If the exam asks for factors, show them as the code does: name each new factor, its variables, and its table.

### By hand in the exam

<div class="algo" markdown="1">
**Algorithm card — variable elimination**

1. Prune barren nodes (non-query, non-evidence leaves, recursively): here $D$ and $F$.
2. Start with one factor per CPT, evidence instantiated.
3. For each hidden variable $H$ in the order: multiply all factors mentioning $H$, then sum $H$ out: $f_{\text{new}}(\cdot) = \sum_h \prod_i f_i(\cdot, h)$.
4. Multiply the remaining factors and normalize.

$$P(C) = \sum_{a,b} P(a)P(b)P(C \mid a, b),\qquad P(e) = \sum_c P(e \mid c)P(c)$$

*Cost* is dominated by the largest factor created, which depends on the elimination order.
</div>

<div class="trap" markdown="1">
**Watch out (if they change the numbers)**

- If they ask $P(e \mid d)$, $D$ is evidence and no longer barren: you must keep $P(d \mid B)$, and $B$'s distribution shifts. ($D$ only carries information through $B$.)
- If they ask $P(e \mid f)$: $F$ is a child of $C$, so the evidence flows back up to $C$. Don't drop $F$.
- $A$ and $B$ are independent a priori (so $P(A,B) = P(A)P(B)$), but *not* given $C$: explaining away.
- In part (a), condition each node on *all* of its parents and nothing else. $D$ in net 2 has two parents.
</div>

## Problem 7 — HMMs: Is Nick Well-Rested?

### The problem

Three conceptual questions first. (i) If we only filter, can we discard the observation history? (ii) If we want the marginals of the last ten states, must we keep the whole history? (iii) Could importance sampling replace forward-backward for state marginals?

Then a story. Nick is either well-rested ($W$) or tired ($T$). If $W$, he's early ($E$) with probability 0.8; if $T$, he's late ($L$) with probability 0.7. $P(W \to W) = 0.75$, $P(T \to T) = 0.5$. Prior $P(S_0 = W) = 0.9$. Observations: $O_1 = L$, $O_2 = E$. Find $P(S_1 = W \mid O_1)$, $P(S_2 = W \mid O_{1:2})$, and the prediction $P(S_3 = W \mid O_{1:2})$, to three decimals.

### The code

```python
T_NICK = np.array([[0.75, 0.25],       # from W: to W, to T
                   [0.50, 0.50]])      # from T
O_NICK = {"E": np.array([0.8, 0.3]),   # P(early | W), P(early | T)
          "L": np.array([0.2, 0.7])}

b = np.array([0.9, 0.1])
print(f"P(S0=W) = {b[0]:.3f}")
for t, obs in enumerate(["L", "E"], start=1):
    pred = T_NICK.T @ b                               # elapse time
    unnorm = pred * O_NICK[obs]                       # weight by evidence
    b = unnorm / unnorm.sum()                         # normalize
    print(f"t={t}: predict W={pred[0]:.4f}  x P({obs}|.) -> {unnorm.round(4)}  -> P(S{t}=W|O1:{t}) = {b[0]:.3f}")
print(f"P(S3=W|O1:2) = {(T_NICK.T @ b)[0]:.3f}   (prediction: no evidence at t=3)")

# (i)/(ii) the last ten marginals need only the belief at t-10 plus the last ten observations.
rng = np.random.default_rng(0)
Tr, Em = np.array([[0.8, 0.2], [0.3, 0.7]]), np.array([[0.9, 0.1], [0.2, 0.8]])
obs = rng.integers(0, 2, size=30)

def forward_backward(prior, ys):
    f, fs = prior, []
    for y in ys:
        f = (Tr.T @ f) * Em[:, y]; f = f / f.sum(); fs.append(f)
    bmsg, post = np.ones(2), [None] * len(ys)
    for t in range(len(ys) - 1, -1, -1):
        post[t] = fs[t] * bmsg / (fs[t] * bmsg).sum()
        bmsg = Tr @ (Em[:, ys[t]] * bmsg)
    return np.array(post)

full = forward_backward(np.array([0.5, 0.5]), obs)[-10:]
belief20 = forward_backward(np.array([0.5, 0.5]), obs[:20])[-1]      # filtered belief at t=20
window = forward_backward(belief20, obs[20:])
print("last-10 marginals from full history == from belief@20 + last 10 obs:", np.allclose(full, window))

# (iii) likelihood weighting (importance sampling) for Nick's S3
n = 200000
S = [rng.random(n) < 0.9]                              # True = W
for t in range(3):
    S.append(rng.random(n) < np.where(S[-1], 0.75, 0.5))
wts = np.where(S[1], 0.2, 0.7) * np.where(S[2], 0.8, 0.3)   # P(O1=L|S1) P(O2=E|S2)
print(f"likelihood weighting estimate of P(S3=W|O1:2): {np.sum(wts * S[3]) / np.sum(wts):.3f}")
```

```text
P(S0=W) = 0.900
t=1: predict W=0.7250  x P(L|.) -> [0.145  0.1925]  -> P(S1=W|O1:1) = 0.430
t=2: predict W=0.6074  x P(E|.) -> [0.4859 0.1178]  -> P(S2=W|O1:2) = 0.805
P(S3=W|O1:2) = 0.701   (prediction: no evidence at t=3)
last-10 marginals from full history == from belief@20 + last 10 obs: True
likelihood weighting estimate of P(S3=W|O1:2): 0.701
```

### What just happened

The table matches the official one exactly: $0.900$, $0.430$, $0.805$, $0.701$.

The hand computation is the forward algorithm, two moves per step. **Elapse**: $P(S_1 = W) = 0.9 \cdot 0.75 + 0.1 \cdot 0.5 = 0.725$. **Observe** $L$: multiply by $P(L \mid \cdot)$, giving $0.725 \cdot 0.2 = 0.145$ and $0.275 \cdot 0.7 = 0.1925$; normalize, $0.145 / 0.3375 = 0.430$. Elapse again: $0.430 \cdot 0.75 + 0.570 \cdot 0.5 = 0.607$. Observe $E$: $0.607 \cdot 0.8 = 0.486$ versus $0.393 \cdot 0.3 = 0.118$, so $0.805$. Then Friday has no observation, so it's a pure elapse: $0.805 \cdot 0.75 + 0.195 \cdot 0.5 = 0.701$.

Two things in the official solution deserve a correction. First, the observation table in part (c) labels its first row "$O_i = W$." Observations are $E$ or $L$; $W$ is a *state*. The row should read $O_i = E$ (the numbers $0.8$ and $0.3$ are right for "early"). It's a typo, but if you're staring at it at 2 a.m. wondering why an observation can be "well-rested," now you know. Second, the story says the regrade is asked "after class one Wednesday" while the target is "the Friday recitation" $S_3$. Don't let that confuse you: the only thing that matters is that $S_3$ has no observation, so the last step is prediction, not filtering.

The conceptual answers check out too. (i) Yes: the filtered belief is a sufficient summary of the past, which is why the code above only carries `b` forward. (ii) No: the code shows that the smoothed marginals of the last ten states, computed from the full 30-step history, equal those computed from the *belief at step 20* plus the last ten observations. You need a summary of the past, not the past itself. (iii) Yes: likelihood weighting, which is importance sampling with the prior as the proposal, estimates $0.701$ from samples. It's less efficient than exact forward-backward on a two-state HMM, but it's valid.

### By hand in the exam

<div class="algo" markdown="1">
**Algorithm card — HMM filtering and prediction**

1. Elapse: $B'(X_{t+1}) = \sum_{x_t} P(X_{t+1} \mid x_t)\,B(x_t)$.
2. Observe: $B(X_{t+1}) \propto P(e_{t+1} \mid X_{t+1})\,B'(X_{t+1})$, then normalize.
3. Predict without evidence: repeat step 1 only.
4. Smoothing a window: forward message at the window's start, then forward-backward inside the window.

Two states make the arithmetic tiny: keep only $P(W)$; $P(T) = 1 - P(W)$.
</div>

<div class="trap" markdown="1">
**Watch out (if they change the numbers)**

- Read the transition table by column here: columns are "from" ($S_i$), rows are "to" ($S_{i+1}$). The ch12 code uses rows as "from." Same numbers, transposed.
- "Late with probability 0.7 when tired" means $P(E \mid T) = 0.3$. Fill in complements carefully.
- If the observation came at $t = 3$ too, you'd do one more observe step; without it, $P(S_3)$ is a prediction and is pulled toward the stationary distribution ($2/3$ for $W$ here).
- Normalize *after* multiplying by the evidence, not before. And don't normalize the prediction step: it's already a distribution.
</div>

## The whole chapter on one napkin

- **Verify, don't trust.** Every number in problems 1–7 of the 2024 practice final checks out in code: $5A + 4$; $MN(A+1)^{MN+1}$; none admissible; options 2 & 3; $2250 / 1125$; II, =, =, I, I; A then 0; $w_3$ / $w_2 w_3$ / impossible / $w_2 w_3 w_4$; $2/3$, n/a, $3/5$, $3/5$; 2 and 2; no pruning; 25; not enough info; $0.52$; $0.430 / 0.805 / 0.701$.
- **What's wrong in the key:** the squirrel example's "$A - C + 1 = 2$" is really 3 (the $5 \times 5$ board edge hides the slip); the HMM observation row "$O_i = W$" should be "$O_i = E$"; the alpha-beta explanation gives a non-reason (the numbers simply never cross the bound); the "VE" solution is really enumeration.
- **State = what the successor function and goal test read.** Location is in the squirrel state for the successor function; heading is in the tailsitter state because turn costs span two edges.
- **Admissibility dies when one action does a lot of work.** One drop moves $A$ nuts, one move jumps $A + 1$ squares. Find that action, build the counterexample.
- **Changing the rules means changing the successor function.** UCS on the old model finds plans with actions that no longer exist.
- **MDP chains are algebra.** One Bellman equation per state, self-loops solve as $V = c/(1 - \gamma\,p_{\text{stay}})$; $\gamma = 1$ without risk makes speed irrelevant.
- **Linear Q can only see feature differences between actions.** Features equal across actions are dead weight; states with identical differences must act alike.
- **Fewer parameters, less data.** Estimating one $p$ beats counting every $T(s,a,s')$; the running average with $\alpha_n = 1/n$ *is* the count.
- **$(s, a, r)$ without $s'$ can't be a Q-learning update.** The tempting $-6$ is what you get by silently dropping $\gamma \max Q(s',a')$.
- **Forward algorithm = elapse, multiply, normalize.** Prediction is elapse only. The belief summarizes the whole past.
