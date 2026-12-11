"""Runnable code for ch19_practice_final_part1 of the PADM Feynman-style book.
All code blocks from the chapter, in order. Run: python ch19_practice_final_part1.py"""
# ---- block 1 ----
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


# ---- block 2 ----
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


# ---- block 3 ----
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


# ---- block 4 ----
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


# ---- block 5 ----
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


# ---- block 6 ----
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


# ---- block 7 ----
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


# ---- block 8 ----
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


# ---- block 9 ----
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


# ---- block 10 ----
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


# ---- block 11 ----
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


# ---- block 12 ----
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


# ---- block 13 ----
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
