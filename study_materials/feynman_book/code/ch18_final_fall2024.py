"""Runnable code for ch18_final_fall2024 of the PADM Feynman-style book.
All code blocks from the chapter, in order. Run: python ch18_final_fall2024.py"""
# ---- block 1 ----
import itertools, math, random
from collections import Counter, deque
from fractions import Fraction as Fr
import numpy as np

# ---- Q1: Robo-Maze. What can Robo legally do in each cell? ----
def robo_actions(r, c, M, N, component_here, carrying, A):
    acts = []
    for name, dr, dc in (("up", -1, 0), ("down", 1, 0), ("left", 0, -1), ("right", 0, 1)):
        if 0 <= r + dr < M and 0 <= c + dc < N:      # can't walk off the grid
            acts.append(name)
    if component_here and carrying < A:              # 'pick' needs the carried count!
        acts.append("pick")
    if (r, c) == (M - 1, N - 1) and carrying > 0:    # drop-off is the bottom-right corner
        acts.append("drop")
    return acts

M, N, A = 4, 5, 2
legal = {(r, c): robo_actions(r, c, M, N, True, 1, A) for r in range(M) for c in range(N)}
print("action TYPES in the problem:   6")
print("most LEGAL actions in a cell: ", max(len(a) for a in legal.values()), "(interior cell, component there)")
print("legal at the drop-off corner: ", legal[(M - 1, N - 1)])

def robo_state_count(M, N, A, D):
    robo_pos  = M * N             # where Robo is
    carried   = A + 1             # 0..A components in hand
    leftovers = 2 ** (M * N)      # which squares still hold a component
    drones    = (4 * M * N) ** D  # each drone: a cell and one of 4 headings
    return robo_pos * carried * leftovers * drones   # puddles are fixed: not state

print("states for M=4, N=5, A=2, D=1:", robo_state_count(4, 5, 2, 1))
print("states for M=4, N=5, A=2, D=2:", robo_state_count(4, 5, 2, 2))


# ---- block 2 ----
# ---- Q2: a three-player max^n tree. Index 0 = Left, 1 = Middle, 2 = Right. ----
WHO = {"L": 0, "M": 1, "R": 2}
GAME = ("L", [("a", ("M", [("c", ("R", [("g", (8, 2, -10))])),
                            ("d", ("R", [("h", (-8, -1, 9)), ("i", (-10, 0, 10))]))])),
              ("b", ("M", [("e", ("R", [("j", (-9, 4, 5))])),
                            ("f", ("R", [("k", (-5, 10, -5)), ("l", (-2, 8, -6))]))]))])

def is_leaf(node):
    return not isinstance(node[0], str)

def maxn(node, record=None, name="root"):
    """Each player picks the child whose vector is best in ITS OWN component (ties: leftmost)."""
    if is_leaf(node):
        return node
    me, best = WHO[node[0]], None
    for edge, child in node[1]:
        v = maxn(child, record, edge)
        if best is None or v[me] > best[me]:
            best = v
    if record is not None:
        record[name] = best
    return best

vals = {}
maxn(GAME, vals)
for name in ("root", "a", "b", "c", "d", "e", "f"):
    label = "root" if name == "root" else f"node under ({name})"
    print(f"{label:>16}: {vals[name]}")


# ---- block 3 ----
# Brute-force pruning test. Unknowns = leaves under the edge + each subtree to the right of the
# edge's path (one unknown vector each, since such a subtree can produce any vector at all).
def get(node, path):
    return node if not path else get(node[1][path[0]][1], path[1:])

def put(node, path, new):                     # copy of the tree with get(node, path) replaced
    if not path:
        return new
    kids = list(node[1]); e, ch = kids[path[0]]
    kids[path[0]] = (e, put(ch, path[1:], new))
    return (node[0], kids)

def cut(node, path):                          # copy of the tree with that edge deleted
    kids = list(node[1])
    if len(path) == 1:
        return (node[0], kids[:path[0]] + kids[path[0] + 1:])
    e, ch = kids[path[0]]
    kids[path[0]] = (e, cut(ch, path[1:]))
    return (node[0], kids)

def find(node, label, path=()):
    if is_leaf(node):
        return None
    for i, (e, ch) in enumerate(node[1]):
        hit = path + (i,) if e == label else find(ch, label, path + (i,))
        if hit:
            return hit

def leaf_paths(node, path=()):
    if is_leaf(node):
        return [path]
    return [p for i, (e, ch) in enumerate(node[1]) for p in leaf_paths(ch, path + (i,))]

def unknown_slots(tree, path):
    slots = [path + p for p in leaf_paths(get(tree, path))]
    for d in range(len(path)):                # right-hand siblings of every node on the path
        parent = path[:d]
        slots += [parent + (j,) for j in range(path[d] + 1, len(get(tree, parent)[1]))]
    return slots

def prunable(tree, label, lo, hi):
    vecs = [(x, y, -x - y) for x in range(lo, hi + 1) for y in range(lo, hi + 1) if lo <= -x - y <= hi]
    random.Random(0).shuffle(vecs)            # order only affects how fast a counterexample shows up
    path = find(tree, label)
    slots = unknown_slots(tree, path)
    for fill in itertools.product(vecs, repeat=len(slots)):
        t = tree
        for s, v in zip(slots, fill):
            t = put(t, s, v)
        if maxn(t)[0] != maxn(cut(t, path))[0]:
            return "NOT prunable, e.g. unknowns = " + str(list(fill))
    return "prunable"

print("(b) zero-sum only (a wide box [-20,20] stands in for 'no bounds'):")
for e in "fil":
    print(f"   ({e})", prunable(GAME, e, -20, 20))
print("(c) zero-sum AND every utility in [-10,10]:")
for e in "fil":
    print(f"   ({e})", prunable(GAME, e, -10, 10))


# ---- block 4 ----
# (d) Two-player alpha-beta vs minimax: compare the value returned at every internal node.
def mm_all(node, is_max, path, out):
    if isinstance(node, int):
        return node
    vs = [mm_all(ch, not is_max, path + (i,), out) for i, ch in enumerate(node)]
    out[path] = max(vs) if is_max else min(vs)
    return out[path]

def ab_all(node, is_max, alpha, beta, path, out, seen):
    if isinstance(node, int):
        seen.append(node)
        return node
    v = -math.inf if is_max else math.inf
    for i, ch in enumerate(node):
        w = ab_all(ch, not is_max, alpha, beta, path + (i,), out, seen)
        if is_max:
            v = max(v, w)
            if v >= beta: break                 # same convention as Chapter 7
            alpha = max(alpha, v)
        else:
            v = min(v, w)
            if v <= alpha: break
            beta = min(beta, v)
    out[path] = v
    return v

def random_tree(depth, b, rng):
    return rng.randint(0, 20) if depth == 0 else [random_tree(depth - 1, b, rng) for _ in range(b)]

rng = random.Random(0)
root_ok = left_ok = other_ok = other_n = leaves_seen = 0
TRIALS = 300
for _ in range(TRIALS):
    t = random_tree(4, 3, rng)
    exact, fast, seen = {}, {}, []
    mm_all(t, True, (), exact)
    ab_all(t, True, -math.inf, math.inf, (), fast, seen)
    leaves_seen += len(seen)
    root_ok += exact[()] == fast[()]
    left_ok += all(exact[p] == fast[p] for p in [(), (0,), (0, 0), (0, 0, 0)])
    for p in fast:
        if p.count(0) != len(p):                # not on the leftmost spine
            other_n += 1
            other_ok += exact[p] == fast[p]
print(f"root value equal to minimax:        {root_ok}/{TRIALS} trees")
print(f"whole leftmost spine equal:         {left_ok}/{TRIALS} trees")
print(f"other visited nodes equal:          {other_ok}/{other_n} = {other_ok / other_n:.0%}")
print(f"leaves looked at: {leaves_seen / TRIALS:.1f} of {3 ** 4} on average")


# ---- block 5 ----
# ---- Q3: sampling planners in an empty unit square, start (0,0), goal (1,1). ----
START, GOAL = np.array([0.0, 0.0]), np.array([1.0, 1.0])

def prm_length(n, radius, seed, goal_copies=1):
    """PRM: sample n points, connect every pair closer than radius, Dijkstra from START."""
    rng = np.random.default_rng(seed)
    pts = np.vstack([START] + [GOAL] * goal_copies + [rng.random((n, 2))])
    D = np.linalg.norm(pts[:, None] - pts[None], axis=2)
    dist = np.full(len(pts), np.inf); dist[0] = 0.0
    done = np.zeros(len(pts), bool)
    while not done.all():
        u = int(np.argmin(np.where(done, np.inf, dist)))
        if dist[u] == np.inf:
            break
        done[u] = True
        nbr = (D[u] <= radius) & ~done
        dist[nbr] = np.minimum(dist[nbr], dist[u] + D[u, nbr])
    return dist[1:1 + goal_copies].min()       # every copy sits at the goal

def rrt_run(seed, goal_bias, step=0.1, max_iters=5000):
    """RRT: grow toward random samples (or toward GOAL with prob goal_bias)."""
    rng = np.random.default_rng(seed)
    nodes, cost = [START], [0.0]
    for it in range(1, max_iters + 1):
        target = GOAL if rng.random() < goal_bias else rng.random(2)
        near = int(np.argmin(np.linalg.norm(np.array(nodes) - target, axis=1)))
        d = target - nodes[near]; L = np.linalg.norm(d)
        new = target if L <= step else nodes[near] + d * (step / L)
        nodes.append(new); cost.append(cost[near] + min(L, step))
        if np.linalg.norm(new - GOAL) <= step:  # close enough: connect straight to the goal
            return it, cost[-1] + np.linalg.norm(new - GOAL)
    return max_iters, math.inf

print("optimal length: %.3f" % math.sqrt(2))
for seed in range(3):
    one, three = prm_length(150, 0.2, seed, 1), prm_length(150, 0.2, seed, 3)
    print(f"PRM seed {seed}: length {one:.3f}   with the goal sampled 3 times: {three:.3f}")
for bias in (0.0, 0.1):
    runs = [rrt_run(s, bias) for s in range(20)]
    its = np.mean([r[0] for r in runs]); length = np.mean([r[1] for r in runs])
    print(f"RRT goal bias {bias:.1f}: {its:6.1f} iterations to reach goal, mean length {length:.3f}")


# ---- block 6 ----
# ---- Q4: Indiana's corridor. Inspect in square s pays 4**s (d = 5 - s). ----
SQ = [1, 2, 3, 4, 5]
RINS = {s: 4 ** s for s in SQ}

def nxt(s):
    return min(s + 1, 5)

def q_dungeon(V, s, a, g, p):
    if a == "inspect":
        return RINS[s] + g * V[s]
    return g * (p * V[nxt(s)] + (1 - p) * V[s])          # move: reward 0, maybe stay

# (a), (b): geometric series.  Policy 1 = 4/(1-g).
#           Policy 2 = g*(p*16 + (1-p)*4)/(1-g): one step of nothing, then inspect forever.
def pol1(g):    return Fr(RINS[1]) / (1 - g)
def pol2(g, p): return g * (p * RINS[2] + (1 - p) * RINS[1]) / (1 - g)
g = Fr(1, 2)
p_star = RINS[1] * (1 - g) / (g * (RINS[2] - RINS[1]))  # where pol1(g) == pol2(g, p)
print("(a) gamma=1/2: Policy 1 =", pol1(g), "; Policy 2 =", pol2(g, Fr(0)), "+", pol2(g, Fr(1)) - pol2(g, Fr(0)), "* p")
print("    Policy 1 >= Policy 2  iff  0 <= p <=", p_star, "  check at p*:", pol1(g) == pol2(g, p_star))
g_star = Fr(RINS[1], RINS[2])                           # p = 1: 4 >= 16*gamma
print("(b) p=1: Policy 1 >= Policy 2  iff  0 <= gamma <=", g_star, "  check:", pol1(g_star) == pol2(g_star, 1))

# (c) value iteration, gamma = 1/2, p = 1
V = {s: Fr(0) for s in SQ}
for k in (1, 2):
    V = {s: max(q_dungeon(V, s, a, g, 1) for a in ("move", "inspect")) for s in SQ}
    print(f"(c) V{k}:", [int(V[s]) for s in SQ])

# (d) policy iteration: exact evaluation (solve the linear system), then greedy improvement
def evaluate_dungeon(pi, g, p):
    A_, b_ = np.eye(5), np.zeros(5)
    for s in SQ:
        i = s - 1
        if pi[s] == "inspect":
            A_[i, i] -= g; b_[i] = RINS[s]
        else:
            A_[i, nxt(s) - 1] -= g * p; A_[i, i] -= g * (1 - p)
    return dict(zip(SQ, np.linalg.solve(A_, b_)))

pi = {1: "move", 2: "inspect", 3: "inspect", 4: "inspect", 5: "inspect"}
for k in (0, 1):
    Vpi = evaluate_dungeon(pi, 0.5, 1)
    pi = {s: max(("move", "inspect"), key=lambda a: q_dungeon(Vpi, s, a, 0.5, 1)) for s in SQ}
    print(f"(d) V_pi{k}:", [round(Vpi[s]) for s in SQ], "-> pi_next:", [pi[s] for s in SQ])


# ---- block 7 ----
# ---- Q5: model-based estimates, a TD update, and exploration bonuses ----
DATA = [("Earth", "Right", "Beta", 10), ("Beta", "Right", "Delta", 15), ("Beta", "Right", "Gamma", -20),
        ("Beta", "Down", "Gamma", -5), ("Beta", "Down", "Delta", 10), ("Beta", "Down", "Gamma", -5),
        ("Delta", "Down", "Zeno", 50), ("Beta", "Down", "Gamma", -5)]
n_sa = Counter((s, a) for s, a, s2, r in DATA)
n_sas = Counter((s, a, s2) for s, a, s2, r in DATA)
r_sum = Counter()
for s, a, s2, r in DATA:
    r_sum[(s, a, s2)] += r
T_hat = {k: Fr(n, n_sa[k[:2]]) for k, n in n_sas.items()}
R_hat = {k: Fr(r_sum[k], n) for k, n in n_sas.items()}
for k in n_sas:
    print(f"(a) {str(k):28s} T_hat = {str(T_hat[k]):4s}  R_hat = {R_hat[k]}")

Vtd = {"Earth": 0, "Beta": 20, "Gamma": -10, "Delta": 30, "Zeno": 50}
alpha, gam = 0.5, 0.9
target = -20 + gam * Vtd["Gamma"]
Vtd["Beta"] += alpha * (target - Vtd["Beta"])
print(f"(b) TD target = {target:.1f};  new V(Beta) = {Vtd['Beta']:.1f}")

k_, eps = 1.0, 1e-6
bonuses = {"k*Q*N":        lambda Q, N: k_ * Q * N,
           "Q + k/(N+eps)": lambda Q, N: Q + k_ / (N + eps),
           "Q + k*N":      lambda Q, N: Q + k_ * N,
           "Q + k*e^-N":   lambda Q, N: Q + k_ * math.exp(-N)}
for name, f in bonuses.items():   # two actions with equal Q = 1; one tried once, one tried 10 times
    pick = "rarely-tried" if f(1.0, 1) > f(1.0, 10) else "often-tried"
    print(f"(d) f = {name:14s} prefers the {pick} action")


# ---- block 8 ----
# (c1) "TD often converges faster than direct evaluation."  Classic 5-state random walk:
# start in the middle, step left/right with prob 1/2, reward 1 only for exiting on the right.
TRUE_V = np.array([1, 2, 3, 4, 5]) / 6

def walk_episode(rng):
    s, ep = 2, []
    while True:
        s2 = s + rng.choice((-1, 1))
        ep.append((s, 1 if s2 == 5 else 0, s2))
        if s2 in (-1, 5):
            return ep
        s = s2

def errors(n_eps, seed, alpha_td):
    rng = random.Random(seed)
    eps_ = [walk_episode(rng) for _ in range(n_eps)]
    tot, cnt = np.zeros(5), np.zeros(5)            # direct evaluation: average observed returns
    for ep in eps_:
        G = 0
        for s, r, s2 in reversed(ep):
            G += r; tot[s] += G; cnt[s] += 1
    direct = np.where(cnt > 0, tot / np.maximum(cnt, 1), 0.5)
    V = np.full(5, 0.5)                            # TD(0), same episodes
    for ep in eps_:
        for s, r, s2 in ep:
            V[s] += alpha_td * (r + (0 if s2 in (-1, 5) else V[s2]) - V[s])
    rms = lambda est: np.sqrt(np.mean((est - TRUE_V) ** 2))
    return rms(direct), rms(V)

for n in (5, 10, 20, 50):
    e = np.mean([errors(n, seed, 0.1) for seed in range(300)], axis=0)
    print(f"(c1) {n:2d} episodes: RMS error  direct = {e[0]:.3f}   TD(alpha=0.1) = {e[1]:.3f}")

# (c2) "Q-learning can learn the optimal policy from data containing sub-optimal actions" (off-policy).
# Use the estimated model from (a), treat Gamma and Zeno as terminal (no data leaves Gamma),
# behave UNIFORMLY AT RANDOM, and learn Q.
ACTS = {"Earth": ["Right"], "Beta": ["Right", "Down"], "Delta": ["Down"]}
def sample_next(s, a, rng):
    outs = [(k[2], T_hat[k]) for k in T_hat if k[:2] == (s, a)]
    s2 = rng.choices([o for o, _ in outs], weights=[float(w) for _, w in outs])[0]
    return s2, float(R_hat[(s, a, s2)])

rng = random.Random(0)
Q = {(s, a): 0.0 for s in ACTS for a in ACTS[s]}
N_sa = Counter()
for episode in range(3000):
    s = "Earth"
    while s in ACTS:
        a = rng.choice(ACTS[s])                        # random behavior: half the time 'Down' in Beta
        s2, r = sample_next(s, a, rng)
        best_next = max((Q[(s2, b)] for b in ACTS.get(s2, [])), default=0.0)
        N_sa[(s, a)] += 1                              # alpha = 1/N(s,a): a running average
        Q[(s, a)] += (r + 0.9 * best_next - Q[(s, a)]) / N_sa[(s, a)]
        s = s2
print("(c2) learned Q(Beta,Right) = %.1f, Q(Beta,Down) = %.1f  (exact: 20.0, 10.0)"
      % (Q[("Beta", "Right")], Q[("Beta", "Down")]))


# ---- block 9 ----
# ---- Q6: CPT size, Markov blankets, and a posterior by enumeration ----
print("(a) CPT entries:", 3 * 2 * 2, " independent ones:", 3 * 2 * (2 - 1))

EDGES = [("A", "B"), ("A", "C"), ("A", "D"), ("B", "C"), ("D", "C"), ("E", "D")]
def markov_blanket(x):
    parents = {u for u, v in EDGES if v == x}
    children = {v for u, v in EDGES if u == x}
    coparents = {u for u, v in EDGES if v in children and u != x}
    return sorted(parents | children | coparents)
print("(b) MB(B) =", markov_blanket("B"), "  (c) MB(E) =", markov_blanket("E"))

def posterior_E(pD, evidence, seed):
    """P(E=T | evidence) by full enumeration. B's and C's CPTs aren't given, so we draw random ones."""
    rng = np.random.default_rng(seed)
    pB = rng.random(2)                       # P(B=T | A)
    pC = rng.random((2, 2, 2))               # P(C=T | A, B, D)
    num = den = 0.0
    for a, b, c, d, e in itertools.product([1, 0], repeat=5):
        w = {"A": a, "B": b, "C": c, "D": d, "E": e}
        if any(w[k] != v for k, v in evidence.items()):
            continue
        p = (0.5) * (0.8 if e else 0.2)
        p *= pB[a] if b else 1 - pB[a]
        p *= pD[(a, e)] if d else 1 - pD[(a, e)]
        p *= pC[a, b, d] if c else 1 - pC[a, b, d]
        den += p; num += p * e
    return num / den

exam_D = {(1, 1): 1.0, (1, 0): 1.0, (0, 1): 0.0, (0, 0): 0.0}
soft_D = {(1, 1): 0.9, (1, 0): 0.3, (0, 1): 0.6, (0, 0): 0.1}
for label, pD in (("exam CPT for D", exam_D), ("a different CPT for D", soft_D)):
    row = [posterior_E(pD, ev, seed) for ev in ({"A": 1}, {"A": 1, "D": 1}, {"A": 1, "C": 1}) for seed in (1, 2)]
    print(f"(d) {label:22s} P(E=T|A=T) = {row[0]:.3f} {row[1]:.3f}   "
          f"...,D=T: {row[2]:.3f} {row[3]:.3f}   ...,C=T: {row[4]:.3f} {row[5]:.3f}")


# ---- block 10 ----
# ---- Q7: logic by brute force over all worlds ----
SYMS = ["BA", "BN", "SP", "STS"]
def all_worlds(syms):
    for bits in itertools.product([True, False], repeat=len(syms)):
        yield dict(zip(syms, bits))

def lit_true(l, w):
    return (not w[l[1:]]) if l.startswith("-") else w[l]
def cnf_true(clauses, w):
    return all(any(lit_true(l, w) for l in c) for c in clauses)

english = lambda w: ((not w["BN"]) or w["STS"]) and ((w["BN"] or w["BA"]) == w["SP"])
CNF = [["-BN", "STS"], ["-BN", "SP"], ["-BA", "SP"], ["-SP", "BN", "BA"]]
print("(b) CNF has exactly the same models as the English:",
      all(english(w) == cnf_true(CNF, w) for w in all_worlds(SYMS)))

KB5 = [["-BN", "STS"], ["-SP", "BN", "BA"], ["-BA"], ["SP"], ["-STS"]]   # clause 5 = NOT query
def clause_status(c, partial):
    if any(l.lstrip("-") in partial and lit_true(l, partial) for l in c):
        return True
    if all(l.lstrip("-") in partial for l in c):
        return False                           # every literal assigned, none true
    return None

for partial in ({"BA": True}, {"BA": False, "BN": True, "SP": True, "STS": True}):
    st = [clause_status(c, partial) for c in KB5]
    print(f"(d-g) {partial}: true = {[i + 1 for i, v in enumerate(st) if v is True]},",
          f"false = {[i + 1 for i, v in enumerate(st) if v is False]}")
print("(h) clauses 1-4 + NOT STS satisfiable?", any(cnf_true(KB5, w) for w in all_worlds(SYMS)))

def entails(a, b, syms):                       # a |= b  iff  a AND NOT b has no model
    return not any(a(w) and not b(w) for w in all_worlds(syms))
qa = lambda w: (not w["Q"]) and w["R"] and w["S"] and w["W"]
qb = lambda w: not w["Q"]
print("(i) a |= b:", entails(qa, qb, "QRSW"), "  b |= a:", entails(qb, qa, "QRSW"))


# ---- block 11 ----
# ---- Q8: Hanoi in STRIPS. Facts are tuples like ("on", "d1", "d2"). ----
DISCS, PEGS = ["d1", "d2", "d3"], ["peg1", "peg2", "peg3"]
SMALLER = {("smaller", a, b) for i, a in enumerate(DISCS) for b in DISCS[i + 1:] + PEGS}

def hanoi_ops(drop=None):
    ops = []
    for disc in DISCS:
        for frm in DISCS + PEGS:
            for to in DISCS + PEGS:
                if len({disc, frm, to}) < 3:
                    continue
                pre = {("smaller", disc, to), ("on", disc, frm), ("clear", disc), ("clear", to)}
                if drop == "smaller": pre.discard(("smaller", disc, to))
                if drop == "clear":   pre.discard(("clear", disc))
                add = {("clear", frm), ("on", disc, to)}                 # (a) the effects
                delete = {("on", disc, frm), ("clear", to)}
                ops.append((f"move({disc},{frm},{to})", frozenset(pre), frozenset(add), frozenset(delete)))
    return ops

H_INIT = frozenset({("on", "d3", "peg1"), ("on", "d2", "d3"), ("on", "d1", "d2"),
                    ("clear", "d1"), ("clear", "peg2"), ("clear", "peg3")} | SMALLER)
H_GOAL = {("on", "d3", "peg3"), ("on", "d2", "d3"), ("on", "d1", "d2")}

def bfs_plan(start, ops):
    parent, q = {start: None}, deque([start])
    while q:
        s = q.popleft()
        if H_GOAL <= s:
            plan = []
            while parent[s]:
                s, name = parent[s]; plan.append(name)
            return plan[::-1]
        for name, pre, add, delete in ops:
            if pre <= s:
                s2 = (s - delete) | add
                if s2 not in parent:
                    parent[s2] = (s, name); q.append(s2)

def rpg_depth(start, ops):
    facts, depth = set(start), 0
    while not H_GOAL <= facts:
        facts |= set().union(*(add for _, pre, add, _ in ops if pre <= facts))   # no deletes
        depth += 1
    return depth

print("(b) RPG depth:", rpg_depth(H_INIT, hanoi_ops()))
for drop in (None, "smaller", "clear"):
    plan = bfs_plan(H_INIT, hanoi_ops(drop))
    print(f"(c) drop {str(drop):8s}: optimal length {len(plan)}" + ("  " + " ".join(plan) if len(plan) < 7 else ""))

# admissibility, checked everywhere: h(s) <= h*(s) for every legal state reachable from H_INIT
reach, q, ops_full = {H_INIT}, deque([H_INIT]), hanoi_ops()
while q:
    s = q.popleft()
    for _, pre, add, delete in ops_full:
        if pre <= s and (s2 := (s - delete) | add) not in reach:
            reach.add(s2); q.append(s2)
ok = {d: all(len(bfs_plan(s, hanoi_ops(d))) <= len(bfs_plan(s, ops_full)) for s in reach)
      for d in ("smaller", "clear")}
print(f"    checked {len(reach)} states; admissible everywhere: {ok}")


# ---- block 12 ----
# ---- Q9: Naive Bayes by counting, then a perceptron trace ----
NB = [((1, 1, 0), "D"), ((1, 0, 1), "D"), ((1, 0, 0), "D"), ((0, 1, 0), "D"), ((0, 0, 0), "S"), ((0, 1, 1), "S")]
L_, S_, M_ = 0, 1, 2

def prior(c, k=0):
    return Fr(sum(y == c for _, y in NB) + k, len(NB) + 2 * k)

def cond(f, v, c, k=0):                       # P(feature f = v | class c), Laplace k
    rows = [x for x, y in NB if y == c]
    return Fr(sum(x[f] == v for x in rows) + k, len(rows) + 2 * k)

print("(a) P(Safe) =", prior("S"), " P(Dangerous) =", prior("D"))
print("(b) P(L=1|D) =", cond(L_, 1, "D"), " P(L=0|S) =", cond(L_, 0, "S"))
raw = lambda pred, given: Fr(sum(pred(x) for x, y in NB if given(x, y)), sum(given(x, y) for x, y in NB))
print("    P(M=1|D,S=0): Naive Bayes =", cond(M_, 1, "D"),
      "  raw counting =", raw(lambda x: x[M_] == 1, lambda x, y: y == "D" and x[S_] == 0))
print("    P(S=1,M=0|Safe): Naive Bayes =", cond(S_, 1, "S") * cond(M_, 0, "S"),
      "  raw counting =", raw(lambda x: x[S_] == 1 and x[M_] == 0, lambda x, y: y == "S"))

for c in ("D", "S"):
    joint = prior(c, 1) * cond(L_, 1, c, 1) * cond(S_, 1, c, 1) * cond(M_, 1, c, 1)
    print(f"(d) P({c}, L=1,S=1,M=1) = {prior(c, 1)}*{cond(L_, 1, c, 1)}*{cond(S_, 1, c, 1)}*{cond(M_, 1, c, 1)} = {joint}")

PX = [((7, 3), 1), ((0, 2), -1), ((5, 5), 1), ((1, 1), -1)]
w = np.array([0, 0, -1])
for i, (x, y) in enumerate(PX[:3], 1):
    f = np.array([*x, 1])                     # bias feature = 1
    pred = 1 if w @ f > 0 else -1             # score 0 counts as -1
    if pred != y:
        w = w + y * f
    print(f"(f) after point {i}: score {int(w @ f) if pred == y else 'was wrong'} -> w = {w.tolist()}")
print("(g) score of (2,1) with [5,1,-1]:", np.array([5, 1, -1]) @ np.array([2, 1, 1]))

ok_bias = all((1 if np.array([1, 0, -3]) @ np.array([*x, 1]) > 0 else -1) == y for x, y in PX)
print("(e) separable WITH bias (w=[1,0,-3]):", ok_bias,
      "| through origin impossible: (5,5) = 5*(1,1) but labels differ")


# ---- block 13 ----
# ---- Q10: alien languages, then three experiments about what networks can and can't do ----
CHARS = {"Zoronese": "abc", "Rigelian": "abcδ", "Centaurian": "abcγδ",
         "Andromedan": "abcαβγ", "Betelian": "abcαβ"}
FREQ = {"Zoronese": (.4, .4, .2), "Rigelian": (.6, .1, .25), "Centaurian": (.4, .25, .3),
        "Andromedan": (.4, .2, .3), "Betelian": (.5, .2, .1)}
print("(a) still plausible after NOT seeing gamma:", list(CHARS))     # absence rules nothing out
like = {L: (FREQ[L][0] ** 3 * FREQ[L][1] if "α" in CHARS[L] else 0.0) for L in CHARS}
Z = sum(like.values())
print("(b) posterior:", {L: round(v / Z, 2) for L, v in like.items()})

# (c) capacity: a 1-hidden-layer ReLU net that EXACTLY interpolates any points with distinct x
rng = np.random.default_rng(0)
xs = np.sort(rng.random(30)); ys = rng.integers(0, 5, 30)            # random labels 0..4
slopes = np.diff(ys) / np.diff(xs)
a_out = np.concatenate([[slopes[0]], np.diff(slopes)])               # output weights
net = lambda x: ys[0] + np.maximum(0, x[:, None] - xs[None, :-1]) @ a_out
print("(c) training accuracy of the constructed net on random labels:",
      np.mean(np.rint(net(xs)) == ys))

# (d) the same input with two different labels: no function can get both right
X_dup = [0, 0, 1, 1, 1, 2]; Y_dup = ["A", "B", "A", "A", "B", "B"]
best = sum(max(Counter(y for x, y in zip(X_dup, Y_dup) if x == u).values()) for u in set(X_dup))
print(f"(d) best possible TRAINING accuracy with conflicting labels: {best}/{len(X_dup)}")

# (e) labels flipped 20% of the time: even the TRUE rule can't beat ~80% on fresh test data
xt = rng.random(10000); clean = (xt > 0.5).astype(int)
noisy = np.where(rng.random(10000) < 0.2, 1 - clean, clean)
print(f"(e) test accuracy of the perfect rule on noisy labels: {np.mean(clean == noisy):.3f}")


# ---- block 14 ----
# (f) SGD vs batch: one point's gradient is a noisy estimate of the full-batch gradient
Xg = rng.normal(size=(200, 2)); yg = (Xg[:, 0] + Xg[:, 1] > 0).astype(float)
wg = np.array([0.5, -0.5])
def grad_logloss(X, y, w):                    # gradient of mean logistic loss
    p = 1 / (1 + np.exp(-(X @ w)))
    return X.T @ (p - y) / len(y)
batch = grad_logloss(Xg, yg, wg)
singles = np.array([grad_logloss(Xg[i:i + 1], yg[i:i + 1], wg) for i in range(200)])
print("(f) batch gradient:", batch.round(3), "  one SGD gradient:", singles[0].round(3),
      "  mean of all SGD gradients:", singles.mean(axis=0).round(3))
logits = np.array([2.0, 1.0, 0.1])
soft = np.exp(logits) / np.exp(logits).sum(); sig = 1 / (1 + np.exp(-logits))
print(f"    softmax outputs sum to {soft.sum():.2f}; independent sigmoids sum to {sig.sum():.2f}")

# (i) overfitting: a degree-9 polynomial on 12 vs 200 noisy points from the same curve
def poly_errors(n, seed):
    r = np.random.default_rng(seed)
    x = r.uniform(-1, 1, n); y = np.sin(3 * x) + r.normal(0, 0.2, n)
    c = np.polyfit(x, y, 9)
    xt = np.linspace(-1, 1, 500)
    return np.mean((np.polyval(c, x) - y) ** 2), np.mean((np.polyval(c, xt) - np.sin(3 * xt)) ** 2)
for n in (12, 200):
    tr, te = np.median([poly_errors(n, s) for s in range(20)], axis=0)   # median of 20 runs
    print(f"(i) {n:3d} training points: train error {tr:.4f}   test error {te:.4f}")
