"""Runnable code for ch08_mdps of the PADM Feynman-style book.
All code blocks from the chapter, in order. Run: python ch08_mdps.py"""
# ---- block 1 ----
import numpy as np

# mdp[s][a] = list of (next_state, T(s,a,s'), R(s,a,s')).  A state with no actions is terminal.
RACING = {
    "cool":       {"slow": [("cool", 1.0, 1)],
                   "fast": [("cool", 0.5, 2), ("warm", 0.5, 2)]},
    "warm":       {"slow": [("cool", 0.5, 1), ("warm", 0.5, 1)],
                   "fast": [("overheated", 1.0, -10)]},
    "overheated": {},
}

def check_mdp(mdp):
    """Every action's outcome probabilities must sum to 1."""
    for s, acts in mdp.items():
        for a, outcomes in acts.items():
            assert abs(sum(p for _, p, _ in outcomes) - 1) < 1e-9, (s, a)
    return True

def discounted_return(rewards, gamma):
    """U([r0, r1, r2, ...]) = r0 + gamma*r1 + gamma^2*r2 + ..."""
    return sum(gamma ** t * r for t, r in enumerate(rewards))

print("racing MDP is well formed:", check_mdp(RACING))
print("U([1,2,3]) with gamma=0.5:", discounted_return([1, 2, 3], 0.5))
print("U([3,2,1]) with gamma=0.5:", discounted_return([3, 2, 1], 0.5))


# ---- block 2 ----
def q_value(mdp, s, a, V, gamma):
    """One-step lookahead: expected reward plus discounted value of where we land."""
    return sum(p * (r + gamma * V[s2]) for s2, p, r in mdp[s][a])

def bellman_backup(mdp, V, gamma):
    """One SYNCHRONOUS sweep: every new value is computed from the OLD dictionary V."""
    return {s: max((q_value(mdp, s, a, V, gamma) for a in mdp[s]), default=0.0) for s in mdp}

def value_iteration(mdp, gamma, tol=1e-10, max_iters=10_000):
    V = {s: 0.0 for s in mdp}                      # V_0 = 0
    for k in range(1, max_iters + 1):
        V_new = bellman_backup(mdp, V, gamma)
        delta = max(abs(V_new[s] - V[s]) for s in mdp)
        V = V_new
        if delta < tol:
            break
    return V, k

V = {s: 0.0 for s in RACING}
print("k   cool   warm   overheated   (gamma = 1)")
for k in range(4):
    print(f"{k}  {V['cool']:5.2f}  {V['warm']:5.2f}  {V['overheated']:5.2f}")
    V = bellman_backup(RACING, V, gamma=1.0)

V_star, iters = value_iteration(RACING, gamma=0.9)
print("gamma=0.9 converged after", iters, "sweeps:", {s: round(v, 3) for s, v in V_star.items()})


# ---- block 3 ----
W, H = 4, 3
WALLS = {(1, 1)}
EXITS = {(3, 2): +1.0, (3, 1): -1.0}
MOVES = {"N": (0, 1), "S": (0, -1), "E": (1, 0), "W": (-1, 0)}
SIDES = {"N": "EW", "S": "EW", "E": "NS", "W": "NS"}         # the two slip directions

def gridworld(noise=0.2, living_reward=0.0):
    cells = [(x, y) for x in range(W) for y in range(H) if (x, y) not in WALLS]
    def step(c, d):                                        # where moving d from c ends up
        nxt = (c[0] + MOVES[d][0], c[1] + MOVES[d][1])
        ok = 0 <= nxt[0] < W and 0 <= nxt[1] < H and nxt not in WALLS
        return nxt if ok else c
    mdp = {"DONE": {}}                                     # terminal state, V = 0
    for c in cells:
        if c in EXITS:
            mdp[c] = {"exit": [("DONE", 1.0, EXITS[c])]}
            continue
        mdp[c] = {}
        for a in MOVES:
            probs = {}
            for d, p in [(a, 1 - noise)] + [(d, noise / 2) for d in SIDES[a]]:
                probs[step(c, d)] = probs.get(step(c, d), 0) + p
            mdp[c][a] = [(s2, p, living_reward) for s2, p in probs.items()]
    return mdp

def extract_policy(mdp, V, gamma):
    """Policy extraction: one-step lookahead (a mini-expectimax) using V."""
    return {s: max(mdp[s], key=lambda a: q_value(mdp, s, a, V, gamma)) for s in mdp if mdp[s]}

def show(V=None, pi=None):
    arrows = {"N": "^", "S": "v", "E": ">", "W": "<", "exit": "X"}
    for y in reversed(range(H)):
        row = []
        for x in range(W):
            c = (x, y)
            if c in WALLS: row.append("  ####" if V else "#")
            elif V: row.append(f"{V[c]:6.2f}")
            else: row.append(arrows[pi[c]])
        print(" ".join(row))

grid = gridworld(noise=0.2, living_reward=0.0)
V_grid, k = value_iteration(grid, gamma=0.9)
pi_grid = extract_policy(grid, V_grid, gamma=0.9)
print(f"V* (gamma=0.9, noise=0.2, living reward 0), {k} sweeps:")
show(V=V_grid)
print("optimal policy:")
show(pi=pi_grid)


# ---- block 4 ----
def q_value_iteration(mdp, gamma, sweeps):
    Q = {s: {a: 0.0 for a in mdp[s]} for s in mdp}
    for _ in range(sweeps):
        V_old = {s: max(Q[s].values(), default=0.0) for s in mdp}   # max_a' Q_k(s', a')
        Q = {s: {a: q_value(mdp, s, a, V_old, gamma) for a in mdp[s]} for s in mdp}
    return Q

Q = q_value_iteration(grid, gamma=0.9, sweeps=200)
for c in [(3, 0), (2, 1), (0, 0)]:
    qs = "  ".join(f"{a}:{q:+.3f}" for a, q in Q[c].items())
    print(f"Q*{c}: {qs}  -> argmax {max(Q[c], key=Q[c].get)}")
print("argmax Q agrees with extracted policy everywhere:",
      all(max(Q[s], key=Q[s].get) == pi_grid[s] for s in pi_grid))


# ---- block 5 ----
def in_place_sweep(mdp, V, gamma, order):
    V = dict(V)
    for s in order:                     # later states see values updated earlier in this sweep
        V[s] = max((q_value(mdp, s, a, V, gamma) for a in mdp[s]), default=0.0)
    return V

V0 = {s: 0.0 for s in grid}
order = sorted((s for s in grid if s != "DONE"), key=lambda c: (-c[0], -c[1])) + ["DONE"]
print("synchronous V_1:"); show(V=bellman_backup(grid, V0, 0.9))
print("in-place after one sweep (right-to-left order):"); show(V=in_place_sweep(grid, V0, 0.9, order))


# ---- block 6 ----
def policy_evaluation_iterative(mdp, pi, gamma, sweeps):
    V = {s: 0.0 for s in mdp}
    for _ in range(sweeps):
        V = {s: q_value(mdp, s, pi[s], V, gamma) if s in pi else 0.0 for s in mdp}
    return V

def policy_evaluation_exact(mdp, pi, gamma):
    """Solve (I - gamma * T_pi) V = R_pi, where R_pi(s) = sum_s' T(s,pi(s),s') R(s,pi(s),s')."""
    states = list(mdp)
    idx = {s: i for i, s in enumerate(states)}
    T_pi = np.zeros((len(states), len(states)))
    R_pi = np.zeros(len(states))
    for s in pi:
        for s2, p, r in mdp[s][pi[s]]:
            T_pi[idx[s], idx[s2]] += p
            R_pi[idx[s]] += p * r
    V = np.linalg.solve(np.eye(len(states)) - gamma * T_pi, R_pi)
    return {s: V[idx[s]] for s in states}

# A naive policy: always head East (and exit when you can).
east = {s: ("exit" if "exit" in grid[s] else "E") for s in grid if grid[s]}
for sweeps in [1, 5, 50]:
    print(f"iterative, {sweeps:2d} sweeps:", round(policy_evaluation_iterative(grid, east, 0.9, sweeps)[(0, 0)], 4))
V_east = policy_evaluation_exact(grid, east, 0.9)
print("exact linear solve      :", round(V_east[(0, 0)], 4))
print("V^east for the whole grid:"); show(V=V_east)


# ---- block 7 ----
def policy_iteration(mdp, gamma, pi0):
    pi, rounds = dict(pi0), 0
    while True:
        rounds += 1
        V = policy_evaluation_exact(mdp, pi, gamma)           # 1. evaluate
        new_pi = extract_policy(mdp, V, gamma)                # 2. improve (greedy one-step lookahead)
        changed = sum(new_pi[s] != pi[s] for s in pi)
        print(f"round {rounds}: V(start)={V[(0, 0)]:.4f}, actions changed: {changed}")
        if changed == 0:
            return pi, V
        pi = new_pi

pi_pi, V_pi = policy_iteration(grid, 0.9, east)
print("same policy as value iteration:", pi_pi == pi_grid)


# ---- block 8 ----
def bellman_residuals(mdp, gamma, n):
    V, out = {s: 0.0 for s in mdp}, []
    for _ in range(n):
        V_new = bellman_backup(mdp, V, gamma)
        out.append(max(abs(V_new[s] - V[s]) for s in mdp))
        V = V_new
    return out

res = bellman_residuals(grid, 0.9, 40)
for k in [5, 10, 20, 30, 39]:
    print(f"k={k:2d}  ||V_k+1 - V_k|| = {res[k]:.2e}   ratio to previous = {res[k] / res[k-1]:.3f}")

# When does the greedy policy stop changing, versus when do the values settle?
V, last_change, prev = {s: 0.0 for s in grid}, 0, None
for k in range(1, 200):
    V = bellman_backup(grid, V, 0.9)
    pol = extract_policy(grid, V, 0.9)
    if pol != prev:
        last_change, prev = k, pol
print(f"greedy policy last changed at sweep {last_change}; values needed {value_iteration(grid, 0.9)[1]} sweeps for 1e-10")


# ---- block 9 ----
def policy_rows(noise, living, gamma):
    mdp = gridworld(noise=noise, living_reward=living)
    V, _ = value_iteration(mdp, gamma)
    pi = extract_policy(mdp, V, gamma)
    arrows = {"N": "^", "S": "v", "E": ">", "W": "<", "exit": "X"}
    return ["".join("#" if (x, y) in WALLS else arrows[pi[(x, y)]] for x in range(W)) for y in reversed(range(H))]

settings = [(0.2, 0.0, 0.9), (0.2, -0.04, 0.9), (0.2, -0.4, 0.9), (0.2, -2.0, 0.9), (0.2, 0.0, 0.1), (0.0, 0.0, 0.9)]
cols = [policy_rows(*st) for st in settings]
print(" ".join(f"n={n},r={r},g={g}".ljust(20) for n, r, g in settings).rstrip())
for row in range(H):
    print(" ".join(c[row].ljust(20) for c in cols).rstrip())


# ---- block 10 ----
def chain_mdp(p):
    return {
        "L1": {"quit": [("Exit", 1.0, 0.0)],
               "play": [("L2", 1 - p, 0.0), ("Exit", p, -1.0)]},
        "L2": {"play": [("L3", 1 - p, 0.0), ("Exit", p, -1.0)]},
        "L3": {"play": [("W", 1 - p, 1.0), ("Exit", p, -1.0)]},
        "W": {}, "Exit": {},
    }

chain = chain_mdp(0.1)
V1 = bellman_backup(chain, {s: 0.0 for s in chain}, 0.5)
print("one sweep, V_1:", {s: round(V1[s], 3) for s in ["L1", "L2", "L3"]})
Vc, _ = value_iteration(chain, 0.5)
print("V*:", {s: round(Vc[s], 3) for s in ["L1", "L2", "L3"]},
      "| best at L1:", extract_policy(chain, Vc, 0.5)["L1"])

def q_play_L1(p, g):                 # the symbolic answer: g^2 (1-p)^2 (1-2p) - g (1-p) p - p
    return g**2 * (1 - p)**2 * (1 - 2*p) - g * (1 - p) * p - p

for g in [0.2, 0.4, 0.5, 0.6, 0.8]:
    print(f"p=0.1, gamma={g}: Q(L1,play)={q_play_L1(0.1, g):+.4f} -> {'play' if q_play_L1(0.1, g) > 0 else 'quit'}")
print("quit iff p >", [p for p in np.arange(0.05, 0.41, 0.001) if q_play_L1(p, 0.5) < 0][0].round(3), "(gamma=0.5)")


# ---- block 11 ----
retry = {"s": {"try": [("done", 0.3, 10.0), ("s", 0.7, 0.0)]}, "done": {}}
closed_form = (0.3 * 10) / (1 - 0.7 * 0.9)
V_retry, k = value_iteration(retry, 0.9)
print(f"closed form a/(1-p) = {closed_form:.4f};  value iteration = {V_retry['s']:.4f} after {k} sweeps")
