"""Runnable code for ch17_epilogue of the PADM Feynman-style book.
All code blocks from the chapter, in order. Run: python ch17_epilogue.py"""
# ---- block 1 ----
TREE = [[3, 12, 8], [2, 4, 6], [14, 5, 2]]   # MAX picks a branch, then the opponent picks a leaf

def value(tree, opponent):
    return max(opponent(branch) for branch in tree)

minimax    = value(TREE, min)                                # adversary: assume the worst
expectimax = value(TREE, lambda b: sum(b) / len(b))          # chance: average the outcomes
print("minimax value   :", minimax)
print("expectimax value:", round(expectimax, 3))


# ---- block 2 ----
# T[s][a] = list of (prob, next_state, reward)
T = {"cool": {"slow": [(1.0, "cool", 1)], "fast": [(0.5, "cool", 2), (0.5, "warm", 2)]},
     "warm": {"slow": [(0.5, "cool", 1), (0.5, "warm", 1)], "fast": [(1.0, "warm", -10)]}}
gamma = 0.9

def q(V, s, a):                       # the average over outcomes: this part never changes
    return sum(p * (r + gamma * V[s2]) for p, s2, r in T[s][a])

V_pi = {s: 0.0 for s in T}
V_star = {s: 0.0 for s in T}
policy = {"cool": "slow", "warm": "slow"}
for _ in range(200):
    V_pi = {s: q(V_pi, s, policy[s]) for s in T}                  # evaluation: action given
    V_star = {s: max(q(V_star, s, a) for a in T[s]) for s in T}   # iteration: MAX over actions
print("V^pi (always slow):", {s: round(v, 2) for s, v in V_pi.items()})
print("V*               :", {s: round(v, 2) for s, v in V_star.items()})
print("greedy policy    :", {s: max(T[s], key=lambda a: q(V_star, s, a)) for s in T})


# ---- block 3 ----
P0 = {"rain": 0.5, "sun": 0.5}
TRANS = {"rain": {"rain": 0.7, "sun": 0.3}, "sun": {"rain": 0.3, "sun": 0.7}}
EMIT = {"rain": {"umbrella": 0.9, "none": 0.1}, "sun": {"umbrella": 0.2, "none": 0.8}}
obs = ["umbrella", "umbrella", "none", "umbrella"]

def trellis(combine):
    m = {x: P0[x] * EMIT[x][obs[0]] for x in P0}
    for e in obs[1:]:
        m = {x: EMIT[x][e] * combine(TRANS[xp][x] * m[xp] for xp in m) for x in P0}
    return m

fwd = trellis(sum)          # sum over the past  -> P(X_t, e_1:t)
vit = trellis(max)          # max over the past  -> best path probability ending in X_t
z = sum(fwd.values())
print("filtering  P(rain | e) =", round(fwd["rain"] / z, 3))
print("viterbi best-path score:", {x: round(v, 5) for x, v in vit.items()})


# ---- block 4 ----
import random
random.seed(0)
Q = {(s, a): 0.0 for s in T for a in T[s]}
alpha, eps = 0.1, 0.2
s = "cool"
for step in range(20000):
    a = random.choice(list(T[s])) if random.random() < eps else max(T[s], key=lambda a: Q[(s, a)])
    p_r = random.random(); acc = 0.0
    for p, s2, r in T[s][a]:                     # the WORLD samples the outcome; we never read p
        acc += p
        if p_r <= acc:
            break
    target = r + gamma * max(Q[(s2, b)] for b in T[s2])
    Q[(s, a)] += alpha * (target - Q[(s, a)])
    s = s2
print("learned greedy policy:", {x: max(T[x], key=lambda a: Q[(x, a)]) for x in T})
print("learned V ~", {x: round(max(Q[(x, a)] for a in T[x]), 1) for x in T}, " (true V*: 15.5, 14.5)")
