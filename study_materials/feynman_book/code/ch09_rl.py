"""Runnable code for ch09_rl of the PADM Feynman-style book.
All code blocks from the chapter, in order. Run: python ch09_rl.py"""
# ---- block 1 ----
import random
from collections import defaultdict
import numpy as np

# Each episode is a list of (s, a, s', r) transitions, exactly as the agent experienced them.
EPISODES = [
    [("B", "east", "C", -1), ("C", "east", "D", -1), ("D", "exit", "x", +10)],
    [("B", "east", "C", -1), ("C", "east", "D", -1), ("D", "exit", "x", +10)],
    [("E", "north", "C", -1), ("C", "east", "D", -1), ("D", "exit", "x", +10)],
    [("E", "north", "C", -1), ("C", "east", "A", -1), ("A", "exit", "x", -10)],
]

def learn_model(episodes):
    """Model-based step 1: count outcomes, normalize to estimate T and average to estimate R."""
    counts = defaultdict(lambda: defaultdict(int))
    reward_sum = defaultdict(float)
    for ep in episodes:
        for s, a, s2, r in ep:
            counts[(s, a)][s2] += 1
            reward_sum[(s, a, s2)] += r
    T_hat, R_hat = {}, {}
    for (s, a), outcomes in counts.items():
        total = sum(outcomes.values())
        for s2, n in outcomes.items():
            T_hat[(s, a, s2)] = n / total
            R_hat[(s, a, s2)] = reward_sum[(s, a, s2)] / n
    return T_hat, R_hat

def evaluate_learned_model(T_hat, R_hat, gamma, sweeps=100):
    """Model-based step 2: solve the learned MDP as if it were true (policy evaluation)."""
    V = defaultdict(float)                         # unseen / terminal states have value 0
    for _ in range(sweeps):
        new = defaultdict(float)
        for (s, a, s2), p in T_hat.items():
            new[s] += p * (R_hat[(s, a, s2)] + gamma * V[s2])
        V = new
    return V

T_hat, R_hat = learn_model(EPISODES)
for key in [("B", "east", "C"), ("C", "east", "D"), ("C", "east", "A")]:
    print(f"T_hat{key} = {T_hat[key]:.2f}   R_hat = {R_hat[key]:+.0f}")
V_mb = evaluate_learned_model(T_hat, R_hat, gamma=1.0)
print("model-based values:", {s: round(V_mb[s], 2) for s in "ABCDE"})


# ---- block 2 ----
def direct_evaluation(episodes, gamma):
    returns = defaultdict(list)
    for ep in episodes:
        seen = set()
        for t, (s, a, s2, r) in enumerate(ep):
            if s in seen:                          # first-visit: count each state once per episode
                continue
            seen.add(s)
            G = sum(gamma ** k * step[3] for k, step in enumerate(ep[t:]))   # return from time t
            returns[s].append(G)
    return {s: sum(g) / len(g) for s, g in returns.items()}

V_de = direct_evaluation(EPISODES, gamma=1.0)
print("direct evaluation :", {s: round(V_de[s], 2) for s in "ABCDE"})
print("model-based       :", {s: round(V_mb[s], 2) for s in "ABCDE"})


# ---- block 3 ----
def td_learning(episodes, gamma, alpha, V=None):
    V = defaultdict(float) if V is None else V
    for ep in episodes:
        for s, a, s2, r in ep:
            sample = r + gamma * V[s2]                    # one-step sample of the Bellman target
            V[s] = (1 - alpha) * V[s] + alpha * sample    # exponential moving average
    return V

V_td = td_learning(EPISODES, gamma=1.0, alpha=0.5)
print("TD, one pass over the 4 episodes, alpha=0.5:", {s: round(V_td[s], 2) for s in "ABCDE"})
V_td = defaultdict(float)
for _ in range(200):                                      # replay the same data many times
    V_td = td_learning(EPISODES, 1.0, 0.05, V_td)
print("TD, 200 replays, alpha=0.05             :", {s: round(V_td[s], 2) for s in "ABCDE"})


# ---- block 4 ----
ACTIONS = {"up": (0, 1), "down": (0, -1), "right": (1, 0), "left": (-1, 0)}
PERP = {"up": ("right", "left"), "down": ("right", "left"), "right": ("up", "down"), "left": ("up", "down")}

def build_grid_mdp(n, p, obstacles, goal, goal_reward=100.0, obstacle_reward=-1000.0, step_reward=0.0):
    """mdp[s][a] = list of (s', prob, reward). Goal and obstacles are terminal (no actions)."""
    def move(s, a):
        nxt = (s[0] + ACTIONS[a][0], s[1] + ACTIONS[a][1])
        return nxt if 0 <= nxt[0] < n and 0 <= nxt[1] < n else s
    mdp = {}
    for x in range(n):
        for y in range(n):
            s = (x, y)
            mdp[s] = {}
            if s == goal or s in obstacles:
                continue
            for a in ACTIONS:
                probs = defaultdict(float)
                for d, q in [(a, p), (PERP[a][0], (1 - p) / 2), (PERP[a][1], (1 - p) / 2)]:
                    probs[move(s, d)] += q
                mdp[s][a] = [(s2, q, goal_reward if s2 == goal else obstacle_reward if s2 in obstacles
                              else step_reward) for s2, q in probs.items()]
    return mdp

class GridEnv:
    """The world. Learners may only call step(); the model inside is hidden from them."""
    def __init__(self, mdp, seed=0):
        self._mdp, self.rng = mdp, random.Random(seed)
        self.states = [s for s in mdp if mdp[s]]           # non-terminal states
    def actions(self, s):
        return list(self._mdp[s])
    def terminal(self, s):
        return not self._mdp[s]
    def step(self, s, a):
        outcomes = self._mdp[s][a]
        i = self.rng.choices(range(len(outcomes)), weights=[q for _, q, _ in outcomes])[0]
        return outcomes[i][0], outcomes[i][2]               # (s', r)

def generate_episodes(env, policy, num, max_steps=100):
    eps = []
    for _ in range(num):
        s, ep = env.rng.choice(env.states), []
        for _ in range(max_steps):
            s2, r = env.step(s, policy[s])
            ep.append((s, policy[s], s2, r))
            s = s2
            if env.terminal(s):
                break
        eps.append(ep)
    return eps

def exact_policy_value(mdp, policy, gamma):                  # the answer key (uses the hidden model)
    states = list(mdp); idx = {s: i for i, s in enumerate(states)}
    A = np.eye(len(states)); b = np.zeros(len(states))
    for s in states:
        if mdp[s]:
            for s2, q, r in mdp[s][policy[s]]:
                A[idx[s], idx[s2]] -= gamma * q
                b[idx[s]] += q * r
    v = np.linalg.solve(A, b)
    return {s: v[idx[s]] for s in states}

GAMMA = 0.8
mdp7 = build_grid_mdp(3, 0.8, obstacles={(0, 1)}, goal=(2, 2))
go_right = {s: "right" for s in mdp7 if mdp7[s]}
V_true = exact_policy_value(mdp7, go_right, GAMMA)

def max_err(V):
    return max(abs(V.get(s, 0.0) - V_true[s]) for s in go_right)

print("episodes   direct-eval error   TD error (alpha=0.05)")
for num in [100, 1000, 10000]:
    eps = generate_episodes(GridEnv(mdp7, seed=1), go_right, num)
    print(f"{num:8d}   {max_err(direct_evaluation(eps, GAMMA)):17.2f}   {max_err(td_learning(eps, GAMMA, 0.05)):10.2f}")

eps = generate_episodes(GridEnv(mdp7, seed=2), go_right, 1000)
print("TD with 1000 episodes, varying alpha:",
      {a: round(float(max_err(td_learning(eps, GAMMA, a))), 1) for a in [0.0001, 0.001, 0.01, 0.1, 0.5]})


# ---- block 5 ----
def greedy(Q, s, actions):
    return max(actions, key=lambda a: Q[(s, a)])

def q_learning(env, episodes, gamma, alpha, choose, max_steps=100, seed=0):
    """Tabular Q-learning. `choose(Q, s, actions, rng)` is the behaviour policy (how we explore)."""
    rng, Q = random.Random(seed), defaultdict(float)
    for _ in range(episodes):
        s = rng.choice(env.states)
        for _ in range(max_steps):
            a = choose(Q, s, env.actions(s), rng)
            s2, r = env.step(s, a)
            future = 0.0 if env.terminal(s2) else max(Q[(s2, b)] for b in env.actions(s2))
            Q[(s, a)] = (1 - alpha) * Q[(s, a)] + alpha * (r + gamma * future)   # the Q-learning update
            s = s2
            if env.terminal(s):
                break
    return Q

def random_actions(Q, s, actions, rng):              # pure exploration: ignore Q entirely
    return rng.choice(actions)

def optimal_policy(mdp, gamma, sweeps=500):           # answer key via value iteration (hidden model)
    V = defaultdict(float)
    for _ in range(sweeps):
        V = {s: max((sum(q * (r + gamma * V.get(s2, 0)) for s2, q, r in mdp[s][a]) for a in mdp[s]), default=0)
             for s in mdp}
    return {s: max(mdp[s], key=lambda a: sum(q * (r + gamma * V[s2]) for s2, q, r in mdp[s][a]))
            for s in mdp if mdp[s]}

ARROW = {"up": "^", "down": "v", "right": ">", "left": "<"}
def show_policy(pi, n, goal, obstacles):
    for y in reversed(range(n)):
        print(" ".join("G" if (x, y) == goal else "#" if (x, y) in obstacles else ARROW[pi[(x, y)]]
                       for x in range(n)))

env7 = GridEnv(mdp7, seed=3)
Q = q_learning(env7, 3000, GAMMA, 0.1, random_actions)
pi_q = {s: greedy(Q, s, env7.actions(s)) for s in env7.states}
pi_star = optimal_policy(mdp7, GAMMA)
print("Q-learned policy (while acting completely at random):")
show_policy(pi_q, 3, (2, 2), {(0, 1)})
print("matches the value-iteration policy:", pi_q == pi_star)
print("Q((1,1), .):", {a: round(Q[((1, 1), a)], 1) for a in ACTIONS})


# ---- block 6 ----
def epsilon_greedy(eps):
    def choose(Q, s, actions, rng):
        if rng.random() < eps:
            return rng.choice(actions)                # explore
        best = max(Q[(s, a)] for a in actions)        # exploit (break ties at random)
        return rng.choice([a for a in actions if Q[(s, a)] == best])
    return choose

def run_learning(env, start, episodes, gamma, alpha, choose, max_steps=100, seed=0, Q=None, N=None,
                 explore_k=None):
    """Q-learning that also records the discounted return of each training episode.
    If explore_k is given, uses the exploration function f(u,n) = u + k/(n+1) in the update."""
    rng = random.Random(seed)
    Q = defaultdict(float) if Q is None else Q
    N = defaultdict(int) if N is None else N
    f = (lambda s, a: Q[(s, a)] + explore_k / (N[(s, a)] + 1)) if explore_k else (lambda s, a: Q[(s, a)])
    returns = []
    for _ in range(episodes):
        s, G, disc = start, 0.0, 1.0
        for _ in range(max_steps):
            a = choose(Q, s, env.actions(s), rng) if not explore_k else \
                max(env.actions(s), key=lambda b: (f(s, b), rng.random()))
            s2, r = env.step(s, a)
            N[(s, a)] += 1
            G += disc * r; disc *= gamma
            future = 0.0 if env.terminal(s2) else max(f(s2, b) for b in env.actions(s2))
            Q[(s, a)] += alpha * (r + gamma * future - Q[(s, a)])
            s = s2
            if env.terminal(s):
                break
        returns.append(G)
    return Q, returns

# 5x5 grid, start (0,0), goal (4,4) worth +100, a -100 pit in the middle, -1 per step, slip 0.2.
mdp5 = build_grid_mdp(5, 0.8, {(2, 2)}, goal=(4, 4), obstacle_reward=-100.0, step_reward=-1.0)
pi5 = optimal_policy(mdp5, 0.9)
V5 = exact_policy_value(mdp5, pi5, 0.9)
print(f"optimal policy: V*(start) = {V5[(0, 0)]:.1f}, mean V* over states = {np.mean([V5[s] for s in pi5]):.1f}")
print("epsilon | avg return while training | greedy policy afterwards: V(start)  mean V")
for eps in [0.0, 0.1, 0.5, 1.0]:
    train, v_start, v_mean = [], [], []
    for seed in range(5):                                   # average over 5 independent runs
        Q, rets = run_learning(GridEnv(mdp5, seed=seed), (0, 0), 1000, 0.9, 0.1, epsilon_greedy(eps), seed=seed)
        V_learned = exact_policy_value(mdp5, {s: greedy(Q, s, list(ACTIONS)) for s in pi5}, 0.9)
        train.append(np.mean(rets)); v_start.append(V_learned[(0, 0)])
        v_mean.append(np.mean([V_learned[s] for s in pi5]))
    print(f"{eps:7.1f} | {np.mean(train):25.1f} | {np.mean(v_start):33.1f}  {np.mean(v_mean):6.1f}")


# ---- block 7 ----
def corridor_mdp(L=8):
    """States 0..L-1. 'take' at 0 gives +1 and ends. 'right' advances (at L-1 it reaches +100 and ends).
    'left' goes back to 0. Deterministic."""
    mdp = {s: {"right": [(s + 1, 1.0, 0.0)], "left": [(0, 1.0, 0.0)]} for s in range(L)}
    mdp[0]["take"] = [("END", 1.0, 1.0)]
    mdp[L - 1]["right"] = [("END", 1.0, 100.0)]
    mdp["END"] = {}
    return mdp

L, G_C = 8, 0.95
corr = corridor_mdp(L)
best_return = 100 * G_C ** (L - 1)                    # walk right L times; reward arrives on step L
print(f"optimal return from state 0: {best_return:.1f}")
print("method                      regret after 300 eps   episodes that reached +100")
for name, kwargs in [("epsilon-greedy eps=0.1", dict(choose=epsilon_greedy(0.1))),
                     ("epsilon-greedy eps=0.5", dict(choose=epsilon_greedy(0.5))),
                     ("exploration fn k=100", dict(choose=None, explore_k=100.0))]:
    Q, rets = run_learning(GridEnv(corr, seed=5), 0, 300, G_C, 0.5, max_steps=30, **kwargs)
    regret = sum(best_return - g for g in rets)
    print(f"{name:26s}  {regret:20.0f}   {sum(g > 2 for g in rets):5d}")


# ---- block 8 ----
def next_cell(s, a, n):
    """Where action a would take us from s on an n x n grid (walls: stay put)."""
    nxt = (s[0] + ACTIONS[a][0], s[1] + ACTIONS[a][1])
    return nxt if 0 <= nxt[0] < n and 0 <= nxt[1] < n else s

def features(s, a, n, goal, pits):
    """Three features of a (state, action) pair, independent of the grid size."""
    nxt = next_cell(s, a, n)
    dist = abs(nxt[0] - goal[0]) + abs(nxt[1] - goal[1])
    return {"bias": 1.0, "dist-to-goal/10": dist / 10.0, "moves-into-pit": float(nxt in pits)}

def approx_q(w, s, a, n, goal, pits):
    return sum(w[k] * v for k, v in features(s, a, n, goal, pits).items())

def approx_q_learning(n, goal, pits, episodes, gamma=0.9, alpha=0.05, eps=0.2, seed=0):
    env = GridEnv(build_grid_mdp(n, 1.0, pits, goal, goal_reward=10.0, obstacle_reward=-10.0,
                                 step_reward=-1.0), seed=seed)
    rng, w = random.Random(seed), defaultdict(float)
    for _ in range(episodes):
        s = rng.choice(env.states)
        for _ in range(4 * n):
            acts = env.actions(s)
            a = rng.choice(acts) if rng.random() < eps else max(acts, key=lambda b: approx_q(w, s, b, n, goal, pits))
            s2, r = env.step(s, a)
            future = 0.0 if env.terminal(s2) else max(approx_q(w, s2, b, n, goal, pits) for b in env.actions(s2))
            diff = (r + gamma * future) - approx_q(w, s, a, n, goal, pits)
            for k, v in features(s, a, n, goal, pits).items():
                w[k] += alpha * diff * v                   # blame (or credit) the active features
            s = s2
            if env.terminal(s):
                break
    return dict(w)

def success_rate(w, n, goal, pits):
    """Follow the greedy policy from every non-terminal cell; count how many reach the goal."""
    ok, starts = 0, [(x, y) for x in range(n) for y in range(n) if (x, y) != goal and (x, y) not in pits]
    for s in starts:
        for _ in range(4 * n):
            a = max(ACTIONS, key=lambda b: approx_q(w, s, b, n, goal, pits))
            s = next_cell(s, a, n)                         # deterministic moves in this world
            if s == goal or s in pits:
                break
        ok += (s == goal)
    return ok, len(starts)

w = approx_q_learning(5, (4, 4), {(2, 2), (3, 1)}, episodes=300)
print("learned weights:", {k: round(v, 2) for k, v in w.items()})
for n, goal, pits in [(5, (4, 4), {(2, 2), (3, 1)}), (12, (0, 11), {(3, 3), (5, 8), (6, 9), (9, 2), (1, 10)})]:
    ok, total = success_rate(w, n, goal, pits)
    print(f"{n}x{n} grid: greedy policy reaches the goal from {ok}/{total} start cells "
          f"(a Q-table would need {4 * total} entries; we have {len(w)} weights)")


# ---- block 9 ----
# Recitation 7, Problem 3. A plus-shaped grid: A above C, E below, B left, D right.
STREAM = [("B", "East", "C", 2), ("C", "East", "A", 1), ("A", "South", "C", 2), ("C", "East", "D", 4),
          ("D", "West", "C", 2), ("C", "East", "D", 4), ("D", "West", "C", 2), ("C", "East", "E", 1),
          ("E", "East", "C", 1)]

T_r7, R_r7 = learn_model([STREAM])           # the counting code from 9.1, unchanged
for key in sorted(T_r7):
    print(f"T{key} = {T_r7[key]:.2f}   R = {R_r7[key]:g}")

def every_visit_mc(episodes, gamma):
    """Every visit to s contributes its return-to-the-end. Walk backwards: G_t = r_t + gamma*G_{t+1}."""
    returns = defaultdict(list)
    for ep in episodes:
        G = 0.0
        for s, a, s2, r in reversed(ep):
            G = r + gamma * G
            returns[s].append(G)
    return {s: sum(g) / len(g) for s, g in returns.items()}

print("every-visit MC:", {s: round(v, 2) for s, v in sorted(every_visit_mc([STREAM], 1.0).items())})
print("first-visit MC:", {s: round(v, 2) for s, v in sorted(direct_evaluation([STREAM], 1.0).items())})

# Part (c): TD on a second, shorter stream, gamma = 1, alpha = 0.5, printing V after every step.
V_r7 = defaultdict(float)
for step in [("B", "East", "C", 2), ("C", "South", "E", 4), ("C", "East", "A", 6), ("B", "East", "C", 2)]:
    td_learning([[step]], 1.0, 0.5, V_r7)     # one transition = one update
    print(f"after {step}:", {s: V_r7[s] for s in "ABCDE"})


# ---- block 10 ----
def sample_weights(n_samples, k, alpha):
    """How much each sample counts in V(s) at the end (starting from V = 0).
    Sequential TD updates once per sample; batched TD updates once per k samples with their mean."""
    eye = np.eye(n_samples)
    seq = np.zeros(n_samples)
    for i in range(n_samples):
        seq = (1 - alpha) * seq + alpha * eye[i]
    bat = np.zeros(n_samples)
    for start in range(0, n_samples, k):
        bat = (1 - alpha) * bat + alpha * eye[start:start + k].mean(axis=0)
    return seq, bat

seq_w, bat_w = sample_weights(n_samples=4, k=2, alpha=0.5)
print("weight of samples 1..4, sequential TD:", seq_w)
print("weight of samples 1..4, batched (k=2):", bat_w)


# ---- block 11 ----
def q_replay(transitions, actions, gamma, alpha, Q=None, show=True):
    """Tabular Q-learning on a fixed list of (s, a, s', r). Prints each update if show=True."""
    Q = defaultdict(float) if Q is None else Q
    for s, a, s2, r in transitions:
        sample = r + gamma * max(Q[(s2, b)] for b in actions)     # max over ALL actions at s'
        Q[(s, a)] = (1 - alpha) * Q[(s, a)] + alpha * sample
        if show:
            print(f"  ({s}, {a}, {s2}, {r:+g}):  Q({s},{a}) = {Q[(s, a)]:g}")
    return Q

print("Recitation 7, Problem 4 (alpha = 1, gamma = 0.9):")
Q4 = q_replay([("A", "Move", "B", 0), ("B", "Move", "C", 0), ("C", "Move", "A", 1),
               ("A", "Move", "B", 0), ("B", "Move", "C", 0)], ["Move", "Stay"], 0.9, 1.0)
print(" continue with two more samples:")
q_replay([("A", "Move", "B", 0), ("B", "Move", "D", 0)], ["Move", "Stay"], 0.9, 1.0, Q4)

Q6 = q_replay([("A", "Go", "B", 2), ("C", "Stop", "A", 0), ("B", "Stop", "A", -2),
               ("B", "Go", "C", -6), ("C", "Go", "A", 2), ("A", "Go", "A", -2)],
              ["Stop", "Go"], 1.0, 0.5, show=False)
print("Recitation 7, Problem 6(a):", f"Q(C,Stop) = {Q6[('C', 'Stop')]:g}, Q(C,Go) = {Q6[('C', 'Go')]:g}")


# ---- block 12 ----
# Recitation 7, Problem 5: states A, B, C, X; actions -> and <-; one episode repeated forever.
EPISODE_R7P5 = [("A", "->", "B", 0), ("B", "->", "C", 0), ("C", "<-", "B", 0), ("B", "<-", "A", 0),
                ("A", "->", "B", 0), ("B", "->", "A", 0), ("A", "->", "B", 0), ("B", "->", "C", 0),
                ("C", "->", "X", 1)]
T_p5, R_p5 = learn_model([EPISODE_R7P5])
print(f"T_hat(B,->,C) = {T_p5[('B', '->', 'C')]:.3f}   R_hat(C,->,X) = {R_p5[('C', '->', 'X')]:g}")

Q_p5, first_nonzero = defaultdict(float), {}
for it in range(1, 28):                                   # iteration numbers 1..27, as in the table
    s, a, s2, r = EPISODE_R7P5[(it - 1) % 9]
    q_replay([(s, a, s2, r)], ["->", "<-"], 0.9, 0.5, Q_p5, show=False)
    if Q_p5[(s, a)] != 0 and (s, a) not in first_nonzero:
        first_nonzero[(s, a)] = it
print("first iteration each Q(s,a) is nonzero:", first_nonzero)


# ---- block 13 ----
def linear_q(w, f):
    return sum(w[k] * f[k] for k in f)

def linear_q_update(w, f_sa, r, next_feature_list, gamma, alpha):
    """One approximate Q-learning step. Returns (new weights, difference, sample)."""
    future = max((linear_q(w, f) for f in next_feature_list), default=0.0)
    sample = r + gamma * future
    diff = sample - linear_q(w, f_sa)
    return {k: w[k] + alpha * diff * f_sa.get(k, 0.0) for k in w}, diff, sample

# Recitation 7, Problem 6(b): f1 = 1, f2 = +1 for Go, -1 for Stop. gamma = 1, alpha = 0.5.
feat_gs = {"Go": {"f1": 1, "f2": 1}, "Stop": {"f1": 1, "f2": -1}}   # same features in every state
w_r7 = {"f1": 0.0, "f2": 0.0}
for s, a, s2, r in [("A", "Go", "B", 4), ("B", "Stop", "A", 0)]:
    w_r7, diff, _ = linear_q_update(w_r7, feat_gs[a], r, feat_gs.values(), 1.0, 0.5)
    print(f"R7 6(b) after ({s},{a},{s2},{r}): difference = {diff:g}, weights = {w_r7}")

# Recitation 8, Problem 3: features read off the Pacman board.
F_s = {"up": {"g": 2, "p": 3}, "left": {"g": 4, "p": 1}, "right": {"g": 4, "p": 1}, "stay": {"g": 4, "p": 1}}
F_s2 = {"down": {"g": 2, "p": 0}, "stay": {"g": 0, "p": 0}}
w_r8 = {"g": -10.0, "p": 100.0}
print("R8 Q(s,.) before:", {a: linear_q(w_r8, f) for a, f in F_s.items()})
w_new, diff, sample = linear_q_update(w_r8, F_s["up"], 250, F_s2.values(), gamma=0.5, alpha=0.5)
print(f"R8 sample = {sample:g}, difference = {diff:g}, "
      f"tabular-style Q(s,up) = {linear_q(w_r8, F_s['up']) + 0.5 * diff:g}")
print("R8 new weights:", w_new)
print("R8 Q(s,.) after: ", {a: linear_q(w_new, f) for a, f in F_s.items()})


# ---- block 14 ----
candidates = {"exp(-n)*u": lambda u, n: np.exp(-n) * u, "1/n": lambda u, n: 1 / n,
              "u*n": lambda u, n: u * n, "u+n": lambda u, n: u + n, "u+10/n": lambda u, n: u + 10 / n}
print("f(u,n)       f(u,1) vs f(u,10), which looks better?")
for name, f in candidates.items():
    verdicts = []
    for u in (5.0, -5.0):
        rare, common = f(u, 1), f(u, 10)
        verdicts.append(f"u={u:+g}: {rare:7.3f} vs {common:7.3f} -> {'rare' if rare > common else 'common'}")
    print(f"{name:10s}  " + "  |  ".join(verdicts))
