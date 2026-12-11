"""Runnable code for ch20_practice_final_part2 of the PADM Feynman-style book.
All code blocks from the chapter, in order. Run: python ch20_practice_final_part2.py"""
# ---- block 1 ----
import numpy as np

def add_bias(X):
    return np.hstack([X, np.ones((len(X), 1))])

def fit_logreg(X, y, steps=4000, lr=0.5):
    """Logistic regression, y in {0,1}, by gradient ascent on the log-likelihood."""
    Xb, w = add_bias(X), np.zeros(X.shape[1] + 1)
    for _ in range(steps):
        p = 1 / (1 + np.exp(-Xb @ w))
        w += lr * Xb.T @ (y - p) / len(y)
    return lambda Z: 1 / (1 + np.exp(-add_bias(Z) @ w))      # returns P(C=1 | x)

def fit_perceptron(X, y, epochs=50):
    """Binary perceptron. Returns (predict, number of mistakes in the LAST epoch)."""
    Xb, w = add_bias(X), np.zeros(X.shape[1] + 1)
    for _ in range(epochs):
        mistakes = 0
        for xi, yi in zip(Xb, 2 * y - 1):                    # labels as -1/+1
            if yi * (w @ xi) <= 0:
                w, mistakes = w + yi * xi, mistakes + 1
    return (lambda Z: (add_bias(Z) @ w > 0).astype(int)), mistakes

def fit_nb(X, y, k=1):
    """Bernoulli naive Bayes on 0/1 word-presence features, Laplace smoothing k."""
    prior = np.array([np.mean(y == 0), np.mean(y == 1)])
    theta = np.array([(X[y == c].sum(0) + k) / ((y == c).sum() + 2 * k) for c in (0, 1)])
    def predict(Z):
        logp = [np.log(prior[c]) + (Z * np.log(theta[c]) + (1 - Z) * np.log(1 - theta[c])).sum(1)
                for c in (0, 1)]
        return (logp[1] > logp[0]).astype(int)
    return predict

def fit_full_bayes(X, y):
    """No naive assumption: a lookup table P(C | whole vector x)."""
    table = {}
    for xi, yi in zip(map(tuple, X), y):
        table.setdefault(xi, [0, 0])[yi] += 1
    return lambda Z: np.array([int(np.argmax(table.get(tuple(z), [1, 0]))) for z in Z])

def fit_mlp(X, y, hidden=8, steps=4000, lr=0.5, seed=0):
    """One hidden tanh layer, sigmoid output, cross-entropy loss, plain gradient descent."""
    rng = np.random.default_rng(seed)
    W1, b1 = rng.normal(0, 1, (X.shape[1], hidden)), np.zeros(hidden)
    w2, b2 = rng.normal(0, 1, hidden), 0.0
    for _ in range(steps):
        H = np.tanh(X @ W1 + b1)
        g = (1 / (1 + np.exp(-(H @ w2 + b2))) - y) / len(y)  # dLoss/dlogit
        gH = np.outer(g, w2) * (1 - H ** 2)
        w2, b2 = w2 - lr * H.T @ g, b2 - lr * g.sum()
        W1, b1 = W1 - lr * X.T @ gH, b1 - lr * gH.sum(0)
    return lambda Z: (np.tanh(Z @ W1 + b1) @ w2 + b2 > 0).astype(int)

def training_errors(X, y):
    preds = {"naive Bayes": fit_nb(X, y)(X),
             "full Bayes": fit_full_bayes(X, y)(X),
             "logistic reg": (fit_logreg(X, y)(X) > 0.5).astype(int),
             "perceptron": fit_perceptron(X, y)[0](X),
             "neural net": fit_mlp(X, y)(X)}
    return "  ".join(f"{k}={int((p != y).sum())}" for k, p in preds.items())

# (d) two points, separable by X1 alone (word 1 present only in the positive one)
X_d, y_d = np.array([[1, 1], [0, 1]]), np.array([1, 0])
print("(d) training errors:", training_errors(X_d, y_d))
# (e) XOR-style: label is 1 exactly when X1 and X2 agree (the sign of X1*X2 with +-1 coding)
X_e = np.array([[0, 0], [0, 1], [1, 0], [1, 1]] * 100)
y_e = (X_e[:, 0] == X_e[:, 1]).astype(int)
print("(e) XOR-like errors:", training_errors(X_e, y_e))
# ...but "separable given X1*X2" also includes AND (X1*X2 with 0/1 coding)
y_and = X_e[:, 0] * X_e[:, 1]
print("(e) AND-like errors:", training_errors(X_e, y_and))


# ---- block 2 ----
# (f) separable 1-D data plus ONE flipped label
X_f = np.arange(10.0).reshape(-1, 1)
y_f = (X_f[:, 0] >= 5).astype(int); y_f[7] = 0                  # the mislabeled point
_, last_epoch_mistakes = fit_perceptron(X_f, y_f, epochs=1000)
p_f = fit_logreg(X_f, y_f)(X_f)
print(f"(f) perceptron mistakes in epoch 1000: {last_epoch_mistakes}")
print(f"(f) logistic outputs range: [{p_f.min():.3f}, {p_f.max():.3f}]")

# (g) balanced data, then duplicate every positive example
rng = np.random.default_rng(0)
y_g = np.array([0] * 300 + [1] * 300)
X_g = (rng.random((600, 3)) < np.where(y_g[:, None] == 1, [0.7, 0.4, 0.5], [0.3, 0.5, 0.6])).astype(int)
X_g2, y_g2 = np.vstack([X_g, X_g[y_g == 1]]), np.concatenate([y_g, y_g[y_g == 1]])
probe = np.array([[0, 0, 0], [1, 1, 1]])
print("(g) LR P(C=1|x) before:", fit_logreg(X_g, y_g)(probe).round(3),
      " after:", fit_logreg(X_g2, y_g2)(probe).round(3))

def nb_params(X, y, k):
    prior1 = np.mean(y == 1)
    theta1 = (X[y == 1].sum(0) + k) / ((y == 1).sum() + 2 * k)  # P(x_i = 1 | C = 1)
    return prior1, theta1
for k in (0, 1):
    (p0, t0), (p1, t1) = nb_params(X_g, y_g, k), nb_params(X_g2, y_g2, k)
    print(f"(g) NB k={k}: P(C=1) {p0:.3f} -> {p1:.3f};  P(x_i=1|C=1) {t0.round(4)} -> {t1.round(4)}")

def nb_marginal(X, y, x):
    """P(X = x) under the fitted (unsmoothed) naive Bayes model."""
    tot = 0.0
    for c in (0, 1):
        th = X[y == c].mean(0)
        tot += np.mean(y == c) * np.prod(np.where(x == 1, th, 1 - th))
    return tot
for x in probe:
    print(f"(g) NB P(X={x}) {nb_marginal(X_g, y_g, x):.4f} -> {nb_marginal(X_g2, y_g2, x):.4f}")


# ---- block 3 ----
from itertools import product

def threshold_separable(x, y):
    """Is there a single cut x > t (or x < t) that classifies every point?"""
    cuts = np.concatenate([[x.min() - 1], (np.sort(x)[:-1] + np.sort(x)[1:]) / 2, [x.max() + 1]])
    return any(np.all((x > t) == y) or np.all((x < t) == y) for t in cuts)
print("(a) separable:", threshold_separable(np.array([1, 2, 3]), np.array([0, 0, 1])))
print("(b) separable:", threshold_separable(np.arange(1, 7), np.array([0, 0, 1, 0, 0, 1])))

y9 = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])
X9 = np.array([[1, 0, 0, 0, 0, 1, 0, 0, 1, 1],
               [0, 0, 1, 0, 0, 1, 1, 1, 1, 1],
               [0, 0, 0, 0, 0, 0, 1, 1, 0, 0]]).T

prior9 = np.array([np.mean(y9 == 0), np.mean(y9 == 1)])
theta9 = np.array([X9[y9 == c].mean(0) for c in (0, 1)])         # MLE P(x_i=1 | y=c)
print("P(y=1) =", prior9[1], "  P(x_i=1|y=0) =", theta9[0], "  P(x_i=1|y=1) =", theta9[1])
print("(d) naive Bayes parameters:", 1 + theta9.size, "  (e) full joint:", 2 ** 4 - 1)

def nb9_scores(x, use_prior=True):
    lik = np.prod(np.where(np.array(x) == 1, theta9, 1 - theta9), axis=1)
    return lik * prior9 if use_prior else lik
print("(c) x1x2x3 -> score(y=0), score(y=1) -> label")
for x in product((0, 1), repeat=3):
    s = nb9_scores(x)
    label = int(np.argmax(s)) if s.max() > 0 else "tie (all zero)"
    print(f"    {x}  {s[0]:.4f}  {s[1]:.4f}  -> {label}")
same = all(np.argmax(nb9_scores(x)) == np.argmax(nb9_scores(x, False)) for x in product((0, 1), repeat=3))
print("dropping the prior changes no prediction here:", same)

# (f) an unseen feature x4 under Laplace smoothing: zero counts in both classes
n_y = np.array([(y9 == 0).sum(), (y9 == 1).sum()])
p_x4 = (0 + 1) / (0 + 2)                     # never observed: (count + k)/(N + 2k) with N = 0
print("(f) P(x4=1|y) =", [p_x4, p_x4], "-> ratio between classes:", p_x4 / p_x4)
p_x4_zero = 1 / (n_y + 2)                    # variant: x4 recorded but always 0 in training
print("    if x4 had been recorded (always 0): P(x4=1|y) =", p_x4_zero.round(4))


# ---- block 4 ----
sig = lambda z: 1 / (1 + np.exp(-z))
relu = lambda z: np.maximum(z, 0)
rng9 = np.random.default_rng(1)
W, Xn = rng9.normal(0, 2, (1000, 3)), rng9.normal(0, 2, (1000, 2))
z = W[:, 0] + W[:, 1] * Xn[:, 0] + W[:, 2] * Xn[:, 1]
nets = {"ReLU(w.x)": relu(z),
        "sum of 3 logistics": sig(W[:, 0]) + sig(W[:, 1] * Xn[:, 0]) + sig(W[:, 2] * Xn[:, 1]),
        "logistic(w.x)": sig(z),
        "ReLU(logistic(w.x))": relu(sig(z))}
print("(g) net                  max|net - sigma(w.x)|  output range")
for name, out in nets.items():
    print(f"    {name:22s} {np.abs(out - sig(z)).max():10.4f}       [{out.min():.2f}, {out.max():.2f}]")

# (h) squared loss through a sigmoid: check the update direction numerically
w, x, yt, eta, h = np.array([0.3, -0.5, 0.8]), np.array([1.0, 2.0, -1.0]), 1.0, 0.1, 1e-6
loss = lambda w: 0.5 * (yt - sig(w @ x)) ** 2
num_grad = (loss(w + h * np.eye(3)[1]) - loss(w - h * np.eye(3)[1])) / (2 * h)
hw = sig(w @ x)
print(f"(h) numeric dL/dw2 = {num_grad:.6f};  -(y-h)h(1-h)x2 = {-(yt - hw) * hw * (1 - hw) * x[1]:.6f}")
print(f"    so w2 <- w2 - eta*dL/dw2 = w2 + eta*(y-h)h(1-h)x2 = {w[1] + eta * (yt - hw) * hw * (1 - hw) * x[1]:.6f}")

# (i)-(j) Albert's network
def albert(p, x, y, a, q):
    D = (p["wx"] * x + p["bx"]) + (p["wy"] * y + p["by"])
    E = relu(D); G = p["wa"] * a + p["ba"]; F = E + G
    return 0.5 * (F - q) ** 2, D, E, F, G
p0 = dict(wx=0.7, bx=0.2, wy=-0.4, by=0.5, wa=1.3, ba=-0.6)
state = dict(x=2.0, y=1.0, a=3.0, q=4.0)
def numeric(name):
    up, dn = dict(p0), dict(p0); up[name] += h; dn[name] -= h
    return (albert(up, **state)[0] - albert(dn, **state)[0]) / (2 * h)
L, D, E, F, G = albert(p0, **state)
dL_dF, dF_dE, dE_dD, dD_dbx = F - state["q"], 1.0, float(D > 0), 1.0
dF_dG, dG_dba, dba_dbx, dG_dbx = 1.0, 1.0, 0.0, 0.0
options = [dL_dF * dF_dE * dE_dD,
           dL_dF * dF_dE * dE_dD * dD_dbx,
           dL_dF * (dF_dE * dE_dD * dD_dbx + dF_dG * dG_dba * dba_dbx),
           dL_dF * (dF_dE * dE_dD * dD_dbx + dF_dG * dG_dbx)]
print("(j) numeric dL/dbx =", round(numeric("bx"), 6), "  options:", [round(float(o), 6) for o in options])
print("(i) dL/dwx numeric", round(numeric("wx"), 6), " = dL/dF*relu'(D)*x =", round(dL_dF * dE_dD * state["x"], 6),
      "(no wa anywhere)")
shifted = dict(p0, bx=0.0, by=p0["by"] + p0["bx"])     # fold bx into by
print("(i) loss with bx folded into by:", round(albert(shifted, **state)[0], 6), "vs", round(L, 6))


# ---- block 5 ----
def q_learning_pass(samples, alpha, gamma, actions, Q=None, terminal=(), verbose=True):
    """One pass of Q-learning over (s, a, s', r) samples, in order. Unseen Q-values are 0."""
    Q = dict(Q or {})
    for s, a, s2, r in samples:
        future = 0.0 if s2 in terminal else max(Q.get((s2, b), 0.0) for b in actions)
        old = Q.get((s, a), 0.0)
        Q[(s, a)] = (1 - alpha) * old + alpha * (r + gamma * future)
        if verbose:
            print(f"  ({s},{a})->{s2} r={r:>3}: sample={r + gamma * future:>6}  Q: {old} -> {Q[(s, a)]}")
    return Q

drone = [("S1", "F", "S2", 3), ("S2", "F", "D2", -5), ("D2", "H", "S2", 4),
         ("S2", "F", "S3", 10), ("S3", "F", "S4", 50)]
Qd = q_learning_pass(drone, alpha=0.5, gamma=1.0, actions=("F", "H"), terminal=("S4",))
for s in ("S1", "S2", "D2", "S3"):
    qf, qh = Qd.get((s, "F"), 0.0), Qd.get((s, "H"), 0.0)
    print(f"  pi({s}) = {'F' if qf > qh else 'H' if qh > qf else 'tie'}   (Q_F={qf}, Q_H={qh})")


# ---- block 6 ----
import random

def run_explorer(policy, episodes=2000, seed=0):
    random.seed(seed)
    Q, N = {"small": 0.0, "big": 0.0}, {"small": 0, "big": 0}
    reward = {"small": 1.0, "big": 10.0}
    for _ in range(episodes):
        a = policy(Q)
        N[a] += 1
        Q[a] += (reward[a] - Q[a]) / N[a]          # alpha = 1/N: a decaying learning rate
    return {k: round(v, 2) for k, v in Q.items()}, N

greedy = lambda Q: max(Q, key=Q.get)           # ties go to the first key, "small"
policies = {"uniform random": lambda Q: random.choice(["small", "big"]),
            "greedy": greedy,
            "eps-greedy 0.1": lambda Q: random.choice(["small", "big"]) if random.random() < 0.1 else greedy(Q),
            "fixed optimal": lambda Q: "big"}
for name, pol in policies.items():
    Q, N = run_explorer(pol)
    print(f"{name:15s} Q={Q}  visits={N}")


# ---- block 7 ----
parents11 = {"A": [], "B": ["A"], "C": [], "D": ["B"], "E": ["B", "C"], "F": ["D", "E"]}

def first_elimination(parents, var):
    """Scope of the factor created by eliminating `var` first (all CPTs as initial factors)."""
    scopes = [{v, *ps} for v, ps in parents.items()]
    touched = [s for s in scopes if var in s]
    joined = set().union(*touched)
    return sorted(joined), sorted(joined - {var})

def is_polytree(parents):
    """No cycles in the undirected skeleton (union-find)."""
    root = {v: v for v in parents}
    def find(v):
        while root[v] != v:
            v = root[v]
        return v
    for v, ps in parents.items():
        for p in ps:
            a, b = find(v), find(p)
            if a == b:
                return False
            root[a] = b
    return True

print("polytree?", is_polytree(parents11), "  largest CPT has", max(len(p) + 1 for p in parents11.values()), "variables")
for v in "ABCDEF":
    joined, new = first_elimination(parents11, v)
    print(f"eliminate {v}: multiply over {joined} (2^{len(joined)} rows) -> new factor f{tuple(new)}")


# ---- block 8 ----
# P(var = 1 | parent values), invented for illustration
cpt11 = {"A": {(): 0.3},
         "B": {(1,): 0.8, (0,): 0.3},
         "C": {(): 0.4},
         "D": {(1,): 0.3, (0,): 0.1},
         "E": {(1, 1): 0.9, (1, 0): 0.2, (0, 1): 0.3, (0, 0): 0.05},
         "F": {(1, 1): 0.1, (1, 0): 0.02, (0, 1): 0.005, (0, 0): 0.001}}
ORDER11 = ["A", "B", "C", "D", "E", "F"]

def p_given_parents(parents, cpt, v, assign):
    p1 = cpt[v][tuple(assign[p] for p in parents[v])]
    return p1 if assign[v] == 1 else 1 - p1

def joint(parents, cpt, assign):
    return float(np.prod([p_given_parents(parents, cpt, v, assign) for v in parents]))

def enumerate_query(parents, cpt, order, query, evidence):
    """Exact P(query = 1 | evidence) by summing the full joint."""
    num = den = 0.0
    for vals in product((0, 1), repeat=len(order)):
        a = dict(zip(order, vals))
        if all(a[k] == v for k, v in evidence.items()):
            pj = joint(parents, cpt, a); den += pj; num += pj * a[query]
    return num / den, den

def prior_sample(parents, cpt, order, rng):
    a = {}
    for v in order:                                 # topological order
        a[v] = int(rng.random() < cpt[v][tuple(a[p] for p in parents[v])])
    return a

exact, pF = enumerate_query(parents11, cpt11, ORDER11, "A", {"F": 1})
print(f"P(F=1) = {pF:.4f}   exact P(A=1 | F=1) = {exact:.4f}")

rng11, N = np.random.default_rng(0), 5000
kept = [s for s in (prior_sample(parents11, cpt11, ORDER11, rng11) for _ in range(N)) if s["F"] == 1]
print(f"rejection:  kept {len(kept)} of {N} samples, estimate {np.mean([s['A'] for s in kept]):.4f}")

ws, As = [], []
for _ in range(N):                                  # likelihood weighting: fix F=1, weight by P(F=1|d,e)
    s = prior_sample(parents11, cpt11, ORDER11[:-1], rng11)
    ws.append(cpt11["F"][(s["D"], s["E"])]); As.append(s["A"])
ws, As = np.array(ws), np.array(As)
print(f"likelihood weighting: estimate {ws @ As / ws.sum():.4f}, effective sample size {ws.sum() ** 2 / (ws ** 2).sum():.0f}")

def gibbs(parents, cpt, order, evidence, query, sweeps, rng, burn=200):
    a = {v: evidence.get(v, int(rng.integers(2))) for v in order}
    hits = 0
    for t in range(sweeps + burn):
        for v in order:
            if v in evidence:
                continue
            w = []
            for val in (0, 1):                      # P(v | everything else) is proportional to the joint
                a[v] = val; w.append(joint(parents, cpt, a))
            a[v] = int(rng.random() < w[1] / (w[0] + w[1]))
        hits += a[query] if t >= burn else 0
    return hits / sweeps
print(f"Gibbs ({N} sweeps): estimate {gibbs(parents11, cpt11, ORDER11, {'F': 1}, 'A', N, rng11):.4f}")


# ---- block 9 ----
for name, extra in [("H as a parent of F", {"H": [], "F": ["D", "E", "H"]}),
                    ("H as a child of F", {"H": ["F"]}),
                    ("H as a child of E and F", {"H": ["E", "F"]})]:
    net = dict(parents11, **extra)
    n_params = sum(2 ** len(ps) for ps in net.values())
    print(f"{name:25s} total parameters {n_params:2d}, polytree? {is_polytree(net)}")


# ---- block 10 ----
from fractions import Fraction as Fr

T12 = [[Fr(2, 3), Fr(1, 3), Fr(0)],
       [Fr(1, 6), Fr(1, 2), Fr(1, 3)],
       [Fr(0), Fr(0), Fr(1)]]
NAMES12 = ["healthy", "degraded", "dead"]
fmt = lambda v: "(" + ", ".join(str(x) for x in v) + ")"

def predict(belief):
    """One time step with no evidence: P(S_{t+1}=j) = sum_i P(S_t=i) T[i][j]."""
    return [sum(belief[i] * T12[i][j] for i in range(3)) for j in range(3)]

b0 = [Fr(1), Fr(0), Fr(0)]
b1 = predict(b0); b2 = predict(b1)
print("(a) P(S1) =", fmt(b1), "  P(S2) =", fmt(b2))

# (c) forward part: P(S2 | S0=healthy) = b2.  Backward part: P(S4=dead | S2=i) = sum_s3 T[i][s3] T[s3][dead]
back = [sum(T12[i][k] * T12[k][2] for k in range(3)) for i in range(3)]
unnorm = [b2[i] * back[i] for i in range(3)]
z = sum(unnorm)
print("    P(S4=dead | S2=i) =", fmt(back))
print("    unnormalized       =", fmt(unnorm), "  P(S4=dead | S0=healthy) =", z)
print("(c) P(S2 | S0=healthy, S4=dead) =", fmt([u / z for u in unnorm]))


# ---- block 11 ----
Q13 = {}
for s, roll, stop in zip(range(2, 8), [0, 0, 5, 3, 4, 2], [2, 3, 4, 5, 6, 7]):
    Q13[(s, "Roll")], Q13[(s, "Stop")] = float(roll), float(stop)
traj = [(2, "Roll", 4, 0), (4, "Roll", 7, 0), (7, "Stop", "Done", 7)]
Q13 = q_learning_pass(traj, alpha=0.5, gamma=1.0, actions=("Roll", "Stop"), Q=Q13, terminal=("Done",))
print("(d) Q(s,Roll):", [Q13[(s, "Roll")] for s in range(2, 8)])
print("    Q(s,Stop):", [Q13[(s, "Stop")] for s in range(2, 8)])

# (c) exploration bonuses for an action tried 1 time vs 100 times (Q = 5 for both)
k, Nother = 2.0, 100
bonus = {"Q": lambda q, n: q, "Q + N": lambda q, n: q + n, "Q + k/N": lambda q, n: q + k / n,
         "Q + sqrt(log(sum N)/N)": lambda q, n: q + np.sqrt(np.log(n + Nother) / n),
         "1/N^2": lambda q, n: 1 / n ** 2}
print("(c) f for rarely-tried (N=1) vs often-tried (N=100) action, both Q=5:")
for name, f in bonus.items():
    lo, hi = f(5.0, 1), f(5.0, 100)
    print(f"    {name:24s} {lo:8.3f} {hi:8.3f}  -> {'favors rare' if lo > hi else 'no push toward rare'}")


# ---- block 12 ----
LIMIT, FACES = 10, range(1, 7)
V13 = {s: float(s) for s in range(2, LIMIT + 1)}     # value iteration for the stand-in game
for _ in range(50):
    V13 = {s: max(s, np.mean([V13[s + d] if s + d <= LIMIT else 0.0 for d in FACES])) for s in V13}
qstar5 = np.mean([V13[5 + d] if 5 + d <= LIMIT else 0.0 for d in FACES])
print(f"stand-in game: Q*(5,Roll) = {qstar5:.3f}, Q*(5,Stop) = 5  -> optimal pi(5) = Roll")

def learn_blackjack(alpha_rule, episodes=60000, seed=0):
    rnd = random.Random(seed)
    Q, N, flips, last, history = {}, {}, 0, None, []
    for ep in range(episodes):
        s = rnd.randint(2, 7)
        while s != "Done":
            a = rnd.choice(["Roll", "Stop"])
            if a == "Stop":
                s2, r = "Done", s
            else:
                t = s + rnd.choice(FACES)
                s2, r = (t, 0) if t <= LIMIT else ("Done", 0)
            future = 0.0 if s2 == "Done" else max(Q.get((s2, b), 0.0) for b in ("Roll", "Stop"))
            N[(s, a)] = N.get((s, a), 0) + 1
            al = alpha_rule(N[(s, a)])
            Q[(s, a)] = (1 - al) * Q.get((s, a), 0.0) + al * (r + future)
            if s == 5 and ep >= episodes - 20000:          # watch the greedy action at 5
                g = "Roll" if Q.get((5, "Roll"), 0) > Q.get((5, "Stop"), 0) else "Stop"
                flips += (last is not None and g != last); last = g
                history.append(Q.get((5, "Roll"), 0.0))
            s = s2
    return Q, flips, history

for name, rule in [("alpha = 1", lambda n: 1.0), ("alpha = 0.5", lambda n: 0.5),
                   ("alpha = 1/N", lambda n: 1.0 / n)]:
    Q, flips, hist = learn_blackjack(rule)
    print(f"{name:12s} final Q(5,Roll)={Q[(5, 'Roll')]:6.3f}  range late={min(hist):6.3f}..{max(hist):6.3f}"
          f"  greedy flips at 5 (late)={flips}")


# ---- block 13 ----
parents14 = {"A": [], "C": [], "B": ["A", "C"], "D": ["B"], "F": ["C"], "E": ["B", "F"], "G": ["F"]}
ORDER14 = ["A", "C", "B", "D", "F", "E", "G"]

def ancestors(parents, nodes):
    seen, stack = set(nodes), list(nodes)
    while stack:
        for p in parents[stack.pop()]:
            if p not in seen:
                seen.add(p); stack.append(p)
    return seen

def d_separated(parents, x, y, given=()):
    keep = ancestors(parents, {x, y, *given})
    nbrs = {v: set() for v in keep}
    for v in keep:
        ps = [p for p in parents[v] if p in keep]
        for p in ps:
            nbrs[v].add(p); nbrs[p].add(v)
        for p in ps:                                     # moralize: marry co-parents
            for q in ps:
                if p != q:
                    nbrs[p].add(q)
    seen, stack = {x}, [x]
    while stack:
        for n in nbrs[stack.pop()] - set(given):
            if n == y:
                return False
            if n not in seen:
                seen.add(n); stack.append(n)
    return True

def numerically_independent(x, y, given=(), seed=0):
    """Check P(x,y|z) = P(x|z)P(y|z) on random CPTs, by enumeration."""
    r = np.random.default_rng(seed)
    cpt = {v: {pv: r.uniform(0.1, 0.9) for pv in product((0, 1), repeat=len(ps))} for v, ps in parents14.items()}
    P = {}
    for vals in product((0, 1), repeat=7):
        a = dict(zip(ORDER14, vals))
        key = (a[x], a[y], tuple(a[g] for g in given))
        P[key] = P.get(key, 0.0) + joint(parents14, cpt, a)
    for zv in product((0, 1), repeat=len(given)):
        pz = sum(P[(i, j, zv)] for i in (0, 1) for j in (0, 1))
        for i, j in product((0, 1), repeat=2):
            pxz = sum(P[(i, jj, zv)] for jj in (0, 1)); pyz = sum(P[(ii, j, zv)] for ii in (0, 1))
            if abs(P[(i, j, zv)] / pz - pxz * pyz / pz ** 2) > 1e-9:
                return False
    return True

print("1. polytree?", is_polytree(parents14))
for x, y in [("A", "C"), ("C", "E"), ("D", "C")]:
    print(f"{x} indep {y}: graph says {d_separated(parents14, x, y)}, numbers say {numerically_independent(x, y)}")
    changers = [z for z in ORDER14 if z not in (x, y) and d_separated(parents14, x, y, (z,)) != d_separated(parents14, x, y)]
    print(f"   single observations that flip it: {changers or 'none'}")
print("   C indep E given {B,F}?", d_separated(parents14, "C", "E", ("B", "F")),
      numerically_independent("C", "E", ("B", "F")))
print("8. parameters:", sum(2 ** len(ps) for ps in parents14.values()))
mb = set(parents14["B"]) | {c for c, ps in parents14.items() if "B" in ps}
mb |= {p for c, ps in parents14.items() if "B" in ps for p in ps} - {"B"}
print("11. Markov blanket of B:", sorted(mb))
print("10. eliminating B first creates f", tuple(first_elimination(parents14, "B")[1]))
print("    A indep G?", d_separated(parents14, "A", "G"), " so P(A|G) = P(A)")


# ---- block 14 ----
r14 = np.random.default_rng(7)
cpt14 = {v: {pv: r14.uniform(0.1, 0.9) for pv in product((0, 1), repeat=len(ps))} for v, ps in parents14.items()}
for c in (0, 1):
    pa = lambda a: cpt14["A"][()] if a else 1 - cpt14["A"][()]
    pb = lambda b, a: cpt14["B"][(a, c)] if b else 1 - cpt14["B"][(a, c)]
    formula = sum(cpt14["D"][(b,)] * pb(b, a) * pa(a) for a in (0, 1) for b in (0, 1))
    brute, _ = enumerate_query(parents14, cpt14, ORDER14, "D", {"C": c})
    print(f"P(D=1 | C={c}): formula {formula:.6f}   enumeration {brute:.6f}")
