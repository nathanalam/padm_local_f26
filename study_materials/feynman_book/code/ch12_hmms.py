"""Runnable code for ch12_hmms of the PADM Feynman-style book.
All code blocks from the chapter, in order. Run: python ch12_hmms.py"""
# ---- block 1 ----
import numpy as np

STATES = ["sun", "rain"]
# T[i, j] = P(X_t = j | X_{t-1} = i): rows are "from", columns are "to".
T = np.array([[0.9, 0.1],
              [0.3, 0.7]])

def elapse(belief):
    """One step of time with no evidence: P(X_t) = sum_x P(x) P(X_t | x) = T^T b."""
    return T.T @ belief

for name, b in [("start 50/50", np.array([0.5, 0.5])),
                ("start sun  ", np.array([1.0, 0.0])),
                ("start rain ", np.array([0.0, 1.0]))]:
    row = []
    for t in range(6):
        row.append(f"{b[0]:.3f}")
        b = elapse(b)
    for t in range(6, 30):
        b = elapse(b)
    print(name, "P(sun) at t=0..5:", " ".join(row), f"... t=30: {b[0]:.3f}")

# The stationary distribution solves T^T p = p: the eigenvector with eigenvalue 1.
vals, vecs = np.linalg.eig(T.T)
p = np.real(vecs[:, np.argmin(abs(vals - 1))])
print("stationary distribution:", {s: round(float(v), 4) for s, v in zip(STATES, p / p.sum())})


# ---- block 2 ----
# Sensor model: P(umbrella | X) for X in (sun, rain).
P_UMB = np.array([0.2, 0.9])

def observe(belief, umbrella):
    """Multiply by the likelihood of the evidence, then normalize."""
    like = P_UMB if umbrella else 1.0 - P_UMB
    unnorm = like * belief
    return unnorm / unnorm.sum()

def forward(prior, evidence, verbose=True):
    b = prior
    for t, e in enumerate(evidence, start=1):
        predicted = elapse(b)                        # predict: sum over x_{t-1}
        b = observe(predicted, e)                    # update: weight by P(e_t | X_t)
        if verbose:
            print(f"t={t} umbrella={str(e):5}  predict P(sun)={predicted[0]:.3f}"
                  f"  ->  update P(sun)={b[0]:.3f}, P(rain)={b[1]:.3f}")
    return b

forward(np.array([0.5, 0.5]), [True, True, False, False, True])


# ---- block 3 ----
from itertools import product as all_seqs

def viterbi(prior, evidence):
    """Most likely x_0..x_T given e_1..e_T, in log space, with backpointers."""
    logT, logP = np.log(T), np.log(P_UMB)
    m = np.log(prior)                                # m_0(x) = log P(x_0)
    back = []
    for e in evidence:
        log_like = logP if e else np.log(1.0 - P_UMB)
        scores = m[:, None] + logT                   # scores[i, j]: best path to i, then i -> j
        back.append(scores.argmax(axis=0))           # best predecessor of each j
        m = scores.max(axis=0) + log_like            # m_t(x) = log P(e|x) + max_x' [...]
    path = [int(m.argmax())]                         # best final state ...
    for bp in reversed(back):                        # ... then follow the backpointers
        path.append(int(bp[path[-1]]))
    return [STATES[i] for i in reversed(path)], m.max()

def brute_force(prior, evidence):
    best = None
    for seq in all_seqs(range(2), repeat=len(evidence) + 1):
        p = prior[seq[0]]
        for t, e in enumerate(evidence, start=1):
            p *= T[seq[t - 1], seq[t]] * (P_UMB[seq[t]] if e else 1 - P_UMB[seq[t]])
        if best is None or p > best[1]:
            best = ([STATES[i] for i in seq], p)
    return best

ev = [True, False, True]
path, logp = viterbi(np.array([0.5, 0.5]), ev)
print("evidence U1..U3:   ", ev)
print("Viterbi x0..x3:    ", path, f" P(path, e) = {np.exp(logp):.5f}")
best_seq, best_p = brute_force(np.array([0.5, 0.5]), ev)
print("brute force x0..x3:", best_seq, f" P(path, e) = {best_p:.5f}")
ev = [True, True, False, True, True, True, False]
print("longer evidence:   ", ["U" if e else "-" for e in ev])
print("Viterbi x1..x7:    ", viterbi(np.array([0.5, 0.5]), ev)[0][1:])


# ---- block 4 ----
N_CELLS = 20
DOORS = {1, 2, 6, 11, 13, 17}
door_map = np.array([c in DOORS for c in range(N_CELLS)])
MOVE = {0: 0.1, 1: 0.8, 2: 0.1}                     # P(advance by k cells)
P_SENSE_RIGHT = 0.9

def hall_elapse(belief):
    new = np.zeros(N_CELLS)
    for k, pk in MOVE.items():
        new += pk * np.roll(belief, k)               # mass at c moves to c + k (wraps)
    return new

def hall_likelihood(saw_door):
    return np.where(door_map == saw_door, P_SENSE_RIGHT, 1 - P_SENSE_RIGHT)

def bar(belief, true_pos):
    """ASCII belief: darker character = more probability. ^ marks the true cell."""
    levels = " .:-=+*#%@"
    cells = "".join(levels[min(9, int(p / belief.max() * 9.99))] for p in belief)
    marker = "".join("^" if c == true_pos else " " for c in range(N_CELLS))
    return cells, marker

# Simulate the true robot and its sensor readings.
rng = np.random.default_rng(8)
pos, truth, readings = 4, [], []
for t in range(10):
    pos = (pos + rng.choice(3, p=[MOVE[0], MOVE[1], MOVE[2]])) % N_CELLS
    saw = door_map[pos] if rng.random() < P_SENSE_RIGHT else not door_map[pos]
    truth.append(pos); readings.append(bool(saw))

print("map  |" + "".join("D" if d else "_" for d in door_map) + "|")
belief = np.full(N_CELLS, 1 / N_CELLS)
for t, (true_pos, saw) in enumerate(zip(truth, readings), start=1):
    belief = hall_elapse(belief)
    belief = belief * hall_likelihood(saw)
    belief /= belief.sum()
    cells, marker = bar(belief, true_pos)
    print(f"t={t:<3}|{cells}|  saw {'door' if saw else 'wall'}  P(true cell)={belief[true_pos]:.2f}")
    print(f"      {marker} ")


# ---- block 5 ----
def particle_filter_step(particles, saw_door, rng):
    n = len(particles)
    # 1. Elapse: each particle samples its own motion.
    particles = (particles + rng.choice(3, size=n, p=[MOVE[0], MOVE[1], MOVE[2]])) % N_CELLS
    # 2. Weight by the evidence likelihood.
    w = hall_likelihood(saw_door)[particles]
    # 3. Resample N particles with replacement, proportional to weight.
    return rng.choice(particles, size=n, p=w / w.sum())

rng = np.random.default_rng(1)
particles = rng.integers(0, N_CELLS, size=1000)      # uniform prior: 1000 random guesses
exact_b = np.full(N_CELLS, 1 / N_CELLS)
print("map  |" + "".join("D" if d else "_" for d in door_map) + "|")
for t, (true_pos, saw) in enumerate(zip(truth, readings), start=1):
    particles = particle_filter_step(particles, saw, rng)
    exact_b = hall_elapse(exact_b) * hall_likelihood(saw)
    exact_b /= exact_b.sum()
    approx = np.bincount(particles, minlength=N_CELLS) / len(particles)
    tv = 0.5 * np.abs(approx - exact_b).sum()        # total variation distance
    cells, marker = bar(approx, true_pos)
    print(f"t={t:<3}|{cells}|  occupied cells={len(set(particles)):2d}  TV to exact={tv:.3f}")


# ---- block 6 ----
LANDMARKS = np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]])
MOTION_STD = np.array([0.05, np.deg2rad(2)])         # noise on (delta_p, delta_theta)
SENSOR_STD = np.array([0.3, np.deg2rad(5)])          # noise on (range, bearing)

def wrap(a):                                         # angle into (-pi, pi]
    return (a + np.pi) % (2 * np.pi) - np.pi

def move(poses, dp, dth, rng):
    """Apply the noisy motion model to an (N, 3) array of poses."""
    n = len(poses)
    p = dp + rng.normal(0, MOTION_STD[0], n)
    th = poses[:, 2]
    return np.column_stack([poses[:, 0] + np.cos(th) * p, poses[:, 1] + np.sin(th) * p,
                            wrap(th + dth + rng.normal(0, MOTION_STD[1], n))])

def sense(poses):
    """Predicted (range, bearing) to every landmark: arrays of shape (N, n_landmarks)."""
    dx = LANDMARKS[None, :, 0] - poses[:, 0, None]
    dy = LANDMARKS[None, :, 1] - poses[:, 1, None]
    return np.hypot(dx, dy), wrap(np.arctan2(dy, dx) - poses[:, 2, None])

def log_weights(particles, z_r, z_b):
    r, b = sense(particles)
    err_r, err_b = (z_r - r) / SENSOR_STD[0], wrap(z_b - b) / SENSOR_STD[1]
    return -0.5 * (err_r ** 2 + err_b ** 2).sum(axis=1)   # Gaussian log-likelihood

rng = np.random.default_rng(7)
true_pose = np.array([[2.0, 3.0, 0.3]])
particles = np.column_stack([rng.uniform(0, 10, 1000), rng.uniform(0, 10, 1000),
                             rng.uniform(-np.pi, np.pi, 1000)])  # totally lost
for t in range(1, 9):
    true_pose = move(true_pose, 1.0, 0.25, rng)                  # robot drives a curve
    r, b = sense(true_pose)
    z_r = r + rng.normal(0, SENSOR_STD[0], r.shape)              # noisy measurements
    z_b = wrap(b + rng.normal(0, SENSOR_STD[1], b.shape))
    particles = move(particles, 1.0, 0.25, rng)                  # 1. elapse
    lw = log_weights(particles, z_r, z_b)                        # 2. weight (in logs)
    w = np.exp(lw - lw.max()); w /= w.sum()                      #    stable normalization
    idx = rng.choice(len(particles), size=len(particles), p=w)   # 3. resample
    particles = particles[idx] + rng.normal(0, [0.03, 0.03, np.deg2rad(1)], particles.shape)
    err = np.hypot(*(particles[:, :2].mean(axis=0) - true_pose[0, :2]))
    spread = particles[:, :2].std(axis=0).mean()
    print(f"t={t}: position error of particle mean = {err:5.2f} m,  particle spread = {spread:5.2f} m")
