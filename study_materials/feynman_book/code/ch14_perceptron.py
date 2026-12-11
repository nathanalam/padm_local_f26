"""Runnable code for ch14_perceptron of the PADM Feynman-style book.
All code blocks from the chapter, in order. Run: python ch14_perceptron.py"""
# ---- block 1 ----
import numpy as np

# Weights from the lecture: positive = evidence for SPAM, negative = evidence for HAM.
weights = {"# free": 4, "YOUR_NAME": -1, "MISSPELLED": 1, "FROM_FRIEND": -3}
emails = {
    "printer-cartridge spam": {"# free": 2, "YOUR_NAME": 0, "MISSPELLED": 2, "FROM_FRIEND": 0},
    "note from a friend":     {"# free": 0, "YOUR_NAME": 1, "MISSPELLED": 1, "FROM_FRIEND": 1},
}
for name, f in emails.items():
    activation = sum(weights[k] * f[k] for k in weights)     # the dot product w . f
    label = "+1 (SPAM)" if activation > 0 else "-1 (HAM)"
    print(f"{name:24s} w.f = {activation:+d}  ->  {label}")


# ---- block 2 ----
def predict_binary(w, f):
    """+1 if w.f >= 0 else -1 (ties go to +1)."""
    return 1 if np.dot(w, f) >= 0 else -1

def perceptron_step(w, f, y_star):
    """One perceptron step on example (f, y_star). Returns (new w, whether a mistake happened)."""
    if predict_binary(w, f) == y_star:
        return w, False                     # correct: no change!
    return w + y_star * f, True             # wrong: add or subtract the feature vector

names = ["BIAS", "win", "game", "vote", "the"]
stream = [("win the vote",     [1, 1, 0, 1, 1], -1),
          ("win the election", [1, 1, 0, 0, 1], -1),
          ("win the game",     [1, 1, 1, 0, 1], +1),
          ("win the game",     [1, 1, 1, 0, 1], +1)]
w = np.zeros(5, dtype=int)
print("           x            w.f  y*  mistake?  w after =", names)
for x, f, y_star in stream:
    f = np.array(f)
    act = int(np.dot(w, f))
    w, mistake = perceptron_step(w, f, y_star)
    print(f"{x:20s} {act:+3d}  {y_star:+d}  {str(mistake):8s}  {w}")


# ---- block 3 ----
def make_separable(n, rng, margin=0.15):
    """Points in [-1,1]^2 labeled by the secret line 0.8 x1 - x2 + 0.3 = 0, with a gap around it."""
    X, y = [], []
    while len(X) < n:
        x1, x2 = rng.uniform(-1, 1, size=2)
        s = 0.8 * x1 - x2 + 0.3
        if abs(s) < margin:
            continue                                # too close to the line: discard
        X.append([x1, x2, 1.0])                     # features: x1, x2, BIAS
        y.append(1 if s > 0 else -1)
    return np.array(X), np.array(y)

def train_binary(X, y, max_epochs=100):
    """Binary perceptron: sweep until a full epoch has no mistakes."""
    w = np.zeros(X.shape[1])
    history = []
    for epoch in range(max_epochs):
        mistakes = 0
        for f, y_star in zip(X, y):
            w, m = perceptron_step(w, f, y_star)
            mistakes += m
        history.append(mistakes)
        if mistakes == 0:
            break
    return w, history

def ascii_plot(X, labels, region, cols=48, rows=16):
    """Draw region(f) for every grid cell, then overwrite cells that contain data points."""
    grid = []
    for r in range(rows):
        x2 = 1 - (r + 0.5) * 2 / rows
        grid.append([region(np.array([-1 + (c + 0.5) * 2 / cols, x2, 1.0])) for c in range(cols)])
    for f, lab in zip(X, labels):
        c = min(cols - 1, int((f[0] + 1) / 2 * cols))
        r = min(rows - 1, int((1 - f[1]) / 2 * rows))
        grid[r][c] = lab
    print("\n".join("|" + "".join(row) + "|" for row in grid))

rng = np.random.default_rng(0)
X, y = make_separable(50, rng)
w, history = train_binary(X, y)
print("mistakes per epoch:", history)
print("final w (x1, x2, bias):", np.round(w, 2))
ascii_plot(X, ["+" if t > 0 else "o" for t in y], lambda f: "." if np.dot(w, f) >= 0 else " ")


# ---- block 4 ----
R = max(np.linalg.norm(f) for f in X)
u = np.array([0.8, -1.0, 0.3]); u = u / np.linalg.norm(u)      # the secret separator, unit length
gamma = min(t * np.dot(u, f) for f, t in zip(X, y))              # its worst-case margin
print(f"R = {R:.2f}, gamma = {gamma:.3f}")
print(f"total mistakes = {sum(history)}, Novikoff bound (R/gamma)^2 = {(R / gamma) ** 2:.1f}")


# ---- block 5 ----
def train_multiclass(X, y, n_classes, epochs=20):
    """Multiclass perceptron. Row W[c] is the weight vector of class c."""
    W = np.zeros((n_classes, X.shape[1]))
    history = []
    for epoch in range(epochs):
        mistakes = 0
        for f, y_star in zip(X, y):
            y_hat = int(np.argmax(W @ f))           # highest score wins
            if y_hat != y_star:
                W[y_hat] -= f                       # lower the score of the wrong answer
                W[y_star] += f                      # raise the score of the right answer
                mistakes += 1
        history.append(mistakes)
        if mistakes == 0:
            break
    return W, history

rng = np.random.default_rng(1)
centers = np.array([[-0.55, -0.45], [0.55, -0.45], [0.0, 0.55]])
Xm, ym = [], []
for c, mu in enumerate(centers):
    pts = mu + 0.18 * rng.standard_normal((25, 2))
    Xm += [[p[0], p[1], 1.0] for p in pts]
    ym += [c] * 25
Xm, ym = np.array(Xm), np.array(ym)
perm = rng.permutation(len(ym)); Xm, ym = Xm[perm], ym[perm]     # shuffle the examples

W, hist = train_multiclass(Xm, ym, 3)
print("mistakes per epoch:", hist)
print("W (rows = classes a, b, c; columns = x1, x2, bias):")
print(np.round(W, 2))
print("training accuracy:", np.mean(np.argmax(Xm @ W.T, axis=1) == ym))
ascii_plot(Xm, ["ABC"[c] for c in ym], lambda f: "abc"[int(np.argmax(W @ f))])


# ---- block 6 ----
def make_noisy(n, rng):
    """Two overlapping Gaussian clouds centered at x1 = -0.35 and x1 = +0.35: NOT separable."""
    y = rng.choice([-1, 1], size=n)
    pts = np.c_[0.35 * y, np.zeros(n)] + 0.4 * rng.standard_normal((n, 2))
    return np.c_[pts, np.ones(n)], y

def accuracy(w, X, y):
    return np.mean(np.where(X @ w >= 0, 1, -1) == y)

rng = np.random.default_rng(2)
Xtr, ytr = make_noisy(100, rng)
Xte, yte = make_noisy(1000, rng)

w = np.zeros(3)
w_sum, count = np.zeros(3), 0                  # running sum for the averaged perceptron
print("epoch  mistakes   w (x1, x2, bias)        held-out acc: last-w  averaged-w")
for epoch in range(1, 11):
    mistakes = 0
    for i in rng.permutation(len(ytr)):        # shuffle every epoch
        w, m = perceptron_step(w, Xtr[i], ytr[i])
        mistakes += m
        w_sum += w
        count += 1
    w_avg = w_sum / count
    print(f"{epoch:5d}  {mistakes:8d}   {str(np.round(w, 2)):22s}  "
          f"{accuracy(w, Xte, yte):.3f}   {accuracy(w_avg, Xte, yte):.3f}")


# ---- block 7 ----
# --- Recitation 11, Wilson's perceptron: features [spin, angle], no bias ---
shots = np.array([[-5, 1], [3, -2], [-2, -1], [4, 2]])
labels = np.array([+1, -1, -1, +1])
w0 = np.array([1, -1])
print("(e) activation on shot 1:", int(np.dot(w0, shots[0])),
      "-> predict", predict_binary(w0, shots[0]), " truth", labels[0])
w1, _ = perceptron_step(w0, shots[0], labels[0])
print("    weights after the update [w_spin, w_angle] =", w1)
w_angle_only = np.array([0, 1])
print("(f) w = [0, 1] predicts", [predict_binary(w_angle_only, f) for f in shots], " truth", labels.tolist())

def perceptron_until_clean(F, y, max_epochs=5000):
    """Run the binary perceptron from w = 0. Return the epoch of the first mistake-free pass, or None."""
    w = np.zeros(F.shape[1])
    for epoch in range(1, max_epochs + 1):
        mistakes = 0
        for f, t in zip(F, y):
            w, m = perceptron_step(w, f, t)
            mistakes += m
        if mistakes == 0:
            return epoch, w
    return None, w

def feature_report(points, y, names):
    for name in names:
        phi = maps[name]
        F = np.array([phi(x1, x2) for x1, x2 in points], dtype=float)
        epoch, w = perceptron_until_clean(F, y)
        verdict = f"separates after {epoch} epochs" if epoch else "still making mistakes after 5000 epochs"
        print(f"   {name:18s} {verdict}")

maps = {"x1, x2":          lambda a, b: [a, b],
        "x1, x2, 1":       lambda a, b: [a, b, 1],
        "x1, x2, x1^2":    lambda a, b: [a, b, a * a],
        "x1, x2, x1^2, 1": lambda a, b: [a, b, a * a, 1],
        "x1, x2, x2^2, 1": lambda a, b: [a, b, b * b, 1]}
# (g) plots, coordinates read off the figures
plot1 = [(-2.5, 1.5), (-1.4, 1.5), (-1, 0.5), (0, -0.5), (1, 0.5), (1.5, 0.5), (2.3, 0), (-1, -1.5), (0.2, -2.2)]
y1 = np.array([-1, +1, +1, +1, +1, +1, -1, -1, -1])
plot2 = [(-2, 2), (-1, 2), (-2, 1), (-1, 1)]
y2 = np.array([-1, -1, +1, +1])
print("(g) plot 1 (parabola-shaped classes):")
feature_report(plot1, y1, ["x1, x2", "x1, x2, 1", "x1, x2, x1^2", "x1, x2, x1^2, 1"])
print("    plot 2 (two rows of points):")
feature_report(plot2, y2, ["x1, x2", "x1, x2, 1", "x1, x2, x1^2", "x1, x2, x2^2, 1"])


# ---- block 8 ----
# --- Easter Island perceptron: samples (cost, popularity) -> enjoyed? First weight = bias. ---
gifts = np.array([[1, 3], [1, -1.5], [2, 2], [3, 1], [4, 1]])
enjoyed = np.array([-1, -1, +1, -1, +1])
with_bias = np.c_[np.ones(5), gifts]
for w in ([4, 1, 1], [2, -1, 1], [-2, 1, -1]):
    right = sum(predict_binary(np.array(w), f) == t for f, t in zip(with_bias, enjoyed))
    print(f"(a) w = {str(w):12s} classifies {right} of 5 correctly")
x1, x2 = gifts[:, 0], gifts[:, 1]
extra = {"|x1| + |x2|":        np.abs(x1) + np.abs(x2),
         "x1 * x2":            x1 * x2,
         "(x1 mod 2) * |x2|":  (x1 % 2) * np.abs(x2)}
for name, x3 in extra.items():
    epoch, w = perceptron_until_clean(np.c_[with_bias, x3], enjoyed)
    print(f"(b) add x3 = {name:18s} x3 = {x3.tolist()}  ->",
          f"separable (clean pass at epoch {epoch})" if epoch else "no clean pass in 5000 epochs")
w = np.array([1, 2, 2, 0])
f1 = np.array([1, 1, 3, 1 - 3])                   # [bias, x1, x2, x3 = x1 - x2] for sample 1
print("(c) activation", int(w @ f1), "-> predict", predict_binary(w, f1), " truth -1;  new w =",
      perceptron_step(w, f1, -1)[0])
