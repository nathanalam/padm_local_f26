"""Runnable code for ch16_neural_nets of the PADM Feynman-style book.
All code blocks from the chapter, in order. Run: python ch16_neural_nets.py"""
# ---- block 1 ----
import itertools
import numpy as np

X_xor = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
y_xor = np.array([0, 1, 1, 0])

grid = np.linspace(-3, 3, 25)
best = 0
for w1, w2, b in itertools.product(grid, grid, grid):
    pred = (X_xor @ np.array([w1, w2]) + b > 0).astype(int)   # a linear classifier
    best = max(best, int(np.sum(pred == y_xor)))
print(f"tried {len(grid) ** 3} linear classifiers; best gets {best} of 4 XOR points right")


# ---- block 2 ----
def relu(z):
    return np.maximum(0, z)

W1 = np.array([[1.0, 1.0],      # column j holds the input weights of hidden unit j
               [1.0, 1.0]])
b1 = np.array([0.0, -1.0])
w2 = np.array([1.0, -2.0])      # output = 1*h1 - 2*h2

H = relu(X_xor @ W1 + b1)       # hidden layer: the NEW features
out = H @ w2
for x, h, o, t in zip(X_xor, H, out, y_xor):
    print(f"x = {x}  ->  hidden h = {h}  ->  output = {o:+.0f}   (target {t})")


# ---- block 3 ----
def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))

class MLP:
    """Fully connected network: ReLU hidden layers, one sigmoid output, log loss (+ optional L2)."""

    def __init__(self, sizes, rng):
        # sizes like [2, 8, 1]. He initialization: random, scaled by sqrt(2 / fan_in).
        self.W = [rng.normal(0, np.sqrt(2 / m), size=(m, n)) for m, n in zip(sizes[:-1], sizes[1:])]
        self.b = [np.zeros(n) for n in sizes[1:]]

    def forward(self, X):
        self.a, self.z = [X], []                    # cache everything for the backward pass
        for l, (W, b) in enumerate(zip(self.W, self.b)):
            z = self.a[-1] @ W + b
            self.z.append(z)
            last = (l == len(self.W) - 1)
            self.a.append(sigmoid(z) if last else relu(z))
        return self.a[-1][:, 0]                     # P(y = 1 | x) for each row of X

    def loss(self, X, y, lam=0.0):
        p = np.clip(self.forward(X), 1e-12, 1 - 1e-12)
        data_loss = -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
        return data_loss + lam / 2 * sum(np.sum(W ** 2) for W in self.W)

    def backward(self, y, lam=0.0):
        """Gradients of loss(X, y, lam) for the X of the last forward() call."""
        delta = (self.a[-1] - y[:, None]) / len(y)              # output: (y_hat - y) / N
        grad_W, grad_b = [None] * len(self.W), [None] * len(self.W)
        for l in reversed(range(len(self.W))):
            grad_W[l] = self.a[l].T @ delta + lam * self.W[l]   # (input)^T (blame) + L2 term
            grad_b[l] = delta.sum(axis=0)
            if l > 0:                                           # pass blame to the layer below
                delta = (delta @ self.W[l].T) * (self.z[l - 1] > 0)
        return grad_W, grad_b

    def step(self, X, y, lr, lam=0.0):
        """One gradient-descent step on (X, y)."""
        self.forward(X)
        grad_W, grad_b = self.backward(y, lam)
        for l in range(len(self.W)):
            self.W[l] -= lr * grad_W[l]
            self.b[l] -= lr * grad_b[l]


# ---- block 4 ----
check_net = MLP([2, 5, 4, 1], np.random.default_rng(3))
Xg = np.random.default_rng(4).normal(size=(6, 2))
yg = np.array([0, 1, 1, 0, 1, 0])
lam, h = 0.1, 1e-6

check_net.forward(Xg)
grad_W, _ = check_net.backward(yg, lam)
worst, n_checked = 0.0, 0
for l, W in enumerate(check_net.W):
    for idx in np.ndindex(W.shape):
        old = W[idx]
        W[idx] = old + h; loss_plus = check_net.loss(Xg, yg, lam)
        W[idx] = old - h; loss_minus = check_net.loss(Xg, yg, lam)
        W[idx] = old                                            # put it back
        numeric = (loss_plus - loss_minus) / (2 * h)
        worst = max(worst, abs(numeric - grad_W[l][idx]))
        n_checked += 1
print(f"checked {n_checked} weights; largest |backprop - finite difference| = {worst:.1e}")


# ---- block 5 ----
net = MLP([2, 8, 1], np.random.default_rng(0))
for epoch in range(2001):
    if epoch % 500 == 0:
        print(f"epoch {epoch:4d}   loss = {net.loss(X_xor, y_xor):.4f}   "
              f"P(y=1) = {np.round(net.forward(X_xor), 3)}")
    net.step(X_xor, y_xor, lr=0.5)


# ---- block 6 ----
def make_moons(n, rng, noise=0.3):
    """Two interleaving half-circles in 2-D (like sklearn's make_moons), labels 0/1, Gaussian noise."""
    y = rng.integers(0, 2, size=n)
    t = rng.uniform(0, np.pi, size=n)
    upper = np.c_[np.cos(t), np.sin(t)]                 # class 0: upper moon
    lower = np.c_[1 - np.cos(t), 0.5 - np.sin(t)]       # class 1: lower moon, shifted
    X = np.where(y[:, None] == 0, upper, lower)
    return X + noise * rng.standard_normal((n, 2)), y

rng = np.random.default_rng(0)
X_train, y_train = make_moons(60, rng)
X_val, y_val = make_moons(300, rng)
X_test, y_test = make_moons(300, rng)

def accuracy(net, X, y):
    return np.mean((net.forward(X) > 0.5) == y)

def train(lam, epochs=4000, lr=0.1, report_every=None):
    """Full-batch GD on the 60 training points. Records the validation loss every epoch."""
    net = MLP([2, 64, 64, 1], np.random.default_rng(0))
    val_losses = []
    for epoch in range(1, epochs + 1):
        net.step(X_train, y_train, lr, lam)
        val_losses.append(net.loss(X_val, y_val))       # pure log loss, no penalty
        if report_every and epoch % report_every == 0:
            print(f"epoch {epoch:4d}   train loss = {net.loss(X_train, y_train):.3f}   "
                  f"val loss = {val_losses[-1]:.3f}   train acc = {accuracy(net, X_train, y_train):.2f}")
    return net, val_losses

overfit_net, val_curve = train(lam=0.0, report_every=500)


# ---- block 7 ----
def early_stopping(val_loss, best_val_loss, counter, patience):
    """PS10-style: returns (stop?, new best_val_loss, new counter)."""
    if val_loss < best_val_loss:
        return False, val_loss, 0                 # improvement: reset the counter
    counter += 1
    return counter >= patience, best_val_loss, counter

def train_early_stopping(patience, lr=0.1, max_epochs=4000):
    net = MLP([2, 64, 64, 1], np.random.default_rng(0))
    best_val, counter, best_weights, best_epoch = np.inf, 0, None, 0
    for epoch in range(1, max_epochs + 1):
        net.step(X_train, y_train, lr)
        val = net.loss(X_val, y_val)
        if val < best_val:                       # remember the best model so far
            best_weights = ([W.copy() for W in net.W], [b.copy() for b in net.b])
            best_epoch = epoch
        stop, best_val, counter = early_stopping(val, best_val, counter, patience)
        if stop:
            break
    net.W, net.b = best_weights                  # roll back to the best checkpoint
    return net, epoch, best_epoch, best_val

for patience in [20, 200]:
    net, stopped, best_epoch, best_val = train_early_stopping(patience)
    print(f"patience {patience:3d}: stopped at epoch {stopped:4d}, best epoch {best_epoch:4d}, "
          f"val loss {best_val:.3f}, test acc {accuracy(net, X_test, y_test):.3f}")
print(f"no early stopping (4000 epochs): val loss {val_curve[-1]:.3f}, "
      f"test acc {accuracy(overfit_net, X_test, y_test):.3f}")


# ---- block 8 ----
print("lambda   train loss   val loss (end)   best val loss   train acc   test acc")
for lam in [0.0, 1e-3, 1e-2, 1e-1]:
    net, vals = train(lam)
    print(f"{lam:<7}  {net.loss(X_train, y_train):10.3f}   {vals[-1]:14.3f}   {min(vals):13.3f}"
          f"   {accuracy(net, X_train, y_train):9.2f}   {accuracy(net, X_test, y_test):8.3f}")


# ---- block 9 ----
def region_rows(net, cols=34, rows=13):
    xs = np.linspace(-1.6, 2.6, cols)
    ys = np.linspace(1.6, -1.1, rows)
    def shade(p):
        return "#" if p > 0.9 else (":" if p > 0.1 else " ")
    grid = [[shade(net.forward(np.array([[x, y]]))[0]) for x in xs] for y in ys]
    for (x, y), t in zip(X_train, y_train):
        c, r = int(round((x + 1.6) / 4.2 * (cols - 1))), int(round((1.6 - y) / 2.7 * (rows - 1)))
        if 0 <= c < cols and 0 <= r < rows:
            grid[r][c] = "x" if t == 1 else "o"
    return ["".join(row) for row in grid]

regular_net, _ = train(lam=1e-2)
print(f"{'lambda = 0 (overfit)':34s}   lambda = 0.01")
for left, right in zip(region_rows(overfit_net), region_rows(regular_net)):
    print(f"{left}   {right}")


# ---- block 10 ----
X4 = np.array([[1, 0, 0], [0, 1, 0], [1, 1, 0], [0, 0, 0]], dtype=float)   # recitation table
y4 = np.array([1, 1, 0, 0])
for seed in (0, 1):
    big = MLP([3, 10, 10, 10, 1], np.random.default_rng(seed))
    n_params = sum(W.size for W in big.W) + sum(b.size for b in big.b)
    for epoch in range(3000):
        big.step(X4, y4, lr=0.1)
    train_err = int(np.sum((big.forward(X4) > 0.5) != y4))
    unseen = np.array([[1, 0, 1], [0, 1, 1], [1, 1, 1], [0.5, 0.5, 0]])
    print(f"seed {seed}: {n_params} parameters, 4 training points, training errors = {train_err}, "
          f"train loss = {big.loss(X4, y4):.4f}")
    print(f"        P(y=1) on unseen inputs {unseen.tolist()}: {np.round(big.forward(unseen), 2)}")


# ---- block 11 ----
import math
# Lecture 23's log-loss example: (true class, predicted P(positive))
points = [(1, 0.1), (0, 0.0), (1, 0.8)]
for base, log in [("10", math.log10), ("e ", math.log)]:
    terms = [-log(p) if y == 1 else -log(1 - p) for y, p in points]
    print(f"log base {base}: per-point losses {[round(t + 0.0, 3) for t in terms]}  total = {sum(terms):.3f}")


# ---- block 12 ----
class Var:
    """A number that remembers how it was computed, so it can send gradients backward."""
    def __init__(self, value, parents=()):
        self.value, self.parents, self.grad = value, parents, 0.0   # parents: (Var, local derivative)

    def __add__(self, other):
        other = other if isinstance(other, Var) else Var(other)
        return Var(self.value + other.value, [(self, 1.0), (other, 1.0)])
    __radd__ = __add__

    def __mul__(self, other):
        other = other if isinstance(other, Var) else Var(other)
        return Var(self.value * other.value, [(self, other.value), (other, self.value)])
    __rmul__ = __mul__

    def __pow__(self, n):
        return Var(self.value ** n, [(self, n * self.value ** (n - 1))])

    def backward(self):
        """Reverse mode: visit nodes from the output back, pushing grad * local derivative to parents."""
        order, seen = [], set()
        def visit(v):
            if id(v) not in seen:
                seen.add(id(v))
                for parent, _ in v.parents:
                    visit(parent)
                order.append(v)
        visit(self)
        self.grad = 1.0
        for v in reversed(order):
            for parent, local in v.parents:
                parent.grad += v.grad * local

w1, w2, w3 = Var(2.0), Var(3.0), Var(2.0)
a = w1 ** 4
b_ = a * w2
c_ = 5 * w1
g = b_ + c_                                  # g = w1^4 * w2 + 5 * w1 ; w3 is never used
g.backward()
print(f"forward : a = {a.value}, b = {b_.value}, c = {c_.value}, g = {g.value}")
print(f"backward: dg/dw1 = {w1.grad}, dg/dw2 = {w2.grad}, dg/dw3 = {w3.grad}")
