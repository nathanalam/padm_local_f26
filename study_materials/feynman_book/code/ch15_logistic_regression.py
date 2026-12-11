"""Runnable code for ch15_logistic_regression of the PADM Feynman-style book.
All code blocks from the chapter, in order. Run: python ch15_logistic_regression.py"""
# ---- block 1 ----
import numpy as np

def sigmoid(z):
    """sigma(z) = 1 / (1 + e^-z). Clipping z keeps exp() from overflowing for huge |z|."""
    return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))

w = np.array([-3, 4, 2])
x = np.array([1, 2, 0])
z = w @ x                                    # the perceptron's activation
print(f"w.x = {z}   ->  perceptron says +1;  logistic says "
      f"P(+1) = {sigmoid(z):.4f}, P(-1) = {1 - sigmoid(z):.4f}")
print()
for z in [-6, -2, -1, 0, 1, 2, 6]:
    bar = "#" * int(round(40 * sigmoid(z)))
    print(f"z = {z:+d}   sigma(z) = {sigmoid(z):.4f}  {bar}")


# ---- block 2 ----
def softmax(z):
    """Exponentiate and normalize. Subtracting max(z) first avoids overflow and changes nothing."""
    z = np.asarray(z, dtype=float)
    e = np.exp(z - z.max())
    return e / e.sum()

W = np.array([[-3, 4, 2],
              [ 2, 2, 7],
              [ 0, -1, 0]])
scores = W @ x
print("scores  w_y . x  =", scores)
print("softmax probs    =", "  ".join(f"{p:.4f}" for p in softmax(scores)))

# Binary is a special case: two classes, the negative class's weight vector fixed at 0.
for z in [-2.0, 0.0, 3.0]:
    print(f"z = {z:+.1f}:  softmax([z, 0])[0] = {softmax([z, 0.0])[0]:.4f}   sigmoid(z) = {sigmoid(z):.4f}")


# ---- block 3 ----
X3 = np.array([[2, 1], [0, -2], [-1, -1]])
y3 = np.array([+1, +1, -1])

def log_likelihood(w, X, y):
    """Sum over examples of log P(y_i | x_i; w), labels in {-1, +1}: P = sigma(y * w.x)."""
    return np.sum(np.log(sigmoid(y * (X @ w))))

direction = np.array([2.0, -1.0])            # this w classifies all three points correctly
for c in [0, 0.5, 1, 2, 5, 20]:
    print(f"w = {c:>4} * [2, -1]   ll(w) = {log_likelihood(c * direction, X3, y3):.3g}")


# ---- block 4 ----
for alpha in [0.01, 0.1, 0.45, 0.9, 1.1]:
    w_ = 1.0
    path = []
    for step in range(8):
        w_ = w_ - alpha * (2 * w_)          # gradient of w^2 is 2w
        path.append(w_)
    print(f"alpha = {alpha:<5} w after each step: " + " ".join(f"{v:+.3f}" for v in path))


# ---- block 5 ----
def binary_cross_entropy(y_true, y_pred):
    eps = 1e-15                                       # keep log() away from 0
    y_pred = np.clip(y_pred, eps, 1 - eps)
    return -np.mean(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred))

def loss_gradient(X, y, y_pred):
    """d Loss / d w = (1/N) * sum_i (y_pred_i - y_i) x_i, written as one matrix product."""
    return X.T @ (y_pred - y) / len(y)

def make_data(n, rng, flip=0.1):
    """Two Gaussian clusters in 2-D, labels in {0,1}, a fraction `flip` of labels flipped."""
    y = rng.integers(0, 2, size=n)
    centers = np.array([[-1.0, -0.5], [1.0, 0.8]])
    X = centers[y] + 0.9 * rng.standard_normal((n, 2))
    y = np.where(rng.random(n) < flip, 1 - y, y)      # label noise: not separable
    return np.c_[X, np.ones(n)], y                    # append the bias column

rng = np.random.default_rng(42)
X, y = make_data(500, rng)
X_train, y_train, X_test, y_test = X[:400], y[:400], X[400:], y[400:]

def train_loss(w):
    return binary_cross_entropy(y_train, sigmoid(X_train @ w))

w_check = rng.standard_normal(3)                      # any random point will do
analytic = loss_gradient(X_train, y_train, sigmoid(X_train @ w_check))
h = 1e-5
numeric = np.array([(train_loss(w_check + h * e) - train_loss(w_check - h * e)) / (2 * h)
                    for e in np.eye(3)])
print("analytic gradient:", np.round(analytic, 6))
print("numeric  gradient:", np.round(numeric, 6))
print(f"max difference   : {np.max(np.abs(analytic - numeric)):.1e}")


# ---- block 6 ----
def batch_gradient_descent(X, y, w, alpha):
    """One epoch of batch GD: one step using the gradient over ALL training examples."""
    return w - alpha * loss_gradient(X, y, sigmoid(X @ w))

checkpoints = [1, 5, 20, 100]
print("alpha    loss after epoch " + "  ".join(f"{c:>6d}" for c in checkpoints))
for alpha in [0.001, 0.1, 1.0, 5.0, 50.0]:
    w = np.zeros(3)
    row = []
    for epoch in range(1, 101):
        w = batch_gradient_descent(X_train, y_train, w, alpha)
        if epoch in checkpoints:
            row.append(train_loss(w))
    print(f"{alpha:<8} {' ' * 16}" + "  ".join(f"{v:6.4f}" for v in row))


# ---- block 7 ----
def stochastic_gradient_descent(X, y, w, alpha, rng):
    """One epoch of SGD: shuffle, then one step per training example."""
    for i in rng.permutation(len(y)):
        xi, yi = X[i:i + 1], y[i:i + 1]
        w = w - alpha * loss_gradient(xi, yi, sigmoid(xi @ w))
    return w

def mini_batch_gradient_descent(X, y, w, alpha, rng, batch_size=32):
    """One epoch of mini-batch GD: shuffle, then one step per batch of `batch_size` examples."""
    order = rng.permutation(len(y))
    for start in range(0, len(y), batch_size):
        b = order[start:start + batch_size]
        w = w - alpha * loss_gradient(X[b], y[b], sigmoid(X[b] @ w))
    return w

methods = {
    "batch":      lambda w, a, r: batch_gradient_descent(X_train, y_train, w, a),
    "stochastic": lambda w, a, r: stochastic_gradient_descent(X_train, y_train, w, a, r),
    "mini-batch": lambda w, a, r: mini_batch_gradient_descent(X_train, y_train, w, a, r),
}
checkpoints = [1, 2, 5, 20]
print("method      alpha   loss after epoch   1      2      5     20")
for name, step in methods.items():
    for alpha in [0.001, 0.01, 0.1, 1.0]:
        r = np.random.default_rng(0)
        w = np.zeros(3)
        row = []
        for epoch in range(1, 21):
            w = step(w, alpha, r)
            if epoch in checkpoints:
                row.append(train_loss(w))
        print(f"{name:11s} {alpha:<6}  {' ' * 15}" + " ".join(f"{v:6.3f}" for v in row))


# ---- block 8 ----
w = np.zeros(3)
for epoch in range(20):
    w = mini_batch_gradient_descent(X_train, y_train, w, 0.5, np.random.default_rng(epoch))
pred = (sigmoid(X_test @ w) > 0.5).astype(int)
print("learned w (x1, x2, bias):", np.round(w, 3))
print(f"train loss = {train_loss(w):.4f},  test accuracy = {np.mean(pred == y_test):.2f}")


# ---- block 9 ----
def bowl(p):
    """A concave 'hill' with its top (value 0) at the origin; contours are ellipses, wider in x."""
    return -(0.5 * p[0] ** 2 + 2.0 * p[1] ** 2)

def bowl_grad(p):
    return np.array([-p[0], -4.0 * p[1]])

for alpha, tag in [(0.05, "small"), (0.4, "medium"), (0.55, "too big")]:
    p = np.array([4.0, 2.0])
    values, ys = [bowl(p)], [p[1]]
    for step in range(20):
        p = p + alpha * bowl_grad(p)                 # gradient ASCENT: step along +gradient
        values.append(bowl(p)); ys.append(p[1])
    flips = sum(np.sign(a) != np.sign(b) for a, b in zip(ys, ys[1:]))
    print(f"alpha={alpha:<5}({tag:7s}) f: " + " ".join(f"{values[i]:7.2f}" for i in (0, 1, 2, 5, 10, 20))
          + f"   y changed sign {flips:2d} times")

# A path that walks AROUND a contour (like figure B). Compare its direction with the gradient.
for t in np.linspace(0.3, 2.8, 4):
    p = np.array([4 * np.cos(t), 2 * np.sin(t)])          # a point on the contour f = -8
    tangent = np.array([-4 * np.sin(t), 2 * np.cos(t)])   # direction of travel along the contour
    g = bowl_grad(p)
    print(f"contour point ({p[0]:5.2f}, {p[1]:5.2f}): f = {bowl(p):.1f}, "
          f"cos(travel direction, gradient) = {abs(np.dot(tangent, g)) / (np.linalg.norm(tangent) * np.linalg.norm(g)):.2f}")


# ---- block 10 ----
def bumpy(x):
    """Many local maxima: a wiggle on top of a broad hump. Global max near x = 2.62."""
    return np.sin(3 * x) + 0.3 * x - 0.05 * x ** 2

def bumpy_grad(x):
    return 3 * np.cos(3 * x) + 0.3 - 0.1 * x

def climb(x, alpha=0.02, steps=500):
    for _ in range(steps):
        x = x + alpha * bumpy_grad(x)
    return x

rng_b = np.random.default_rng(0)
x_basic = climb(-4.0)
print(f"basic ascent from x=-4       : x = {x_basic:6.3f}, f = {bumpy(x_basic):.3f}")

x_best = x_basic                                       # perturb-and-restart, K = 20
for _ in range(20):
    x_try = climb(x_best + rng_b.normal(0, 1.5))
    if bumpy(x_try) > bumpy(x_best):
        x_best = x_try
print(f"perturb + re-climb, K=20     : x = {x_best:6.3f}, f = {bumpy(x_best):.3f}")

ends = [climb(x0) for x0 in rng_b.uniform(-5, 5, size=20)]   # N = 20 independent starts
x_multi = max(ends, key=bumpy)
print(f"20 random starts, keep best  : x = {x_multi:6.3f}, f = {bumpy(x_multi):.3f}")

x = -4.0                                               # random sign on the step: a random walk
for _ in range(500):
    x = x + rng_b.choice([-1, 1]) * 0.02 * bumpy_grad(x)
print(f"random-sign learning rate    : x = {x:6.3f}, f = {bumpy(x):.3f}")

x = -4.0                                               # learning rate grows every step
for t in range(500):
    x = x + 0.02 * (1 + t) * bumpy_grad(x)
print(f"linearly growing learning rate: x = {x:6.3f}, f = {bumpy(x):.3f}")


# ---- block 11 ----
rng_c = np.random.default_rng(1)
x1 = rng_c.uniform(0, 4, size=30)
y_reg = 1.5 + 0.8 * x1 + 0.3 * rng_c.standard_normal(30)          # true c = 1.5, b = 0.8

def sq_loss(c, b):
    return 0.5 * np.sum((c + b * x1 - y_reg) ** 2)

c, b = 0.0, 0.0
dL_db = np.sum((c + b * x1 - y_reg) * x1)                       # the recitation's formula
h = 1e-6
print(f"dLoss/db at (0,0): formula {dL_db:.4f}   finite difference "
      f"{(sq_loss(c, b + h) - sq_loss(c, b - h)) / (2 * h):.4f}")
alpha_r = 0.002
for it in range(5000):
    r = c + b * x1 - y_reg                                      # residuals
    c, b = c - alpha_r * np.sum(r), b - alpha_r * np.sum(r * x1)   # DESCENT: minus the gradient
b_ls, c_ls = np.polyfit(x1, y_reg, 1)                          # closed-form least squares
print(f"gradient descent: c = {c:.4f}, b = {b:.4f}    least squares: c = {c_ls:.4f}, b = {b_ls:.4f}")


# ---- block 12 ----
X_rec = np.array([[1, 0, 0, 1], [0, 1, 0, 1], [1, 1, 0, 1], [0, 0, 0, 1]], dtype=float)  # x1,x2,x3,bias
y_rec = np.array([1, 1, 0, 0])
w_rec = np.zeros(4)
for epoch in range(5000):
    w_rec = w_rec - 1.0 * loss_gradient(X_rec, y_rec, sigmoid(X_rec @ w_rec))
p_rec = sigmoid(X_rec @ w_rec)
print("weights:", np.round(w_rec, 4), "  P(y=1):", np.round(p_rec, 3),
      "  correct:", int(np.sum((p_rec > 0.5) == y_rec)), "of 4")
