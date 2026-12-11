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
