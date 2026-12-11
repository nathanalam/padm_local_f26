# Chapter 16 — Stacking Neurons: Neural Networks

Here is a puzzle that stopped a whole field in its tracks. You have four points on a table, at the corners of
a unit square. The corners $(0,1)$ and $(1,0)$ are labeled 1. The corners $(0,0)$ and $(1,1)$ are labeled 0.
This is the **exclusive or**, XOR: "one or the other, but not both". Now draw a single straight line that
puts both 1s on one side and both 0s on the other.

Go ahead, try it on a napkin. You can't. The 1s sit on one diagonal and the 0s on the other, and any line
that separates one pair cuts through the other. Every classifier we built in the last two chapters, the
perceptron and logistic regression alike, draws a straight line. So every one of them fails on a problem a
child could solve. When Minsky and Papert made this limitation famous in their 1969 book *Perceptrons*,
enthusiasm for neural networks cooled for years.

The way out turns out to be simple: if one layer of neurons can only draw a line, stack two. This chapter
builds such a network from scratch, in numpy, with nothing hidden. We write the forward pass, we derive the
backward pass (the famous **backpropagation**, which is just the chain rule done carefully), we check it,
we train it, and then we watch it overfit and learn the two standard cures.

## 16.1 Proof by exhaustion: no line works

Let me not just assert it. Let's try every line, or at least 15,625 of them: all weights $w_1, w_2$ and
biases $b$ on a grid from −3 to 3. For each, count how many of the four XOR points it gets right.

```python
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
```

```text
tried 15625 linear classifiers; best gets 3 of 4 XOR points right
```

Three out of four, never four. (The grid is just a demonstration; the real proof is two lines of algebra.
To get $(0,1)$ and $(1,0)$ positive you need $w_2 + b > 0$ and $w_1 + b > 0$; to get $(0,0)$ negative,
$b \le 0$. Adding the first two, $w_1 + w_2 + 2b > 0$, so $w_1 + w_2 + b > -b \ge 0$, and $(1,1)$ comes out
positive too. Contradiction.)

## 16.2 Two layers: change the representation, then draw the line

Here is the idea. Don't classify the raw inputs. First compute some *new features* from them, and then run a
linear classifier on the new features. If the new features are chosen well, the problem becomes linearly
separable.

Each new feature is itself a little perceptron-like unit: a weighted sum plus bias, followed by a
nonlinearity. The most common nonlinearity today is the **ReLU**, the rectified linear unit,
$\mathrm{ReLU}(z) = \max(0, z)$: pass positive numbers through, clamp negatives to zero. Let me build two
hidden units by hand:

$$h_1 = \mathrm{ReLU}(x_1 + x_2), \qquad h_2 = \mathrm{ReLU}(x_1 + x_2 - 1), \qquad
\text{output} = h_1 - 2h_2.$$

```python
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
```

```text
x = [0. 0.]  ->  hidden h = [0. 0.]  ->  output = +0   (target 0)
x = [0. 1.]  ->  hidden h = [1. 0.]  ->  output = +1   (target 1)
x = [1. 0.]  ->  hidden h = [1. 0.]  ->  output = +1   (target 1)
x = [1. 1.]  ->  hidden h = [2. 1.]  ->  output = +0   (target 0)
```

### What just happened

Look at the middle column. In the original space the four points were a hopeless checkerboard. In hidden
space they sit at $(0,0)$, $(1,0)$, $(1,0)$ and $(2,1)$. The two positive examples have landed *on top of
each other*, and the line $h_1 - 2h_2 = 0.5$ separates them from the rest. The hidden layer bent the space
so that a straight line works. That is the whole trick of neural networks: **learn a representation in which
the problem is linear.**

Why do we need the nonlinearity? Try removing the ReLU. Then $h = xW_1 + b_1$ is linear in $x$, and the
output $h\,w_2$ is linear in $h$, so the output is a linear function of $x$: $x(W_1 w_2) + b_1\cdot w_2$. A
stack of linear layers is just one linear layer in disguise, and we are back to failing on XOR. The
nonlinearity between layers is what makes depth worth anything.

The common choices: **ReLU**, $\max(0,z)$, cheap and the modern default for hidden layers; **sigmoid**,
$\sigma(z) = 1/(1+e^{-z})$, the logistic function from Chapter 15, used at the output when we want a
probability; and **tanh**, a sigmoid stretched to $(-1, 1)$. A network made of layers like this, each fully
connected to the next, is a **multi-layer perceptron** (MLP). A famous theorem (the universal approximation
theorem) says one hidden layer with enough units can approximate any continuous function on a bounded
region as closely as you like. It does not say how many units, or how to find the weights.

I found those weights by staring at the problem. For a real problem with thousands of inputs, nobody can do
that. We need the network to find its own weights. That means gradient descent, and that means we need the
gradient of the loss with respect to *every* weight in *every* layer.

## 16.3 A network you can read

Here is a complete MLP: any number of ReLU hidden layers, one sigmoid output unit for binary classification,
log loss, and an optional L2 penalty (more on that later). First, the forward pass.

For a batch of inputs $X$ (one row per example), layer $l$ computes

$$z^{(l)} = a^{(l-1)} W^{(l)} + b^{(l)}, \qquad a^{(l)} = \mathrm{ReLU}(z^{(l)}) \ \text{(hidden)}, \qquad
\hat y = \sigma(z^{(L)}) \ \text{(output)},$$

with $a^{(0)} = X$. Notice the output layer is *exactly logistic regression*, applied not to the raw
features but to the learned features $a^{(L-1)}$.

### Backpropagation: the chain rule, organized

Now the gradients. The loss depends on $W^{(1)}$ only through a long chain: $W^{(1)} \to z^{(1)} \to a^{(1)}
\to z^{(2)} \to \dots \to \hat y \to \text{Loss}$. The chain rule says to multiply the local derivatives along
the chain. Backpropagation is the observation that all the layers *share* the end of that chain, so we should
compute it once, starting at the loss and walking backward, reusing as we go.

Define $\delta^{(l)} = \partial\,\text{Loss}/\partial z^{(l)}$, "how much the loss would change if this
layer's pre-activations changed". Then:

1. **Start at the output.** For sigmoid plus log loss, the messy derivatives cancel and
   $\delta^{(L)} = \frac{1}{N}(\hat y - y)$. This is the same "prediction minus truth" we found for logistic
   regression in Chapter 15. That is no coincidence; the last layer *is* logistic regression.
2. **Weight gradients from deltas.** Since $z^{(l)} = a^{(l-1)}W^{(l)} + b^{(l)}$:
   $\frac{\partial\,\text{Loss}}{\partial W^{(l)}} = (a^{(l-1)})^\top \delta^{(l)}$ and
   $\frac{\partial\,\text{Loss}}{\partial b^{(l)}} = \sum_{\text{rows}} \delta^{(l)}$.
   The gradient for a weight is (what came in) times (the blame that came back).
3. **Pass the blame backward.** $\delta^{(l-1)} = \big(\delta^{(l)} (W^{(l)})^\top\big) \odot
   \mathrm{ReLU}'(z^{(l-1)})$, where $\mathrm{ReLU}'(z)$ is 1 if $z > 0$ and 0 otherwise, and $\odot$ means
   elementwise product. Blame flows back through the same weights it flowed forward through, and gets
   switched off at units that were inactive.

That's it. The forward pass computes and caches every $z$ and $a$. The backward pass walks the layers in
reverse, one matrix product per layer. Computing *all* the gradients costs about the same as one or two
forward passes, which is why we can train networks with billions of weights.

```python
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
```
### Trust, but verify: a gradient check

Backprop code is notorious for bugs that do not crash. A wrong sign or a missing transpose just makes training
quietly worse. So, as in Chapter 15, compare against central finite differences, weight by weight, on a
small random network with two hidden layers and the L2 term switched on.

```python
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
```

```text
checked 34 weights; largest |backprop - finite difference| = 3.4e-10
```

All 34 weight gradients agree with brute force to better than one part in a billion. Now we can trust the
machine.

## 16.4 Learning XOR

Let the network find its own XOR solution. Two inputs, one hidden layer of 8 ReLU units, one sigmoid output.
Full-batch gradient descent on the four points.

```python
net = MLP([2, 8, 1], np.random.default_rng(0))
for epoch in range(2001):
    if epoch % 500 == 0:
        print(f"epoch {epoch:4d}   loss = {net.loss(X_xor, y_xor):.4f}   "
              f"P(y=1) = {np.round(net.forward(X_xor), 3)}")
    net.step(X_xor, y_xor, lr=0.5)
```

```text
epoch    0   loss = 0.7002   P(y=1) = [0.5   0.505 0.533 0.549]
epoch  500   loss = 0.0076   P(y=1) = [0.012 0.997 0.997 0.012]
epoch 1000   loss = 0.0034   P(y=1) = [0.006 0.999 0.999 0.006]
epoch 1500   loss = 0.0021   P(y=1) = [0.004 0.999 0.999 0.004]
epoch 2000   loss = 0.0015   P(y=1) = [0.003 1.    1.    0.003]
```

### What just happened

At epoch 0, with random weights, the network says roughly the same thing for every corner, and the loss is
near $\log 2 \approx 0.69$, a coin flip. Within a few hundred steps it has found weights that put
probability near 1 on $(0,1)$ and $(1,0)$ and near 0 on the other two corners. The thing no line could
do, the network learned by gradient descent in a fraction of a second. It found *some* hidden
representation that makes XOR linear; probably not my hand-built one, but one that works just as well.

<div class="algo" markdown="1">
**Algorithm card — MLP training with backpropagation**

1. Initialize weights randomly (e.g. He: $\mathcal N(0, 2/\text{fan-in})$), biases 0.
2. Repeat for each (mini-)batch:
   1. **Forward:** $a^{(0)} = X$; $z^{(l)} = a^{(l-1)}W^{(l)} + b^{(l)}$; $a^{(l)} = g(z^{(l)})$; cache all.
   2. **Output error:** $\delta^{(L)} = \frac1N(\hat y - y)$ (sigmoid + log loss, or softmax + cross-entropy).
   3. **Backward**, $l = L, \dots, 1$: $\nabla_{W^{(l)}} = (a^{(l-1)})^\top\delta^{(l)} + \lambda W^{(l)}$, $\nabla_{b^{(l)}} = \sum \delta^{(l)}$, $\delta^{(l-1)} = (\delta^{(l)}W^{(l)\top}) \odot g'(z^{(l-1)})$.
   4. **Update:** $W \leftarrow W - \alpha \nabla_W$, $b \leftarrow b - \alpha\nabla_b$.
3. Track validation loss; keep the best weights; stop when it has not improved for `patience` epochs.

$$\mathrm{ReLU}(z) = \max(0,z), \qquad \sigma(z) = \frac{1}{1+e^{-z}}, \qquad \text{Loss} = \text{CE}(\hat y, y) + \frac{\lambda}{2}\sum_l \|W^{(l)}\|^2$$

*Cost:* backward pass $\approx$ forward pass, linear in the number of weights. *Objective:* non-convex (local minima, saddle points; initialization matters). *Without nonlinear activations:* collapses to a linear model.
</div>

## 16.5 Too good to be true: overfitting

A network with thousands of weights can memorize almost anything. That is its strength and its danger.
Let's make it misbehave on purpose. The dataset is "two moons", the same shape PS10 uses: two interleaved
crescents, with noise so they overlap a little. I give the network only **60 training points** (small data
is where overfitting bites hardest), but a big network: two hidden layers of 64 units, over 4,000 weights.
A separate **validation** set of 300 points is for watching and deciding; a **test** set of 300 is for the
final report only. Training, held-out, test: the same three piles as in Chapter 13.

```python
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
```

```text
epoch  500   train loss = 0.150   val loss = 0.261   train acc = 0.95
epoch 1000   train loss = 0.080   val loss = 0.248   train acc = 0.98
epoch 1500   train loss = 0.041   val loss = 0.281   train acc = 0.98
epoch 2000   train loss = 0.025   val loss = 0.321   train acc = 1.00
epoch 2500   train loss = 0.016   val loss = 0.360   train acc = 1.00
epoch 3000   train loss = 0.012   val loss = 0.395   train acc = 1.00
epoch 3500   train loss = 0.009   val loss = 0.425   train acc = 1.00
epoch 4000   train loss = 0.007   val loss = 0.450   train acc = 1.00
```

### What just happened

Read the two loss columns side by side. Training loss goes down, down, down, to 0.007: the network is
nearly certain about every training point and gets 100% of them right. Validation loss goes down for a while,
bottoms out around epoch 1000, and then climbs steadily to 0.45, worse than where it was at epoch 500. After
that point, every step of "learning" makes the model worse on data it hasn't seen. It is no longer learning
the moons; it is learning the noise in these particular 60 points, bending its boundary around individual
stray points and growing extremely confident about them.

This is the overtraining curve the perceptron chapter warned about, now in full color. Two classic cures.

### Cure 1: early stopping

If validation loss tells you when you started to overfit, just... stop there. Keep a copy of the weights with
the best validation loss so far. If validation loss has not improved for `patience` epochs in a row, quit
and roll back to the best copy. This is the `early_stopping` function you write in PS10:

```python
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
```

```text
patience  20: stopped at epoch  939, best epoch  919, val loss 0.246, test acc 0.877
patience 200: stopped at epoch 1119, best epoch  919, val loss 0.246, test acc 0.877
no early stopping (4000 epochs): val loss 0.450, test acc 0.893
```

The early-stopped model's validation loss, 0.246, is far better than the overtrained one's 0.450. Both
patience settings found the same best epoch, 919, because this validation curve is smooth: after its
minimum it climbs steadily. Patience 20 noticed after 20 epochs; patience 200 wasted 180 more epochs
being sure. With mini-batches, validation loss is much noisier and often rises for a few epochs before
falling again. Then patience is a real tradeoff, the one PS10 asks about. Too little patience and you quit
during a temporary bump, before the real minimum. More patience costs more epochs, but survives the
bumps. (Because we roll back to the best checkpoint, extra patience never makes the *returned* model worse
on validation; it only costs time.)

Now notice something I have to be honest about: test *accuracy*. The overtrained network scores 0.893, the
early-stopped one 0.877. With 300 test points, one standard error of an accuracy near 0.88 is about
$\sqrt{0.88\cdot 0.12/300}\approx 0.019$, so these are the same within noise. On this easy, low-dimensional
problem, overtraining did not wreck the *labels*. What it wrecked was the *confidence*: the overtrained
network is nearly certain about every point, including the ones it gets wrong, and log loss punishes
confident mistakes hard. That is the first thing to break, and on harder problems with more inputs and
fewer examples, accuracy follows. Loss is the more sensitive alarm, which is why we stop on validation
*loss*, and not on training loss, which just keeps falling and tells you nothing about overfitting.

### Cure 2: L2 weight regularization (weight decay)

Remember from Chapter 15 that the *length* of a weight vector is confidence. An overfit network uses huge
weights to make sharp, twisty, overconfident boundaries. So charge it rent for large weights. Add a penalty to
the loss:

$$\text{Loss}_\lambda(W) = \text{CE}(W) + \frac{\lambda}{2}\sum_l \|W^{(l)}\|^2.$$

Its gradient is just $\lambda W$, which our `backward` already adds. Each gradient step now includes
$-\alpha\lambda W$, a small pull of every weight toward zero, which is why PyTorch calls this
**weight decay**. Let's train the full 4,000 epochs with several values of $\lambda$ and *no* early stopping:

```python
print("lambda   train loss   val loss (end)   best val loss   train acc   test acc")
for lam in [0.0, 1e-3, 1e-2, 1e-1]:
    net, vals = train(lam)
    print(f"{lam:<7}  {net.loss(X_train, y_train):10.3f}   {vals[-1]:14.3f}   {min(vals):13.3f}"
          f"   {accuracy(net, X_train, y_train):9.2f}   {accuracy(net, X_test, y_test):8.3f}")
```

```text
lambda   train loss   val loss (end)   best val loss   train acc   test acc
0.0           0.007            0.450           0.246        1.00      0.893
0.001         0.018            0.337           0.236        1.00      0.893
0.01          0.125            0.208           0.208        0.95      0.887
0.1           0.375            0.369           0.322        0.90      0.833
```

### What just happened

Read the "val loss (end)" column. With $\lambda = 0$ we end at 0.45, badly overfit. A little decay,
$\lambda = 0.001$, helps some. At $\lambda = 0.01$ the end-of-training validation loss is 0.208, and it is
also the best value it ever reached: the curve never turned upward, so regularization alone did the job early
stopping did, and did it better than early stopping did here. Training loss is higher (0.125 instead of
0.007): the network is no longer allowed to memorize. Then at $\lambda = 0.1$ the penalty is so heavy the
network can barely bend; training loss and validation loss are both high, about 0.37. That is
**underfitting**, the mirror-image failure.

Same story as Laplace's $k$ in Chapter 13: a knob that trades "trust the data" against "stay simple", too
little overfits, too much underfits, and the right setting is chosen on **validation** data. (I printed test
accuracy in every row to show you, but in a real project you would choose $\lambda$ from the validation
columns alone and look at the test set once. And, as before, the test accuracies of the first three rows
are within noise of each other; the heavy-penalty row is genuinely worse.)

Let me draw what the two networks *believe*, side by side. `#` means the network is confident the point is
in the lower moon, class 1 ($P > 0.9$); blank means confident it is class 0 ($P < 0.1$); `:` means unsure
(anything in between). `o` and `x` are the 60 training points of class 0 and 1.

```python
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
```

```text
lambda = 0 (overfit)                 lambda = 0.01
                                                                 :::::#
         o    o                  :            o    o           ::::::##
        o    o  o   o         :###           o    o  o   o    :::::####
            o o     o      ::#####               o o     o  ::::::#####
      ooo         o      :########         ooo         o   :::::#######
       :x:::  o     o :#x#x##xx###         ::x:::::o    :o:::x:x##xx###
    oo ox######:    :::x##########       oo:ox::::::::::::::x##########
    ooo  ####x#xxxx :::#xx########       ooo:::::#x#xxxx::::#xx########
       o ###x##xx###ox:###########          o:::#x##xx##:ox############
         ######x#x##x##x###x######          ::::####x#x##x##x###x######
        :#####xx##x####x##x#######          ::::###xx##x####x##x#######
        :#############x#x#########          :::::##########x#x#########
        ##############x###########          :::::##########x###########
```

The two networks draw roughly the same boundary; the 0.5 line is in about the same place. But look at the
colons. The overfit network has almost none: a razor-thin band of doubt, and total certainty everywhere
else, including right next to training points of the other class. It has turned its huge weights into huge
confidence. The regularized network keeps a wide band of "I'm not sure" exactly where the two moons
overlap and the training data really are ambiguous. That is the honest answer, and it is why its
validation loss is so much better. Which one would you trust to say "90% sure" about the next point?

## 16.6 How the professionals do it

Everything above is what a modern deep-learning library does for you, and PS10's optional problem uses one,
PyTorch. In prose, because this book sticks to numpy:

- `nn.Linear(in, out)` is one of our $(W, b)$ pairs; `nn.ReLU()` is our `relu`. A model class chains them
  in a `forward` method, exactly like `MLP.forward`. PS10's `SimpleNN` is a 2 → 16 → 8 → 2 network.
- `nn.CrossEntropyLoss()` applies the softmax *inside* the loss. That is why the network's last layer has
  no activation in PS10: it outputs raw scores (logits), and the loss turns them into probabilities. With two
  output classes this is the same model as our single sigmoid output.
- The magic is **autograd**: PyTorch records every operation in the forward pass and, when you call
  `loss.backward()`, runs backpropagation automatically, filling in every parameter's gradient. Our
  hand-written `backward` is precisely what it automates, which is why it is worth having written once.
- `torch.optim.SGD(model.parameters(), lr=0.01, weight_decay=1e-3)` performs the update, and `weight_decay`
  is our $\lambda$. A `DataLoader` serves shuffled mini-batches, as in Chapter 15.

<div class="world" markdown="1">
**Out in the world**

- **Image recognition** — convolutional neural networks, MLPs with weight sharing across image positions, made a dramatic leap on the ImageNet benchmark with AlexNet in 2012 and now underlie photo search, medical image analysis and the perception stacks of driver-assistance systems.
- **Speech recognition** — the voice assistants on phones and smart speakers transcribe speech with deep networks trained by backpropagation on large amounts of recorded audio.
- **Large language models** — systems like GPT and Claude are very large neural networks (transformers) trained by gradient descent with a softmax cross-entropy loss over the next token: Chapter 15's multiclass logistic regression, sitting on top of many learned layers.
- **Robotics and control** — neural networks map camera images to grasp points or steering commands, and serve as learned value functions and policies in robot learning.
</div>

<div class="trap" markdown="1">
**Watch out (exam traps)**

- A single perceptron (any linear classifier) **cannot** represent XOR. One hidden layer with a nonlinearity can.
- Stacking linear layers without nonlinear activations gives a linear model, no matter the depth.
- Backpropagation is the chain rule applied layer by layer from the output backward; it computes gradients, gradient descent uses them. They are not the same thing.
- For sigmoid + log loss (or softmax + cross-entropy), the output error is $\hat y - y$.
- The neural-network loss is **non-convex**: gradient descent can end in different solutions from different initializations.
- Early stopping monitors **validation** loss, not training loss (training loss keeps decreasing). Longer patience lowers the risk of stopping too early during fluctuations.
- L2 regularization / weight decay penalizes large weights: reduces overfitting, raises training loss; too much underfits.
- More hidden layers/units increase capacity to capture non-linear patterns; they do *not* by themselves reduce overfitting.
- With `CrossEntropyLoss` in PyTorch, do not put a softmax on the output layer; the loss applies it.
</div>

## 16.7 Recitation and lecture workout

Three small things the exam can ask that the sections above do not pin down: what a big network does to a
tiny dataset, the lecture's log-loss arithmetic, and the lecture's hand-worked automatic differentiation.

### A big network on four points

Recitation 11 ends with the "secretly XOR" table from Chapter 15: $y=1$ for $(x_1,x_2,x_3) = (1,0,0)$ and
$(0,1,0)$, $y=0$ for $(1,1,0)$ and $(0,0,0)$. We train a network with **three hidden layers of 10 ReLU
units** and a sigmoid output on it. Which happens: zero training error? zero test error? overfitting?
underfitting? Let's train it twice, from two random initializations, and then ask both networks about
inputs they never saw.

```python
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
```

```text
seed 0: 271 parameters, 4 training points, training errors = 0, train loss = 0.0002
        P(y=1) on unseen inputs [[1.0, 0.0, 1.0], [0.0, 1.0, 1.0], [1.0, 1.0, 1.0], [0.5, 0.5, 0.0]]: [1.   1.   0.97 0.  ]
seed 1: 271 parameters, 4 training points, training errors = 0, train loss = 0.0002
        P(y=1) on unseen inputs [[1.0, 0.0, 1.0], [0.0, 1.0, 1.0], [1.0, 1.0, 1.0], [0.5, 0.5, 0.0]]: [0.5  0.1  0.98 0.51]
```

Both networks get every training point right, with a training loss of essentially zero. That answers the
first option: **yes, zero training error**. Logistic regression could not do this (Chapter 15), but the
hidden layers make XOR easy.

Now look at the unseen inputs. Every training point had $x_3 = 0$, so the data say *nothing* about what
$x_3 = 1$ should mean. The two networks, identical except for their random starting weights, give
completely different answers: for $(0,1,1)$ one says 1.0 and the other 0.1; for the midpoint
$(0.5, 0.5, 0)$ one says 0.0 and the other 0.51. When two equally well-trained models disagree that much,
neither one has learned something you should trust. With 271 parameters and 4 data points the network
can fit the training set in countless ways, and the data cannot tell them apart. That is **overfitting**,
the third option. **Zero test error** is not something you should expect, and **underfitting** is the
opposite of what happens. Official answer: zero training error and overfitting. Agreed.

### Lecture 23's log-loss example, and the base of the logarithm

The lecture scores three predictions: true class 1 with $p = 0.1$, true class 0 with $p = 0$, true class 1
with $p = 0.8$. It says the losses are $1 + 0 + 0.1 = 1.1$. Check:

```python
import math
# Lecture 23's log-loss example: (true class, predicted P(positive))
points = [(1, 0.1), (0, 0.0), (1, 0.8)]
for base, log in [("10", math.log10), ("e ", math.log)]:
    terms = [-log(p) if y == 1 else -log(1 - p) for y, p in points]
    print(f"log base {base}: per-point losses {[round(t + 0.0, 3) for t in terms]}  total = {sum(terms):.3f}")
```

```text
log base 10: per-point losses [1.0, 0.0, 0.097]  total = 1.097
log base e : per-point losses [2.303, 0.0, 0.223]  total = 2.526
```

The lecture's numbers only work in **base 10**: $-\log_{10}0.1 = 1$ and $-\log_{10}0.8 \approx 0.097$,
which it rounds to 0.1. In the natural log that PS10 and Chapter 15 use, the same three points cost
$2.303 + 0 + 0.223 = 2.526$. Don't panic if an exam number seems "off by 2.3": changing the base multiplies
every loss by the same constant ($\ln 10 \approx 2.303$), so it changes the scale of the loss and its
gradients (equivalently, the effective learning rate), but **not** which weights minimize it. The middle
point also shows the two halves of the formula: for a true 0 the loss is $-\log(1 - p)$, and $p = 0$ means
a confident, correct "no", which costs nothing.

### Automatic differentiation by hand

The lecture's autodiff example: $g(w_1, w_2, w_3) = w_1^4\,w_2 + 5w_1$ at $w = (2, 3, 2)$. Break it into
named pieces, $a = w_1^4$, $b = a\cdot w_2$, $c = 5w_1$, $g = b + c$, and run the chain rule backward through
them. Here is a tiny version of what PyTorch's autograd does: every number remembers which numbers it was
made from, and the local derivative with respect to each.

```python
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
```

```text
forward : a = 16.0, b = 48.0, c = 10.0, g = 58.0
backward: dg/dw1 = 101.0, dg/dw2 = 16.0, dg/dw3 = 0.0
```

The forward pass fills in the values on the lecture's diagram: $a = 16$, $b = 48$, $c = 10$, $g = 58$.
The backward pass starts with $\partial g/\partial g = 1$ and pushes it to the parents:

- $g = b + c$: $\partial g/\partial b = 1$, $\partial g/\partial c = 1$.
- $b = a\,w_2$: $\partial g/\partial a = 1\cdot w_2 = 3$, $\partial g/\partial w_2 = 1\cdot a = 16$.
- $a = w_1^4$: contributes $3\cdot 4w_1^3 = 3\cdot 32 = 96$ to $\partial g/\partial w_1$.
- $c = 5w_1$: contributes $1\cdot 5 = 5$ to $\partial g/\partial w_1$.

$w_1$ feeds into the graph along *two* paths, and its gradient is the **sum** over paths: $96 + 5 = 101$.
$w_3$ is never used, so its gradient is $0$. That is backpropagation in miniature: cache the forward values,
then one backward sweep in reverse order, multiplying local derivatives and adding where paths merge. Our
`MLP.backward` is the same idea with matrices.

<div class="algo" markdown="1">
**Algorithm card — reverse-mode autodiff (backprop on any expression)**

1. Forward: evaluate the expression node by node; store each value and each local derivative $\partial(\text{node})/\partial(\text{input})$.
2. Set $\bar g = \partial g/\partial g = 1$.
3. Visit nodes in reverse topological order: for each input $u$ of node $v$, $\bar u \mathrel{+}= \bar v\cdot\partial v/\partial u$.
4. Variables used on several paths sum their contributions; unused variables get 0.

$$g = w_1^4 w_2 + 5w_1:\quad \frac{\partial g}{\partial w_1} = 4w_1^3w_2 + 5 = 101,\quad \frac{\partial g}{\partial w_2} = w_1^4 = 16 \quad\text{at } (2,3)$$

*Cost:* one backward pass $\approx$ one forward pass, for *all* gradients at once. *Log loss in base 10 vs e:* same minimizer, scaled by $\ln 10$.
</div>

## 16.8 Closing the circle

Step back and look at what this course has built. We started with search, agents finding paths through a
known world. Then MDPs and reinforcement learning, agents acting under uncertainty, learning values like
$Q(s,a)$ from rewards. Then Bayes nets and HMMs, agents reasoning about what they cannot see. And now
learning: agents building their own models from data.

These pieces snap together. In Q-learning we kept a table with one entry per state-action pair. That is
fine for a grid world and impossible for a game of Atari Breakout, where the state is a screen of pixels.
Replace the table with a neural network that takes the state and outputs $Q(s,a)$, train it by gradient
descent toward the same temporal-difference target, $r + \gamma\max_{a'} Q(s',a')$, and you have
**deep reinforcement learning**: DeepMind's DQN learned dozens of Atari games from pixels this way.
AlphaGo combined a policy network and a value network with Monte Carlo tree search, which is search,
learning and decision-making in one system, and beat the world's best Go players.

And the large language models everyone uses today are trained in two acts. First, a giant neural network
learns to predict the next word, supervised learning with a softmax cross-entropy loss. Then it is
fine-tuned with reinforcement learning: humans compare pairs of answers, a neural network learns a reward
model from those preferences, and the language model is trained as a *policy* to maximize that learned
reward. That is RL from human feedback. A policy, a reward, an optimization loop: the vocabulary of the
middle of this course, running on the machinery of its end.

So the toolbox you are taking into the exam is the toolbox the field actually uses.

## The whole chapter on one napkin

- Linear classifiers cannot do XOR. A hidden layer with a nonlinearity can: it learns a new representation in which the classes are linearly separable.
- MLP: $z^{(l)} = a^{(l-1)}W^{(l)} + b^{(l)}$, $a^{(l)} = \mathrm{ReLU}(z^{(l)})$, output $\sigma$ or softmax. Without nonlinearities, depth is useless.
- The output layer is logistic regression on learned features; its error signal is $\hat y - y$.
- Backprop = chain rule, run backward: $\nabla W^{(l)} = a^{(l-1)\top}\delta^{(l)}$, $\delta^{(l-1)} = (\delta^{(l)}W^{(l)\top})\odot g'(z^{(l-1)})$. Check it with finite differences.
- Training = forward, backward, gradient step, repeat. The loss is non-convex.
- Big networks on small data overfit: training loss keeps falling while validation loss turns up.
- Early stopping: keep the best-validation weights, stop after `patience` epochs without improvement.
- L2 / weight decay: add $\frac{\lambda}{2}\|W\|^2$; too little overfits, too much underfits. Tune on validation.
- PyTorch automates backprop (autograd); `CrossEntropyLoss` includes the softmax; `weight_decay` is $\lambda$.
- Big network + tiny data: zero training error, but different random inits disagree on unseen inputs. That is overfitting.
- Autodiff: forward pass caches values, backward pass multiplies local derivatives and sums over paths ($g = w_1^4w_2 + 5w_1$ at $(2,3)$: $58$, $\partial_{w_1} = 101$, $\partial_{w_2} = 16$). Log loss in base 10 (lecture) vs base $e$ differs only by the factor $\ln 10$.
- Deep RL = RL with neural function approximators; LLMs are fine-tuned with RL from human feedback.
