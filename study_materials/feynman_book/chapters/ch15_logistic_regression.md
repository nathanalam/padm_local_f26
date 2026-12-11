# Chapter 15 — Confidence Instead of Votes: Logistic Regression and Optimization

The perceptron of the last chapter has a personality problem. It is completely certain about everything.
A message that lands a hair's breadth on the spam side of the wall and a message buried deep in spam
territory both get the same verdict, "+1", said in the same flat voice. For noisy, overlapping data that is
just dishonest. If you have seen a thousand messages like this one and 70% of them were spam, the right
answer is "70% spam", not "spam".

So here is the plan for this chapter. Keep the perceptron's machinery, the weights and the dot product,
but replace its hard "yes/no" with a soft "how sure". That gives **logistic regression**. Then we will hit
a wall: unlike Naive Bayes, the best weights cannot be found by counting, and there is no formula to
solve. We will have to *climb* to them. That climbing, **gradient descent**, is the single most important
algorithm in modern machine learning. Every neural network in the next chapter is trained with it.

## 15.1 From a step to a slope

The perceptron effectively says $P(y=+1) = 1$ if $w\cdot f > 0$ and $0$ otherwise: a step function. What
we want is something that is near 1 when $w\cdot f$ is very positive, near 0 when it is very negative, and
about one half when it is near zero, where we are honestly unsure. A smooth step. The classic choice is
the **sigmoid** (also called the logistic function):

$$\sigma(z) = \frac{1}{1 + e^{-z}}, \qquad P(y=+1 \mid x; w) = \sigma(w\cdot f(x)), \qquad
P(y=-1\mid x; w) = 1 - \sigma(w\cdot f(x)).$$

Let's evaluate it, including the example from the lecture: $w = [-3, 4, 2]$ and $x = [1, 2, 0]$.

```python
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
```

```text
w.x = 5   ->  perceptron says +1;  logistic says P(+1) = 0.9933, P(-1) = 0.0067

z = -6   sigma(z) = 0.0025  
z = -2   sigma(z) = 0.1192  #####
z = -1   sigma(z) = 0.2689  ###########
z = +0   sigma(z) = 0.5000  ####################
z = +1   sigma(z) = 0.7311  #############################
z = +2   sigma(z) = 0.8808  ###################################
z = +6   sigma(z) = 0.9975  ########################################
```

The activation is $-3 + 8 + 0 = 5$, so the perceptron says +1, and logistic regression says "+1 with
probability 0.9933". The table shows the shape: symmetric around $z=0$, where it is exactly one half,
and saturating toward 0 and 1 by about $|z| = 6$.

Here is a nice way to feel what the weights now mean. If you double every weight, $z$ doubles, and the
sigmoid gets steeper: the same wall, but more confident on both sides. In the limit $w\to\infty$ you get the
perceptron's step function back. So **the direction of $w$ sets where the wall is; the length of $w$ sets how
sure we are.** Hold on to that; it explains something strange in Section 15.3.

### More than two classes: softmax

The multiclass perceptron gave each class $y$ a score $z_y = w_y\cdot f(x)$ and picked the biggest.
To turn a list of scores into probabilities, exponentiate (making everything positive) and normalize
(making it sum to one). That is the **softmax**:

$$P(y\mid x; w) = \frac{e^{w_y\cdot f(x)}}{\sum_{y'} e^{w_{y'}\cdot f(x)}}.$$

The lecture's example: $w_1 = [-3, 4, 2]$, $w_2 = [2, 2, 7]$, $w_3 = [0, -1, 0]$, same $x$.

```python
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
```

```text
scores  w_y . x  = [ 5  6 -2]
softmax probs    = 0.2689  0.7309  0.0002
z = -2.0:  softmax([z, 0])[0] = 0.1192   sigmoid(z) = 0.1192
z = +0.0:  softmax([z, 0])[0] = 0.5000   sigmoid(z) = 0.5000
z = +3.0:  softmax([z, 0])[0] = 0.9526   sigmoid(z) = 0.9526
```

Scores 5, 6, −2. Class 2 wins, as it would for the perceptron, but now we know it is only 73% sure, with
27% on class 1 and almost nothing on class 3. (The slide rounds these to .2689 / .7310 / .0002; the exact
middle value is 0.73088, so to four places it is 0.7309. Do not let a rounding difference shake you on an
exam.)

The last three lines show something worth remembering: a two-class softmax where the second class always
scores 0 is *exactly* the sigmoid, because $\frac{e^z}{e^z + e^0} = \frac{1}{1 + e^{-z}}$. Sigmoid is not a
separate idea; it is binary softmax.

## 15.2 Which weights? Maximum likelihood, again

In Chapter 13 we found parameters by choosing the ones that make the training data most probable. Same
principle here. The model now hands us a probability for each training label, so the **likelihood** of all
the training labels is the product, and its log is a sum:

$$ll(w) = \sum_{i} \log P\big(y^{(i)} \mid x^{(i)}; w\big).$$

We want $w^* = \arg\max_w ll(w)$. That is all logistic regression is: a linear score, a sigmoid (or softmax),
and maximum likelihood. Let's compute it for the lecture's three-point example: $[2,1]$ is +1,
$[0,-2]$ is +1, $[-1,-1]$ is −1. For $\pm 1$ labels there is a tidy shortcut,
$P(y\mid x; w) = \sigma(y\, w\cdot f)$, since $1 - \sigma(z) = \sigma(-z)$.

```python
X3 = np.array([[2, 1], [0, -2], [-1, -1]])
y3 = np.array([+1, +1, -1])

def log_likelihood(w, X, y):
    """Sum over examples of log P(y_i | x_i; w), labels in {-1, +1}: P = sigma(y * w.x)."""
    return np.sum(np.log(sigmoid(y * (X @ w))))

direction = np.array([2.0, -1.0])            # this w classifies all three points correctly
for c in [0, 0.5, 1, 2, 5, 20]:
    print(f"w = {c:>4} * [2, -1]   ll(w) = {log_likelihood(c * direction, X3, y3):.3g}")
```

```text
w =    0 * [2, -1]   ll(w) = -2.08
w =  0.5 * [2, -1]   ll(w) = -0.989
w =    1 * [2, -1]   ll(w) = -0.489
w =    2 * [2, -1]   ll(w) = -0.148
w =    5 * [2, -1]   ll(w) = -0.00676
w =   20 * [2, -1]   ll(w) = -2.06e-09
```

### What just happened

At $w=0$ every probability is one half, and $ll = 3\log\frac12 = -2.079$. Pointing $w$ in the direction
$[2,-1]$, which puts all three points on the correct side, improves things. And then... it just keeps
improving. Double the length, better. Times 20, $ll$ is $-2\times 10^{-9}$, practically zero, the largest
a log-probability can be. There is no maximum at any finite $w$.

That is the length-equals-confidence idea biting. If the training data are perfectly separable, maximum
likelihood wants to be *infinitely* confident and pushes $|w|\to\infty$. Logistic regression then
degenerates back into the over-certain perceptron. In practice we stop early or add a penalty on $|w|^2$
(regularization). Both cures come back in Chapter 16. On non-separable data, like the noisy data we will
train on below, this does not happen: some points are always on the wrong side, and overconfidence costs
likelihood.

### Log loss: the same thing, upside down

Optimization people prefer to *minimize*. So flip the sign and average. With labels coded as $y\in\{0,1\}$
(as in PS10) and $\hat y_i = \sigma(w\cdot x_i)$, the negative log-likelihood per example is the
**binary cross-entropy**, or **log loss**:

$$\text{Loss}(w) = -\frac{1}{N}\sum_{i=1}^{N} \Big[y_i\log\hat y_i + (1 - y_i)\log(1 - \hat y_i)\Big].$$

If the truth is 1 and you said $\hat y = 0.99$, you pay $-\log 0.99 \approx 0.01$. If you said $0.01$,
you pay $-\log 0.01 \approx 4.6$. Confident and wrong is punished hard. Maximizing $ll$ and minimizing
this loss are exactly the same problem.

Can we set the derivative to zero and solve, like we did for the bean jar? Try it: you get equations with
$w$ trapped inside sigmoids, and there is no closed form. Naive Bayes learned by counting; logistic
regression must learn by **iterative numerical optimization**.

## 15.3 Gradient descent: walking downhill in the fog

Imagine you are on a hillside in thick fog and want to reach the valley floor. You cannot see the valley.
But you can feel the slope under your feet. So: take a step in the steepest downhill direction, feel again,
step again. That is gradient descent.

The **gradient** $\nabla_w \text{Loss}$ is the vector of partial derivatives, one per weight. It points in
the direction of steepest *increase*. So we step the other way:

$$w \leftarrow w - \alpha\,\nabla_w \text{Loss}(w).$$

(Maximizing $ll$ with $w \leftarrow w + \alpha\nabla_w ll$ is called **gradient ascent**; it is the same
algorithm with the sign flipped. The lecture writes it as ascent, PS10 as descent.) The number $\alpha$ is the
**learning rate**, the step length. Before touching logistic regression, let's see what $\alpha$ does on the
simplest possible hill, $L(w) = w^2$, whose gradient is $2w$ and whose bottom is at $w=0$:

```python
for alpha in [0.01, 0.1, 0.45, 0.9, 1.1]:
    w_ = 1.0
    path = []
    for step in range(8):
        w_ = w_ - alpha * (2 * w_)          # gradient of w^2 is 2w
        path.append(w_)
    print(f"alpha = {alpha:<5} w after each step: " + " ".join(f"{v:+.3f}" for v in path))
```

```text
alpha = 0.01  w after each step: +0.980 +0.960 +0.941 +0.922 +0.904 +0.886 +0.868 +0.851
alpha = 0.1   w after each step: +0.800 +0.640 +0.512 +0.410 +0.328 +0.262 +0.210 +0.168
alpha = 0.45  w after each step: +0.100 +0.010 +0.001 +0.000 +0.000 +0.000 +0.000 +0.000
alpha = 0.9   w after each step: -0.800 +0.640 -0.512 +0.410 -0.328 +0.262 -0.210 +0.168
alpha = 1.1   w after each step: -1.200 +1.440 -1.728 +2.074 -2.488 +2.986 -3.583 +4.300
```

### What just happened

Each step multiplies $w$ by $(1 - 2\alpha)$. Read the five personalities:

- $\alpha = 0.01$: creeps. After 8 steps it has barely moved. Too small: correct but slow.
- $\alpha = 0.1$: steady progress toward 0.
- $\alpha = 0.45$: lands almost on the bottom in two steps.
- $\alpha = 0.9$: overshoots, lands on the far side of the valley, overshoots back. It zig-zags, and still
  converges, because each overshoot is smaller than the last.
- $\alpha = 1.1$: overshoots so far it ends higher up the other wall than it started. Each bounce is bigger.
  **Divergence.** The weights fly off to infinity.

Real loss surfaces have many dimensions and different curvature in each, but the lesson carries over
exactly: there is a range of good learning rates, too small wastes time, too large oscillates or explodes.
The lecture's crude rule of thumb is to pick $\alpha$ so each update changes $w$ by about 0.1-1%, and
then try several values.

### The gradient of the log loss

Now the real thing. The derivative works out beautifully. Using $\sigma'(z) = \sigma(z)(1-\sigma(z))$, the
gradient of the log loss is

$$\nabla_w \text{Loss} = \frac{1}{N}\sum_{i=1}^N (\hat y_i - y_i)\, x_i.$$

Look at that. Each example pushes on $w$ in proportion to its *error*, $\hat y_i - y_i$. A point you already
predict with $\hat y = 0.99$ when $y = 1$ barely pushes. A point you get badly wrong pushes hard. Compare the
perceptron, which pushes with full force on every mistake and not at all otherwise. Logistic regression is a
perceptron that updates on *every* example, with a strength equal to how wrong it was.

A formula like that is easy to get wrong by a sign or a factor. So the professionals always check a gradient
against a brute-force **finite difference**: wiggle each weight by a tiny $h$ both ways and see how the loss
changes,

$$\frac{\partial L}{\partial w_j} \approx \frac{L(w + h e_j) - L(w - h e_j)}{2h}.$$

Here are the three PS10 functions, a noisy two-cluster dataset like the one in the problem set (500 points,
two features, about 10% of labels flipped, a column of ones appended for the bias, an 80/20 split), and the
check.

```python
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
```

```text
analytic gradient: [-0.766607 -0.426349 -0.099855]
numeric  gradient: [-0.766607 -0.426349 -0.099855]
max difference   : 1.4e-11
```

Agreement to about eleven decimal places. The formula is right. (If you ever get agreement to only one or
two places, you have a bug, almost always a missing factor or a transposed matrix.)

### Batch gradient descent and the learning rate

Now train. **Batch gradient descent** computes the gradient over all $N$ training points and takes one step
per epoch. Starting from $w=0$ (where the loss is $\log 2 \approx 0.693$, a coin flip), we try five learning
rates and print the training loss along the way.

```python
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
```

```text
alpha    loss after epoch      1       5      20     100
0.001                    0.6929  0.6921  0.6889  0.6726
0.1                      0.6721  0.6069  0.5003  0.4410
1.0                      0.5307  0.4483  0.4388  0.4388
5.0                      0.4862  0.4388  0.4388  0.4388
50.0                     3.0228  0.5961  0.6247  4.1403
```

### What just happened

The same five personalities as the toy hill. At $\alpha = 0.001$ the loss has hardly left 0.693 after 100
epochs. At 0.1 it is getting there. At 1.0 and 5.0 it settles at 0.4388, which is the minimum: notice both
reach the *same* number, because the log loss of logistic regression is **convex**, a single bowl with one
bottom, so every good run ends in the same place. At $\alpha=50$ the steps are so big that the loss bounces
around wildly (3.02, 0.60, 0.62, then 4.14) and never settles. Convexity guarantees one valley; it does not
guarantee you will walk into it gracefully.

### Stochastic and mini-batch

Batch GD looks at all 400 points to take one step. That is precise but slow, and with millions of examples
it is hopeless. The other extreme, **stochastic gradient descent** (SGD), shuffles the data and steps after
*each single example*, using that one example's gradient as a noisy estimate of the true one. That is $N$
cheap, noisy steps per epoch. In between, **mini-batch** gradient descent steps on batches of $J$ examples
(here $J=32$): $N/J$ steps per epoch, less noise, and each batch is a matrix product that a GPU eats in one
gulp. These are the three PS10 functions:

```python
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
```

```text
method      alpha   loss after epoch   1      2      5     20
batch       0.001                   0.693  0.693  0.692  0.689
batch       0.01                    0.691  0.689  0.683  0.654
batch       0.1                     0.672  0.653  0.607  0.500
batch       1.0                     0.531  0.483  0.448  0.439
stochastic  0.001                   0.622  0.575  0.502  0.443
stochastic  0.01                    0.460  0.444  0.439  0.439
stochastic  0.1                     0.446  0.442  0.443  0.440
stochastic  1.0                     0.590  0.467  0.530  0.484
mini-batch  0.001                   0.690  0.688  0.680  0.644
mini-batch  0.01                    0.667  0.644  0.591  0.484
mini-batch  0.1                     0.532  0.484  0.447  0.439
mini-batch  1.0                     0.439  0.441  0.440  0.440
```

### What just happened

Compare at the *same* learning rate and the *same* number of epochs. At $\alpha=0.01$, batch GD is still at
0.654 after 20 epochs, mini-batch has reached 0.484, and SGD hit 0.46 after a *single* epoch. Of course: in
one epoch SGD took 400 steps, mini-batch took 13, batch took 1. Per pass over the data, the stochastic
methods make far more progress.

But look at SGD with $\alpha=1$: 0.59, 0.467, 0.53, 0.484. It is jumping around above the minimum (0.439),
because each step listens to only one, possibly mislabeled, example. Batch GD is the most tolerant of a large
learning rate (here $\alpha=1$ is great for it), SGD wants the smallest one, and mini-batch sits in between and
gets to the minimum quickly at $\alpha = 0.1$ to $1$. That is exactly the pattern PS10's learning-rate
question asks you to notice. The lecture adds one more point: SGD's noise can help it bounce out of bad
local minima. Logistic regression is convex and has none, but neural networks are full of them.

Finally, does all this produce a good classifier?

```python
w = np.zeros(3)
for epoch in range(20):
    w = mini_batch_gradient_descent(X_train, y_train, w, 0.5, np.random.default_rng(epoch))
pred = (sigmoid(X_test @ w) > 0.5).astype(int)
print("learned w (x1, x2, bias):", np.round(w, 3))
print(f"train loss = {train_loss(w):.4f},  test accuracy = {np.mean(pred == y_test):.2f}")
```

```text
learned w (x1, x2, bias): [ 1.148  0.731 -0.063]
train loss = 0.4389,  test accuracy = 0.82
```

About 82% on held-out points. Since roughly 10% of labels were flipped at random and the clusters overlap a
bit, no linear classifier can do much better. And this time we get more than labels: for any new point, the
model gives a probability.

<div class="algo" markdown="1">
**Algorithm card — Logistic regression by gradient descent**

1. Features $x$ with a bias 1 appended; labels $y\in\{0,1\}$; $w\leftarrow 0$.
2. For each epoch: shuffle; for each batch $B$ (all data = batch GD, size 1 = SGD, size $J$ = mini-batch):
   1. $\hat y_i = \sigma(w\cdot x_i)$ for $i\in B$.
   2. $w \leftarrow w - \alpha\,\frac{1}{|B|}\sum_{i\in B}(\hat y_i - y_i)\,x_i$.
3. Predict $+1$ if $\sigma(w\cdot x) > 0.5$ (i.e. $w\cdot x > 0$).

$$\sigma(z) = \frac{1}{1+e^{-z}}, \qquad P(y\mid x;w) = \frac{e^{w_y\cdot f(x)}}{\sum_{y'} e^{w_{y'}\cdot f(x)}}$$

$$\text{Loss} = -\frac1N\sum_i\big[y_i\log\hat y_i + (1-y_i)\log(1-\hat y_i)\big], \qquad \nabla_w\text{Loss} = \frac1N\sum_i(\hat y_i - y_i)\,x_i$$

$$w \leftarrow w - \alpha\nabla_w \text{Loss} \quad\Longleftrightarrow\quad w \leftarrow w + \alpha\nabla_w\, ll$$

*Objective:* convex, single global optimum (finite only if data are not separable). *Batch:* 1 exact step/epoch, smooth. *SGD:* $N$ noisy steps/epoch. *Mini-batch:* $N/J$ steps/epoch. *Learning rate:* too small = slow, too large = oscillation/divergence. *Decision boundary:* linear, same as the perceptron.
</div>

## 15.4 Naive Bayes versus logistic regression

We now have two probabilistic classifiers. They are cousins, not twins:

- **Naive Bayes** models the *joint* $P(Y, F_1, \dots, F_n)$: how the label generates the features. To
  classify you run Bayes-net inference. Parameters are probability tables; learning is counting, in closed
  form. Features are discrete.
- **Logistic regression** models only the *conditional* $P(y\mid f; w)$: it never tries to explain the
  features, only to predict the label from them. Parameters are a weight vector; learning is iterative
  optimization. Features can be discrete or continuous.

Both use maximum likelihood. Naive Bayes just happens to land on a problem where setting the derivative to
zero can be solved by hand. In the ML literature these are called *generative* and *discriminative* models.

<div class="world" markdown="1">
**Out in the world**

- **Credit scoring** — logistic regression is the classic workhorse for estimating the probability that a borrower defaults; regulators and lenders like it because each weight is directly interpretable as a change in log-odds.
- **Medical risk scores** — many clinical risk calculators are logistic regression models: a weighted sum of risk factors pushed through a sigmoid to give a probability of an outcome.
- **Ad click-through prediction** — large ad systems have long used logistic regression trained by stochastic gradient methods on enormous streams of impressions, because it is fast, calibrated and easy to update online.
- **The last layer of every classifier network** — image and language models end in a linear layer followed by a softmax, trained with cross-entropy loss. That final layer *is* multiclass logistic regression on learned features (Chapter 16).
</div>

<div class="trap" markdown="1">
**Watch out (exam traps)**

- $\sigma(0) = 0.5$; $1 - \sigma(z) = \sigma(-z)$; $\sigma'(z) = \sigma(z)(1-\sigma(z))$.
- Softmax with two classes and one weight vector fixed at 0 is exactly the sigmoid.
- The decision boundary of logistic regression is still **linear** ($w\cdot x = 0$). It adds confidence, not curvature.
- Logistic regression has **no closed-form** solution; it is solved by gradient methods. Naive Bayes is solved by counting.
- Maximizing log-likelihood = minimizing negative log-likelihood = minimizing cross-entropy/log loss. Gradient ascent on one = gradient descent on the other.
- On **separable** data the MLE does not exist at a finite $w$: $|w|$ grows without bound. Regularization or early stopping fixes this.
- Batch GD: one step per epoch. SGD: $N$ steps per epoch. Mini-batch: $N/J$ steps per epoch.
- Too large a learning rate can oscillate or diverge even on a convex problem.
- The gradient is perpendicular to the contour lines. A path that runs *along* a contour cannot be gradient ascent or descent.
- Gradient *descent* on a loss subtracts the gradient: for squared loss, $b \leftarrow b - \alpha\sum_i(c + bx_i - y_i)x_i$.
- With many local optima, random restarts (or perturb-and-reclimb) help; random step signs and growing learning rates do not.
</div>

## 15.5 Recitation workout: reading gradient paths

Recitation 11 asks a handful of optimization questions that you answer by *looking*, not by computing. Let's
compute anyway, because then the looking becomes obvious.

### Which pictures could be gradient ascent, and with what step size?

The recitation shows four contour plots of the same function. The contour labels read 0 at the center and
$-4, -8, \dots, -16$ going outward, so the function is a hill with its top in the middle, and gradient
*ascent* should climb toward the center. Path A creeps in along a smooth curve, path C zig-zags in, path D
leaps back and forth with growing jumps, and path B goes *around* the hill along a contour. Which could be
gradient ascent? Here is a hill of the same shape, three learning rates, and a walk around a contour:

```python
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
```

```text
alpha=0.05 (small  ) f:  -16.00  -12.34   -9.79   -5.65   -2.96   -1.03   y changed sign  0 times
alpha=0.4  (medium ) f:  -16.00   -5.76   -2.07   -0.10   -0.00   -0.00   y changed sign 20 times
alpha=0.55 (too big) f:  -16.00  -13.14  -16.92  -49.54 -306.70 -11758.17   y changed sign 20 times
contour point ( 3.82,  0.59): f = -8.0, cos(travel direction, gradient) = 0.00
contour point ( 1.69,  1.81): f = -8.0, cos(travel direction, gradient) = 0.00
contour point (-1.54,  1.85): f = -8.0, cos(travel direction, gradient) = 0.00
contour point (-3.77,  0.67): f = -8.0, cos(travel direction, gradient) = 0.00
```

The three learning rates reproduce three of the pictures. With $\alpha = 0.05$ every step goes uphill,
gently, and $y$ never changes sign: a smooth curve into the top, **path A**. With $\alpha = 0.4$ the
steep direction ($y$, where the curvature is 4) overshoots on every step, so $y$ flips sign every time, but the
overshoots shrink: a zig-zag that still converges, **path C**. With $\alpha = 0.55$ the overshoot in $y$
is bigger than the distance to the top ($|1 - 4\alpha| = 1.2 > 1$): the zig-zag grows and $f$ plummets,
**path D**. So the learning rates rank **D > C > A**, exactly the official answer. (D's path is still
"gradient ascent with a learning rate"; it is just a learning rate that diverges. That is why D counts as a
valid picture.)

Path B is the impostor. Along a contour, $f$ never changes (it stays at $-8$), and the direction of
travel is *perpendicular* to the gradient: the cosine is exactly 0. The gradient always points straight
across the contour lines, uphill; a step of gradient ascent can never slide along one. So: **A, C, D yes;
B no.**

One correction to the official write-up: it says the valid paths move "outward from the center (the
minimum of this convex bowl)". Read the contour labels: the center is 0 and the outer rings are $-16$, so
the center is the **maximum** of a concave hill, and the valid paths move *inward*, toward it. The answer
(A, C, D) is right; the description of the direction is backwards.

### Many local maxima: what actually helps?

Plain gradient ascent climbs the nearest hill and stops on top of it. If the landscape has many hills,
which tricks find a higher one? The recitation offers four: perturb-and-restart, many random starts,
flipping the sign of the step at random, and a learning rate that grows every step.

```python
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
```

```text
basic ascent from x=-4       : x = -3.591, f = -0.747
perturb + re-climb, K=20     : x =  2.622, f = 1.443
20 random starts, keep best  : x =  2.622, f = 1.443
random-sign learning rate    : x = -3.591, f = -0.747
linearly growing learning rate: x = 27.517, f = -28.840
```

Started at $x=-4$, plain ascent gets stuck on a local bump with $f = -0.75$. Kicking the solution
randomly and re-climbing, keeping the best of $K$ tries, finds the global maximum ($f = 1.44$ at
$x\approx 2.62$). So do 20 independent random starts. Both are **yes**. A random sign on the step turns
the method into half ascent, half descent: it just jitters around the same bump (here it ended at the same
point). A learning rate that grows linearly eventually takes absurd steps and flies off the hill entirely
($x = 27.5$, $f = -28.8$). Both are **no**. This is the same insight as random restarts in local search, in
continuous clothing.

### The gradient for linear regression

Regression question: predict $\hat y^{(i)} = c + b x_1^{(i)}$, with loss
$\frac12\sum_i(\hat y^{(i)} - y^{(i)})^2$. What is the gradient descent update for $b$? Chain rule: the
derivative of $\frac12 r^2$ is $r$, and $\partial\hat y/\partial b = x_1$. So

$$b \leftarrow b - \alpha\sum_{i=1}^N\big(c + b x_1^{(i)} - y^{(i)}\big)\,x_1^{(i)}.$$

Minus, because we are *descending* a loss. Check it and use it:

```python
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
```

```text
dLoss/db at (0,0): formula -224.9505   finite difference -224.9505
gradient descent: c = 1.4444, b = 0.8234    least squares: c = 1.4444, b = 0.8234
```

The formula matches the finite difference, and gradient descent lands on exactly the closed-form least
squares line. (Linear regression, unlike logistic regression, *does* have a closed form; we use gradient
descent here because the question asks about it, and because it is the same machine that trains everything
else.) The wrong options in the recitation are: a plus sign (that is ascent on a loss), forgetting the factor
$x_1^{(i)}$ (that is the gradient for $c$, not $b$), or dropping the prediction from the residual.

### Logistic regression on a table that is secretly XOR

The last dataset: $y = 1$ for $(x_1,x_2,x_3) = (1,0,0)$ and $(0,1,0)$, $y = 0$ for $(1,1,0)$ and
$(0,0,0)$. What shape is logistic regression's decision boundary? **Linear**, always: it is the set where
$w\cdot x = 0$. But look at the data: $x_3$ is always 0 (useless), and $y$ is the XOR of $x_1$ and $x_2$.
So the trap is that a linear boundary *cannot* classify these points.

```python
X_rec = np.array([[1, 0, 0, 1], [0, 1, 0, 1], [1, 1, 0, 1], [0, 0, 0, 1]], dtype=float)  # x1,x2,x3,bias
y_rec = np.array([1, 1, 0, 0])
w_rec = np.zeros(4)
for epoch in range(5000):
    w_rec = w_rec - 1.0 * loss_gradient(X_rec, y_rec, sigmoid(X_rec @ w_rec))
p_rec = sigmoid(X_rec @ w_rec)
print("weights:", np.round(w_rec, 4), "  P(y=1):", np.round(p_rec, 3),
      "  correct:", int(np.sum((p_rec > 0.5) == y_rec)), "of 4")
```

```text
weights: [0. 0. 0. 0.]   P(y=1): [0.5 0.5 0.5 0.5]   correct: 2 of 4
```

Not only does it fail, it gives up completely: by symmetry the gradient at $w=0$ is exactly zero, so the best
it can do is "50% for everyone", which gets 2 of 4 by the $>0.5$ rule. The recitation's follow-up, a neural
network with three hidden layers of 10 ReLU units on these four points, is solved in Chapter 16 (Section 16.7).

<div class="algo" markdown="1">
**Algorithm card — reading optimization pictures**

1. Gradient is perpendicular to the contours, pointing toward higher values. Ascent steps cross contours uphill; a path *along* a contour is never gradient ascent/descent.
2. Learning-rate signature: smooth curve = small; zig-zag that shrinks = medium (overshooting the steep direction); zig-zag that grows = too large (diverges when $|1 - \alpha\lambda_{\max}| > 1$ for curvature $\lambda_{\max}$).
3. Non-concave objective: gradient ascent finds a *local* max. Help: random restarts, perturb-and-reclimb, keep the best. No help: random step signs, ever-growing step size.
4. Squared loss $\frac12\sum(c + bx - y)^2$: $\partial/\partial b = \sum(c+bx-y)x$, $\partial/\partial c = \sum(c+bx-y)$; descent subtracts.
5. Logistic regression's boundary is linear in the features. XOR-shaped data needs new features or a hidden layer.
</div>

## The whole chapter on one napkin

- Logistic regression = linear score + sigmoid: $P(y=+1\mid x) = 1/(1+e^{-w\cdot f})$. Multiclass uses softmax.
- Direction of $w$ = where the boundary is; length of $w$ = how confident.
- Learn $w$ by maximum likelihood, equivalently by minimizing cross-entropy (log loss).
- No closed form, so optimize: $w \leftarrow w - \alpha\nabla\text{Loss}$, with $\nabla\text{Loss} = \frac1N\sum(\hat y - y)x$.
- Each example pushes in proportion to its error: a soft, always-on perceptron update.
- Check gradients with central finite differences.
- Learning rate: too small crawls, too large oscillates or diverges.
- Batch (exact, slow), stochastic (fast, noisy), mini-batch (the practical compromise).
- The loss is convex: one bottom. Separable data pushes $|w|$ to infinity.
- Reading pictures: steps cross contours at right angles; smooth = small $\alpha$, shrinking zig-zag = medium, growing zig-zag = divergent. Restarts beat local maxima.
