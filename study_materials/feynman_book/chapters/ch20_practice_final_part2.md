# Chapter 20 — Final Prep III: Practice Final, Problems 8–14

This is the second half of the official practice final (the 2024 practice final, with extra problems pulled from the Fall 2024 midterm and midterm practice set). The first half, problems 1–7, is the previous chapter. Here we take problems 8 through 14: two machine-learning problems, a Q-learning problem, a Bayes net design problem, an HMM, a Blackjack RL problem, and a d-separation workout.

The solutions document comes with a warning: it is "not carefully debugged." So I'm going to treat it the way you'd treat a friend's homework that you're copying from: with suspicion. Every number gets recomputed in Python. Every true/false claim that can be poked with a small experiment gets poked. Where I think the official answer is wrong, or right for the wrong reason, or right only under an assumption it doesn't state, I'll say so and show why.

Each section has the same shape. First the problem in my own words, with all the numbers you need. Then code that solves it and prints the answers. Then how you'd do it by hand in the exam with a pencil, an algorithm card to remember it by, the official answer, and a trap box: what goes wrong if they change the numbers on you.

## Problem 8 — Generating and classifying text

### The problem

Sentences are bags of words: a vector $X = (X_1, \ldots, X_p)$ of word counts. The label is $C = +1$ (positive-sounding) or $C=-1$ (negative). Ten one-point questions:

- (a) What does naive Bayes model explicitly: $P(C\mid X)$, $P(X\mid C)$, $P(C)$?
- (b) Which equation is the naive assumption?
- (c) What does logistic regression model directly?
- (d) Two training points, separable using the feature $X_1$. Which of naive Bayes, full Bayes classifier (no naive assumption), logistic regression, perceptron, big neural net get zero training error?
- (e) A big dataset not separable by any single variable but separable given $X_1 \cdot X_2$. Which methods get zero training error without adding features?
- (f) The true data is separable but one training label is flipped. True or false: logistic regression may output probabilities above 1; the perceptron may not converge.
- (g) A balanced dataset; we duplicate every positive example. What changes: logistic regression's $P(C{=}1\mid X)$, naive Bayes's $P(X{=}x\mid C{=}1)$, its $P(C{=}1)$, its $P(X)$?
- (h) Which distribution lets a fitted naive Bayes model *generate* positive text?
- (i) With infinite data, which models $P(X)$ better: the fully factored product or the chain rule?
- (j) What best helps generate words in the right order?

### Solving it in Python

Half of these are "who can fit what" questions, and you can just *try*. Here are tiny versions of every classifier in the question.

```python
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
```

```text
(d) training errors: naive Bayes=0  full Bayes=0  logistic reg=0  perceptron=0  neural net=0
(e) XOR-like errors: naive Bayes=200  full Bayes=0  logistic reg=200  perceptron=200  neural net=0
(e) AND-like errors: naive Bayes=0  full Bayes=0  logistic reg=0  perceptron=0  neural net=0
```

The XOR line is the one the question has in mind. Naive Bayes, logistic regression and the perceptron all draw a straight line (naive Bayes with binary features is a linear classifier in disguise: its log-odds is a sum of per-feature terms), and no straight line separates XOR. The lookup-table Bayes classifier and the neural net nail it. But look at the AND line. AND is also "not separable by any individual variable, but separable given $X_1\cdot X_2$" (with 0/1 features, $X_1 X_2$ *is* AND), and logistic regression and the perceptron get it perfectly, because $x_1 + x_2 > 1.5$ does the job. So the official answer to (e) silently assumes the data is XOR-like, not linearly separable in $(X_1, X_2)$ jointly. Read it that way in the exam; just know the wording doesn't strictly force it.

Now (f) and (g): a flipped label, and duplicated positives.

```python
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
```

```text
(f) perceptron mistakes in epoch 1000: 3
(f) logistic outputs range: [0.008, 0.953]
(g) LR P(C=1|x) before: [0.341 0.68 ]  after: [0.508 0.81 ]
(g) NB k=0: P(C=1) 0.500 -> 0.667;  P(x_i=1|C=1) [0.6933 0.42   0.5067] -> [0.6933 0.42   0.5067]
(g) NB k=1: P(C=1) 0.500 -> 0.667;  P(x_i=1|C=1) [0.6921 0.4205 0.5066] -> [0.6927 0.4203 0.5066]
(g) NB P(X=[0 0 0]) 0.1253 -> 0.1128
(g) NB P(X=[1 1 1]) 0.1102 -> 0.1226
```

### What the experiments say

- **(d)** Everybody gets zero training error on two separable points. (One subtle exception you'd only meet if you went looking: a *multinomial* naive Bayes can tie if the two sentences have proportional count vectors, like $(1,1)$ versus $(2,2)$. With word-presence features, as here, no problem.)
- **(e)** XOR: only the full Bayes table and the neural net. See the caveat above.
- **(f)** The perceptron is still making mistakes after 1000 passes. It never stops, because the training set (not the true data) is no longer separable. Logistic regression's outputs stay strictly inside $(0,1)$: it's a sigmoid, it can't do anything else.
- **(g)** Logistic regression's $P(C{=}1\mid x)$ goes up at every probe: duplication tells it positives are twice as common, and the bias absorbs that. Naive Bayes's prior goes from $0.5$ to $0.667$. Its class-conditional $P(x_i\mid C{=}1)$ with plain counting ($k=0$) is *exactly* unchanged, because doubling every positive count doubles the numerator and the denominator. The marginal $P(X{=}x)$ moves toward the positive class: up for some $x$, down for others, so "will be higher" is not a safe claim.

One more wrinkle in (g): with Laplace smoothing ($k=1$), $P(x_i\mid C{=}1)$ *does* change slightly, because $\frac{2n_x + 1}{2N + 2} \ne \frac{n_x + 1}{N + 2}$. The smoothing pseudo-count is diluted, so the estimates move a hair away from $1/2$. A distribution that changes at all must go up somewhere, so with smoothing "higher for some $x$" is technically true. The official answer (unchecked) is right for the maximum-likelihood estimate, which is clearly what they mean.

**(h)–(j)** don't need code. To generate positive text, sample from $P(X\mid C{=}+1)$: that's the generative half of naive Bayes. The chain rule $P(X_1)P(X_2\mid X_1)P(X_3\mid X_1,X_2)\cdots$ is not an assumption at all; it's an identity, so with infinite data it represents the true $P(X)$ exactly, while the full product assumes independence and is wrong whenever words co-occur. And no amount of smoothing or neural networks can recover word *order* from a bag of words: the order was thrown away by the representation, so you have to change the representation.

### By hand in the exam

Ask two questions of each model. Is it generative (models $P(X\mid C)$ and $P(C)$, so it can generate) or discriminative (models $P(C\mid X)$ only)? Is its decision boundary linear in the features (naive Bayes with binary features, logistic regression, perceptron) or arbitrary (full joint table, deep net)?

<div class="algo" markdown="1">
**Algorithm card — ML model taxonomy**

1. Naive Bayes: models $P(C)$ and $P(X\mid C) = \prod_i P(X_i\mid C)$. Predict $\arg\max_c P(c)\prod_i P(x_i\mid c)$. Generative.
2. Logistic regression: models $P(C{=}1\mid X) = \sigma(w^\top x)$ directly. Discriminative. Linear boundary, outputs in $(0,1)$.
3. Perceptron: $w \leftarrow w + y^* x$ on mistakes. Converges iff the *training* data is linearly separable.
4. Full Bayes classifier: one parameter per full feature vector, $2^p$ of them. Fits anything consistent, needs huge data.
5. Duplicating a class: priors shift; MLE class-conditionals unchanged; discriminative posteriors shift toward that class.

$$P(X) = \prod_i P(X_i \mid X_1,\ldots,X_{i-1}) \quad\text{(always true)} \qquad P(X\mid C) = \prod_i P(X_i\mid C) \quad\text{(the naive assumption)}$$
</div>

**Official answers.** (a) $P(X\mid C)$, $P(C)$. (b) $P(X\mid C) = \prod_i P(X_i\mid C)$. (c) $P(C\mid X)$. (d) all five. (e) full Bayes and neural net. (f) only "perceptron may not converge". (g) LR posterior higher; NB $P(C{=}1)$ higher. (h) $P(X\mid C)$. (i) the chain rule. (j) change the representation. All confirmed, with the (e) and (g) caveats above.

<div class="trap" markdown="1">
**Watch out (if they change the question)**

- "Separable given $X_1 \cdot X_2$" means XOR only if they say the data isn't linearly separable in all features jointly. AND is a product too, and it is linearly separable.
- If they *remove* a mislabeled point and the data becomes separable, the perceptron converges again. It's the training set that matters, not the "true" data.
- Duplicating *negatives* instead: everything flips sign. $P(C{=}1)$ drops to $1/3$, LR posteriors drop, MLE class-conditionals still don't move.
- "Naive Bayes is linear" holds for binary (or multinomial-count) features. With Gaussian features of unequal variances it gives a quadratic boundary.
</div>

## Problem 9 — Pac-ML

### The problem

Binary target $y \in \{0,1\}$.

- (a) One feature: $x_1 = 1,2,3$ with $y = 0,0,1$. Linearly separable? (b) Add $x_1 = 4,5,6$ with $y = 0,0,1$. Now?
- Then ten examples with three binary features:

| $y$ | 0 | 0 | 0 | 0 | 0 | 1 | 1 | 1 | 1 | 1 |
|---|---|---|---|---|---|---|---|---|---|---|
| $x_1$ | 1 | 0 | 0 | 0 | 0 | 1 | 0 | 0 | 1 | 1 |
| $x_2$ | 0 | 0 | 1 | 0 | 0 | 1 | 1 | 1 | 1 | 1 |
| $x_3$ | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 1 | 0 | 0 |

- (c) Which of these predict naive Bayes's label: $\arg\max_y \alpha\prod_i \hat P(y\mid x_i)$, $\arg\max_y \alpha\prod_i \hat P(x_i\mid y)$, $\arg\max_y \alpha\hat P(y)\prod_i\hat P(x_i\mid y)$, $\arg\max_y \hat P(y)\prod_i\hat P(x_i\mid y)$?
- (d) How many parameters does naive Bayes need? (e) Without any independence assumptions?
- (f) A test point arrives with a new feature $x_4$ never seen in training. True or false: with Laplace smoothing, using $x_4$ gives the same prediction as ignoring it.
- (g) Four computation graphs (dropping $x_3$): $\mathrm{ReLU}(w_0 + w_1x_1 + w_2x_2)$; $\sigma(w_0) + \sigma(w_1x_1) + \sigma(w_2x_2)$; $\sigma(w_0 + w_1x_1 + w_2x_2)$; $\mathrm{ReLU}(\sigma(w_0 + w_1x_1 + w_2x_2))$. Which can represent logistic regression?
- (h) Gradient descent on squared loss $\tfrac12(y - h_w(x))^2$ with $h_w = \sigma(w^\top x)$. Which update for $w_2$ is right?
- (i)–(j) "Albert's network" for approximate Q-learning on a grid: $D = (w_x x + b_x) + (w_y y + b_y)$, $E = \mathrm{ReLU}(D)$, $G = w_a a + b_a$, $F = E + G$, then $\mathrm{Loss}(F, q)$. (i) Which is true: sigmoid would train faster; enough data guarantees validation accuracy $\ge$ training; removing $b_x$ doesn't hurt expressivity; we need $\partial \mathrm{Loss}/\partial w_a$ to compute $\partial \mathrm{Loss}/\partial w_x$? (j) Which of four chain-rule expressions equal $\partial\mathrm{Loss}/\partial b_x$?

### Solving it in Python

```python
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
```

```text
(a) separable: True
(b) separable: False
P(y=1) = 0.5   P(x_i=1|y=0) = [0.2 0.2 0. ]   P(x_i=1|y=1) = [0.6 1.  0.4]
(d) naive Bayes parameters: 7   (e) full joint: 15
(c) x1x2x3 -> score(y=0), score(y=1) -> label
    (0, 0, 0)  0.3200  0.0000  -> 0
    (0, 0, 1)  0.0000  0.0000  -> tie (all zero)
    (0, 1, 0)  0.0800  0.1200  -> 1
    (0, 1, 1)  0.0000  0.0800  -> 1
    (1, 0, 0)  0.0800  0.0000  -> 0
    (1, 0, 1)  0.0000  0.0000  -> tie (all zero)
    (1, 1, 0)  0.0200  0.1800  -> 1
    (1, 1, 1)  0.0000  0.1200  -> 1
dropping the prior changes no prediction here: True
(f) P(x4=1|y) = [0.5, 0.5] -> ratio between classes: 1.0
    if x4 had been recorded (always 0): P(x4=1|y) = [0.1429 0.1429]
```

The training set is tiny enough that maximum likelihood estimates produce zeros: $\hat P(x_3{=}1\mid y{=}0) = 0$ and $\hat P(x_2{=}0\mid y{=}1)=0$. So any point with $x_3=1$ is forced to class 1 and any point with $x_2 = 0$ is forced to class 0, and $(0,0,1)$ gets zero under both classes. That's exactly the brittleness Laplace smoothing exists to fix. Not asked, but it's the first thing a grader would poke at if they extended the question.

Notice also that dropping the prior changes nothing *here*, because the data is balanced, $\hat P(y) = 1/2$. The option $\arg\max_y\alpha\prod_i\hat P(x_i\mid y)$ is still wrong as a formula. Don't let a balanced dataset trick you into ticking it.

For (f): if $x_4$ was never part of the training data at all, both classes get the same pseudo-count estimate $\frac{0+1}{0+2} = \frac12$, which cancels in the ratio. True. (If $x_4$ had been recorded but always 0, the estimate would be $\frac{1}{N_y+2}$, which differs between classes unless the class sizes are equal. Here they are, 5 and 5, so it still cancels. A variant with unbalanced classes would flip this answer.)

Now the networks. For (g) I'll compare each graph to logistic regression on random weights and inputs. For (h) and (j) I'll check formulas against finite differences, the honest way to check any gradient.

```python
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
```

```text
(g) net                  max|net - sigma(w.x)|  output range
    ReLU(w.x)                 24.5652       [0.00, 25.57]
    sum of 3 logistics         1.9809       [0.03, 2.98]
    logistic(w.x)              0.0000       [0.00, 1.00]
    ReLU(logistic(w.x))        0.0000       [0.00, 1.00]
(h) numeric dL/dw2 = -0.243877;  -(y-h)h(1-h)x2 = -0.243877
    so w2 <- w2 - eta*dL/dw2 = w2 + eta*(y-h)h(1-h)x2 = -0.475612
(j) numeric dL/dbx = 1.0   options: [1.0, 1.0, 1.0, 1.0]
(i) dL/dwx numeric 2.0  = dL/dF*relu'(D)*x = 2.0 (no wa anywhere)
(i) loss with bx folded into by: 0.5 vs 0.5
```

### What the experiments say

- **(g)** Only the plain logistic and $\mathrm{ReLU}(\sigma(\cdot))$ match logistic regression exactly, because a sigmoid is always positive and ReLU does nothing to positive numbers. ReLU of a linear function is unbounded (not a probability). A sum of three sigmoids ranges up to 3 and can't even represent interactions like a single sigmoid of a sum.
- **(h)** The minus sign from differentiating $(y - h)$ flips gradient *descent* into a "+" update: $w_2 \leftarrow w_2 + \eta(y-h)h(1-h)x_2$. The numeric gradient agrees.
- **(i)** $b_x$ and $b_y$ only ever appear as $b_x + b_y$, so folding one into the other gives an identical network. And $\partial L/\partial w_x$ flows through $F \to E \to D \to w_x$; the $w_a$ branch is a separate path into $F$, so we never need $\partial L/\partial w_a$ for it. The other two statements are false because nothing is *guaranteed*: sigmoid vs. ReLU training speed depends on the problem, and nothing guarantees validation accuracy matches training accuracy.
- **(j)** All four expressions equal the numeric derivative: the extra terms are multiplied by $\partial b_a/\partial b_x = 0$ or $\partial G/\partial b_x = 0$, and $\partial D/\partial b_x = 1$.

A side remark the exam doesn't ask: Albert's network is a strange Q-function. It's a ReLU of a function of the state *plus* a linear function of the action index. So the action's contribution is the same in every state, and the greedy action is always whichever of $a=1$ or $a=4$ the sign of $w_a$ favors. It can never learn "go North here, East there." Good thing the question only asked about bias terms.

### By hand in the exam

For naive Bayes counting, the formula is: one prior parameter for a binary class, plus (number of classes) × (number of features) × (values − 1). For "no assumptions": (product of all variable cardinalities) − 1. For computation graphs: write the forward expression, then chain-rule backwards along every path from the loss to the parameter and *add* path contributions; any path through a node that doesn't depend on the parameter contributes zero.

<div class="algo" markdown="1">
**Algorithm card — naive Bayes counting and backprop**

1. NB with binary $y$ and $n$ binary features: $1 + 2n$ parameters. Full joint: $2^{n+1} - 1$.
2. Predict: $\arg\max_y \hat P(y)\prod_i \hat P(x_i\mid y)$ (a positive constant $\alpha$ doesn't change an argmax).
3. Laplace: $\hat P(x\mid y) = \dfrac{\mathrm{count}(x,y) + k}{\mathrm{count}(y) + k|X|}$. An unseen feature gets the same estimate in every class, so it cancels.
4. Squared loss + sigmoid: $\dfrac{\partial L}{\partial w_j} = -(y - h)\,h(1-h)\,x_j$, update $w_j \leftarrow w_j + \eta(y-h)h(1-h)x_j$.
5. Backprop: $\dfrac{\partial L}{\partial \theta} = \sum_{\text{paths}} \prod \text{local derivatives}$. Bias terms that are only ever added together are redundant.
</div>

**Official answers.** (a) yes, $x_1 > 2$. (b) no. (c) the two with the prior. (d) 7. (e) 15. (f) true. (g) options 3 and 4 (plain logistic, and ReLU of logistic). (h) option 4. (i) only "removing $b_x$". (j) all four. All confirmed. One small wording slip: in (g) the solution box says "Options 2 and 3" while ticking the bottom-left and bottom-right graphs; in reading order those are options 3 and 4. The ticks are right.

<div class="trap" markdown="1">
**Watch out (if they change the numbers)**

- Unbalanced classes: then the prior-free option gives different predictions, and the Laplace "unseen feature cancels" claim fails if $x_4$ was recorded as always-0 (estimates $\frac1{N_y+2}$ differ).
- Three-valued features: NB parameters become $1 + 2n\cdot 2$; the full joint is $2\cdot 3^n - 1$.
- ReLU *before* the sigmoid, $\sigma(\mathrm{ReLU}(z))$, is not logistic regression: it can never output below $0.5$.
- Cross-entropy loss instead of squared loss: the $h(1-h)$ factor cancels and the update is $w_j \leftarrow w_j + \eta(y-h)x_j$.
</div>

## Problem 10 — Q-learning in the Wild West

### The problem

The delivery drone from earlier in the exam (states $S_1$–$S_4$, $D_1$–$D_3$, $C$; actions Fly and Hover; $S_4$ is a terminal drop-off) no longer knows $T$ or $R$. It collects these samples $(s, a, s', r)$ in order: $(S_1, F, S_2, 3)$, $(S_2, F, D_2, -5)$, $(D_2, H, S_2, 4)$, $(S_2, F, S_3, 10)$, $(S_3, F, S_4, 50)$. All Q-values start at 0, $\gamma = 1$, $\alpha = 0.5$.

- (a) Compute $Q(S_1,F)$, $Q(S_2,F)$, $Q(D_2,H)$, $Q(S_3,F)$. (b) The greedy policy in $S_1, S_2, D_2, S_3$.
- (c) Which methods give enough to extract an optimal policy at convergence: model-based learning of $T,R$; direct evaluation of $V$; TD learning of $V$; Q-learning?
- (d) Which exploration policies guarantee Q-learning converges to $Q^*$ (ergodic MDP, good $\alpha$): uniform random; greedy; $\epsilon$-greedy; a fixed optimal policy?

### Solving it in Python

```python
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
```

```text
  (S1,F)->S2 r=  3: sample=   3.0  Q: 0.0 -> 1.5
  (S2,F)->D2 r= -5: sample=  -5.0  Q: 0.0 -> -2.5
  (D2,H)->S2 r=  4: sample=   4.0  Q: 0.0 -> 2.0
  (S2,F)->S3 r= 10: sample=  10.0  Q: -2.5 -> 3.75
  (S3,F)->S4 r= 50: sample=  50.0  Q: 0.0 -> 25.0
  pi(S1) = F   (Q_F=1.5, Q_H=0.0)
  pi(S2) = F   (Q_F=3.75, Q_H=0.0)
  pi(D2) = H   (Q_F=0.0, Q_H=2.0)
  pi(S3) = F   (Q_F=25.0, Q_H=0.0)
```

The order matters. When $(D_2, H)$ is updated, $Q(S_2, F)$ is $-2.5$ and $Q(S_2, H)$ is $0$, so the max is $0$, not $-2.5$. Forget that unvisited actions are sitting at zero and you'll get $Q(D_2,H) = 0.75$ instead of $2$. And when $(S_2,F)$ is updated the second time, $Q(S_3,\cdot)$ is still all zeros, because the $S_3$ sample comes later. One pass is one pass; information about the $+50$ hasn't flowed backward yet.

For (c) and (d), here's a one-state MDP where you can watch exploration fail. From state $s$, action `small` pays 1 and ends; `big` pays 10 and ends. $Q^*(s,\text{small}) = 1$, $Q^*(s,\text{big}) = 10$.

```python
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
```

```text
uniform random  Q={'small': 1.0, 'big': 10.0}  visits={'small': 999, 'big': 1001}
greedy          Q={'small': 1.0, 'big': 0.0}  visits={'small': 2000, 'big': 0}
eps-greedy 0.1  Q={'small': 1.0, 'big': 10.0}  visits={'small': 148, 'big': 1852}
fixed optimal   Q={'small': 0.0, 'big': 10.0}  visits={'small': 0, 'big': 2000}
```

The greedy learner tries `small` first, sees a positive value, and never looks back: it is permanently convinced that 1 is the best you can do. The fixed optimal policy is the mirror image: it acts perfectly but never learns $Q(s,\text{small})$, so its Q-table is wrong. Convergence of *Q-values* needs every $(s,a)$ visited infinitely often, which only the two randomized policies give.

For (c), the key distinction: direct evaluation and TD learning estimate $V^\pi$ for the policy you followed, not $V^*$, and even with $V^*$ in hand, picking an action needs a one-step lookahead $\arg\max_a \sum_{s'} T(s,a,s')[R + \gamma V(s')]$, which needs the model you don't have. Q-values carry the action inside them, so $\arg\max_a Q(s,a)$ needs nothing else.

### By hand in the exam

Make a little table of Q-values, all zero, and process the samples top to bottom, updating in place. For each sample write: sample $= r + \gamma\max_{a'}Q(s',a')$ (zero if $s'$ is terminal), then $Q \leftarrow (1-\alpha)Q + \alpha\cdot$sample.

<div class="algo" markdown="1">
**Algorithm card — tabular Q-learning**

1. Initialize $Q(s,a) = 0$.
2. For each sample $(s,a,s',r)$, in order: $\text{sample} = r + \gamma\max_{a'}Q(s',a')$ (0 future if $s'$ terminal).
3. $Q(s,a) \leftarrow (1-\alpha)Q(s,a) + \alpha\cdot\text{sample}$.
4. Policy: $\pi(s) = \arg\max_a Q(s,a)$; unvisited actions count as 0.

*Converges to $Q^*$:* if every $(s,a)$ is visited infinitely often and $\alpha$ decays ($\sum\alpha = \infty$, $\sum\alpha^2 < \infty$). Off-policy: the behavior policy can be anything that explores.
</div>

**Official answers.** (a) $1.5$, $3.75$, $2$, $25$. (b) F, F, H, F. (c) model-based and Q-learning. (d) uniform random and $\epsilon$-greedy. All confirmed.

<div class="trap" markdown="1">
**Watch out (if they change the numbers)**

- Reorder the samples (say, the $S_3$ sample first) and the $+50$ propagates further back in one pass: $Q(S_2,F)$ would use $\max Q(S_3,\cdot) = 25$.
- Nonzero initial Q-values: the max over unvisited actions is no longer 0. Read the initial table.
- A negative Q for the only visited action: then the *unvisited* action (Q = 0) wins the argmax. E.g. if $Q(S_2,F)$ had stayed $-2.5$, $\pi(S_2) = H$.
- $\gamma < 1$ multiplies only the future term, never the reward.
</div>

## Problem 11 — Bayes nets: Holiday time!

### The problem

Two travelers aren't sure whether they're in Nashville or Athens. The network: A (On Holiday) $\to$ B (Am Outdoors); B $\to$ D (Can Hear Country Music); B $\to$ E (Parthenon is Visible) $\leftarrow$ C (Can See Columns); D $\to$ F (In Nashville) $\leftarrow$ E.

- (a) To compute $P(F)$ by variable elimination, what's a good first variable to eliminate? (b) A bad one?
- (c) Why is rejection sampling inefficient for estimating $P(A \mid F{=}\text{true})$ when $F{=}\text{true}$ is rare? (d) Name a better sampling method.
- (e) A noisy altimeter reports whether they're at the top of a hill (the real Parthenon is on a hill; Nashville's is not). Where should a node H go?

### Solving it in Python

First the elimination question. Eliminating a variable multiplies every factor that mentions it and sums it out, so the new factor's scope is the union of those scopes, minus the variable.

```python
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
```

```text
polytree? False   largest CPT has 3 variables
eliminate A: multiply over ['A', 'B'] (2^2 rows) -> new factor f('B',)
eliminate B: multiply over ['A', 'B', 'C', 'D', 'E'] (2^5 rows) -> new factor f('A', 'C', 'D', 'E')
eliminate C: multiply over ['B', 'C', 'E'] (2^3 rows) -> new factor f('B', 'E')
eliminate D: multiply over ['B', 'D', 'E', 'F'] (2^4 rows) -> new factor f('B', 'E', 'F')
eliminate E: multiply over ['B', 'C', 'D', 'E', 'F'] (2^5 rows) -> new factor f('B', 'C', 'D', 'F')
eliminate F: multiply over ['D', 'E', 'F'] (2^3 rows) -> new factor f('D', 'E')
```

$A$ is the cheapest: it touches only $P(A)$ and $P(B\mid A)$ and leaves a one-variable factor. $C$ is fine too. $B$ and $E$ are the bad ones: each sits in the middle of the network and produces a four-variable factor, bigger than any CPT we started with. And $F$ is the query, so you don't eliminate it at all.

For the sampling questions we need numbers. The exam gives none, so I'll invent CPTs where landing in Nashville is rare (about 1%). The point is the *shape* of the inefficiency, which doesn't depend on the exact numbers.

```python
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
```

```text
P(F=1) = 0.0114   exact P(A=1 | F=1) = 0.4380
rejection:  kept 52 of 5000 samples, estimate 0.3654
likelihood weighting: estimate 0.4214, effective sample size 833
Gibbs (5000 sweeps): estimate 0.4552
```

### What the experiments say

Rejection sampling threw away about 99% of its work: it generates complete worlds from the prior and keeps only those where $F$ happens to be true, so the number of useful samples is about $N\cdot P(F{=}1)$. Its estimate rests on a few dozen samples, and it's the furthest off. That's (c).

Gibbs sampling clamps $F = 1$ and wanders through worlds consistent with it, resampling one variable at a time from its conditional given its Markov blanket. Nothing is thrown away. That's the official answer to (d), and it's a good one. Be honest about its cost, though: consecutive Gibbs samples are correlated, so 5000 sweeps are worth fewer than 5000 independent samples, and a single run can still be off by a couple of hundredths, as here.

Likelihood weighting is also a correct answer to (d), and in this run it was the most accurate. It never rejects, but notice its weakness: the evidence $F$ is a *leaf*, so it samples all of $A$–$E$ from the prior, ignoring the evidence, and only at the end multiplies by $P(F{=}1\mid d, e)$. Most samples get tiny weights and a few get big ones, so the *effective* sample size is only a fraction of the 5000. Evidence at the bottom of the network is where likelihood weighting is weakest; Gibbs doesn't care where the evidence is. In the exam, either name earns the point if you describe it correctly.

For (e), here's what each placement of H costs:

```python
for name, extra in [("H as a parent of F", {"H": [], "F": ["D", "E", "H"]}),
                    ("H as a child of F", {"H": ["F"]}),
                    ("H as a child of E and F", {"H": ["E", "F"]})]:
    net = dict(parents11, **extra)
    n_params = sum(2 ** len(ps) for ps in net.values())
    print(f"{name:25s} total parameters {n_params:2d}, polytree? {is_polytree(net)}")
```

```text
H as a parent of F        total parameters 19, polytree? False
H as a child of F         total parameters 16, polytree? False
H as a child of E and F   total parameters 18, polytree? False
```

### Is the official answer to (e) right?

The official answer is "as a parent of F", with the reason that if H were a child of E and F, "it's not clear what the CPT should be when we don't observe E." That reason is wrong: a CPT never depends on what's observed. $P(H\mid E, F)$ is defined for every combination of $E$ and $F$ whether or not you observe them, and inference handles the unobserved ones by summing.

The placement itself is defensible, though, and here's the honest reason. This network is drawn in the *diagnostic* direction: the clues (country music, a visible Parthenon) point *into* "In Nashville." In that style, a new clue is another parent of F. If you were drawing a *causal* network instead, where your location causes what you observe, the altimeter reading would be a child of F, which is also cheaper (2 parameters instead of doubling $P(F\mid D,E)$ to 8). In the exam I'd write "parent of F, consistent with how D and E enter F" and mention the causal alternative in one line. Both are reasonable models; the one thing you cannot do is justify a placement by what you happen to observe.

### By hand in the exam

For elimination order: for each candidate, list the CPTs that mention it, take the union of their variables, remove the candidate. Pick the one with the smallest result. Leaves and roots with one child are usually good; nodes with many neighbors are bad.

<div class="algo" markdown="1">
**Algorithm card — choosing an elimination order and a sampler**

1. Eliminating $X$: multiply all factors containing $X$, then $\sum_X$. New scope $= \bigcup\text{scopes} \setminus \{X\}$.
2. Cost is exponential in the largest factor created. Never eliminate query or evidence variables.
3. Polytree (no undirected cycles) $\Rightarrow$ there is an order that never creates a factor bigger than the largest CPT. B–E–F–D–B is a cycle, so this net isn't one.
4. Rejection sampling: useful samples $\approx N\cdot P(e)$. Bad for rare evidence.
5. Likelihood weighting: no rejection, weight $= \prod P(e_i\mid \mathrm{parents})$. Bad when evidence is downstream (leaves).
6. Gibbs: clamp evidence, resample each hidden variable from $P(X_i\mid \text{Markov blanket})$. Consistent in the limit.
</div>

**Official answers.** (a) A (or C). (b) B or E. (c) most samples are rejected. (d) Gibbs sampling. (e) as a parent of F. The solution document itself corrects an earlier version that said "F, because it's a polytree": the net is not a polytree (B–E–F–D is an undirected cycle) and F is the query. I agree with the correction. For (e) the placement is fine but the stated justification is not; see above.

<div class="trap" markdown="1">
**Watch out (if they change the question)**

- If the query were $P(A)$ instead of $P(F)$, then F would be a fine first elimination: its CPT sums to 1 over $F$ and disappears (a "barren" node).
- If the rare evidence were on a *root* (say $A$), likelihood weighting would be excellent: the weight is the same constant $P(A{=}a)$ for every sample, so nothing degenerates.
- "Bad first variable" means one whose elimination creates a factor *larger than any existing CPT*. Give the factor's scope as your explanation.
</div>

## Problem 12 — HMMs: battery modeling

### The problem

Battery state $S_t \in \{\text{healthy}, \text{degraded}, \text{dead}\}$, with $P(S_0 = \text{healthy}) = 1$. Transitions (rows are $S_t$, columns $S_{t+1}$):

| | healthy | degraded | dead |
|---|---|---|---|
| healthy | 2/3 | 1/3 | 0 |
| degraded | 1/6 | 1/2 | 1/3 |
| dead | 0 | 0 | 1 |

Observations are noise-free but only sometimes available.

- (a) Compute $P(S_2\mid S_0 = \text{healthy})$.
- (b) On day 4 the battery is observed dead. To find the state on day 2 with a Bayes net, what CPT connects $S_2$ and $S_3$?
- (c) Write an equation for $P(S_2\mid S_0 = \text{healthy}, S_4 = \text{dead})$ in terms of the CPTs.

### Solving it in Python

Exact fractions, because the official answers are fractions.

```python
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
```

```text
(a) P(S1) = (2/3, 1/3, 0)   P(S2) = (1/2, 7/18, 1/9)
    P(S4=dead | S2=i) = (1/9, 1/2, 1)
    unnormalized       = (1/18, 7/36, 1/9)   P(S4=dead | S0=healthy) = 13/36
(c) P(S2 | S0=healthy, S4=dead) = (2/13, 7/13, 4/13)
```

### What just happened

Part (a) is the mini-forward algorithm twice: $P(S_1) = (2/3, 1/3, 0)$ straight from the first row, then
$P(S_2{=}\text{h}) = \tfrac23\cdot\tfrac23 + \tfrac13\cdot\tfrac16 = \tfrac12$,
$P(S_2{=}\text{deg}) = \tfrac23\cdot\tfrac13 + \tfrac13\cdot\tfrac12 = \tfrac7{18}$,
$P(S_2{=}\text{dead}) = \tfrac13\cdot\tfrac13 = \tfrac19$.

Part (c) is the forward–backward split. Everything before $S_2$ gives a forward message, which we just computed. Everything after $S_2$ gives a backward message $P(S_4{=}\text{dead}\mid S_2)$: from healthy you need two steps to die ($\tfrac13\cdot\tfrac13 = \tfrac19$); from degraded it's $\tfrac12\cdot\tfrac13 + \tfrac13\cdot 1 = \tfrac12$; from dead, certainly 1. Multiply, normalize:

$$P(S_2\mid S_0{=}\text{h}, S_4{=}\text{dead}) \propto \underbrace{\sum_{s_1}P(s_1\mid S_0{=}\text{h})\,P(S_2\mid s_1)}_{\text{forward}}\;\underbrace{\sum_{s_3}P(s_3\mid S_2)\,P(S_4{=}\text{dead}\mid s_3)}_{\text{backward}} = \left(\tfrac2{13}, \tfrac7{13}, \tfrac4{13}\right).$$

Knowing the battery is dead on day 4 moves day 2 sharply toward degraded: from $\tfrac{7}{18} \approx 0.39$ up to $\tfrac{7}{13} \approx 0.54$.

**About the official equation for (c).** It reads $\sum_{S_1}\sum_{S_3}P(S_2\mid S_1)P(S_1\mid S_0)P(S_0)P(S_4\mid S_3)P(S_3\mid S_2)P(S_4\mid e)$ with "$P(S_4\mid e) = [0,0,1]$". The structure is right (sum out $S_1$ and $S_3$, then normalize), but the notation is sloppy: $S_4$ isn't summed over yet appears free in two factors, and the extra "$P(S_4\mid e)$" is just an indicator selecting $S_4 = \text{dead}$. The clean way to write it is with $P(S_4{=}\text{dead}\mid S_3)$ plugged in directly, as above. $P(S_0)$ is a constant 1 and can be dropped. For (b) the answer is simply the transition table, with $S_2$ as the parent and $S_3$ as the child; every slice uses the same table (stationarity).

### By hand in the exam

Row vector times matrix, twice. For smoothing, compute the forward vector to the query time, the backward vector from the evidence back to the query time, multiply componentwise, normalize. The backward vector is just a column of $T^k$ when the evidence is a noise-free state.

<div class="algo" markdown="1">
**Algorithm card — HMM prediction and smoothing**

1. Predict: $P(S_{t+1}) = \sum_{s_t}P(s_t)\,T(s_t, S_{t+1})$, i.e. row vector $\times\, T$.
2. Backward from noise-free evidence $S_{t+k} = s^\star$: $\beta(S_t) = (T^k)[S_t, s^\star]$.
3. Smoothing: $P(S_t\mid e_{0:t}, e_{t+1:T}) \propto \alpha(S_t)\,\beta(S_t)$; normalize at the end.
4. The Bayes-net CPT between consecutive states is always the transition table (stationary model).
</div>

**Official answers.** (a) $(1/2, 7/18, 1/9)$: confirmed. (b) the transition table: confirmed. (c) correct structure, sloppy notation; the number it leads to is $(2/13, 7/13, 4/13)$.

<div class="trap" markdown="1">
**Watch out (if they change the numbers)**

- Rows of the transition table sum to 1; columns don't. Multiply the *row* vector by the matrix (or $T^\top$ times a column vector). Using columns gives garbage that won't sum to 1.
- If the day-4 observation were *noisy*, the backward message gets an extra $P(e_4\mid S_4)$ factor and a sum over $S_4$.
- "Dead" is absorbing here. If they ask for $P(S_2\mid S_4 = \text{healthy})$, the dead state gets probability 0 on day 2, because nothing leaves dead.
- Don't forget to normalize. The unnormalized vector sums to $P(S_4{=}\text{dead}\mid S_0)$, which here is $13/36$.
</div>

## Problem 13 — RL: Blackjack redux

### The problem

This refers to a Blackjack-with-a-die game from the Fall 2024 midterm practice set, which isn't reproduced in this document. All we need: the state is your current total; **Stop** ends the game and pays your total; **Roll** adds a die roll with reward 0, and going over the limit ends the game ("Done") with 0. You suspect the casino lied about the die, so you learn.

- (a) i. To evaluate a given policy $\pi$ without knowing $T$: value iteration, policy iteration, Q-learning, direct evaluation, TD learning? ii. From watching *other people* play randomly, which can recover the optimal policy?
- (b) i. The Q-learning update. ii. Which policies do every action in every state infinitely often: 50/50; $\epsilon$-greedy with probabilities $1-\tfrac\epsilon2$ / $\tfrac\epsilon2$; always Roll; Roll $\tfrac13$, Stop $\tfrac23$?
- (c) Which exploration functions $f(s,a)$, used in place of $Q(s',a')$ in the update, encourage rarely tried actions: $Q$; $Q + N$; $\max_{a'}Q$; $Q + k/N$; $Q + \sqrt{\log(\sum_{a'}N(s,a'))/N}$; $1/N^2$?
- (d) Starting from the table below, process $(2,\text{Roll},4,0)$, $(4,\text{Roll},7,0)$, $(7,\text{Stop},\text{Done},7)$ with $\gamma = 1$, $\alpha = 0.5$.

| State | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|
| Q(s, Roll) | 0 | 0 | 5 | 3 | 4 | 2 |
| Q(s, Stop) | 2 | 3 | 4 | 5 | 6 | 7 |

- (e) With constant $\alpha = 1$, is Q-learning guaranteed to converge to the optimal policy? (f) With constant $\alpha = 0.5$?

### Solving it in Python

Part (d) reuses the Q-learning pass from Problem 10.

```python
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
```

```text
  (2,Roll)->4 r=  0: sample=   5.0  Q: 0.0 -> 2.5
  (4,Roll)->7 r=  0: sample=   7.0  Q: 5.0 -> 6.0
  (7,Stop)->Done r=  7: sample=   7.0  Q: 7.0 -> 7.0
(d) Q(s,Roll): [2.5, 0.0, 6.0, 3.0, 4.0, 2.0]
    Q(s,Stop): [2.0, 3.0, 4.0, 5.0, 6.0, 7.0]
(c) f for rarely-tried (N=1) vs often-tried (N=100) action, both Q=5:
    Q                           5.000    5.000  -> no push toward rare
    Q + N                       6.000  105.000  -> no push toward rare
    Q + k/N                     7.000    5.020  -> favors rare
    Q + sqrt(log(sum N)/N)      7.148    5.230  -> favors rare
    1/N^2                       1.000    0.000  -> favors rare
```

The trajectory updates use the *old* table: $Q(2,\text{Roll})$ looks at $\max(Q(4,\text{Roll}), Q(4,\text{Stop})) = 5$ before $Q(4,\text{Roll})$ changes. Then $Q(4,\text{Roll})$ looks at $\max(2, 7) = 7$. And $Q(7, \text{Stop})$ gets sample $7$, the same as its current value, so it doesn't move.

For (e) and (f) we need an actual game. I'll make a stand-in, which is my assumption, not the exam's: a fair six-sided die, you bust above 10, episodes start at a random total from 2 to 7, and someone plays uniformly at random while we Q-learn off-policy. Then I watch the greedy action at total 5 over the last 20,000 updates, with constant $\alpha$ versus a decaying $\alpha = 1/N(s,a)$.

```python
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
```

```text
stand-in game: Q*(5,Roll) = 6.667, Q*(5,Stop) = 5  -> optimal pi(5) = Roll
alpha = 1    final Q(5,Roll)= 8.000  range late= 0.000..10.000  greedy flips at 5 (late)=610
alpha = 0.5  final Q(5,Roll)= 8.621  range late= 0.122.. 9.923  greedy flips at 5 (late)=590
alpha = 1/N  final Q(5,Roll)= 6.639  range late= 6.631.. 6.657  greedy flips at 5 (late)=0
```

### What the experiments say

With $\alpha = 1$, $Q(5,\text{Roll})$ is just the last sample: 0 after a bust, up to 10 after a lucky roll. The greedy action at 5 flips back and forth hundreds of times in the last stretch alone. With $\alpha = 0.5$ it's an exponential average of the last few samples, still jumpy enough to drop below $Q(5,\text{Stop}) = 5$ after a couple of busts, and it keeps flipping forever. With $\alpha = 1/N$ (a decaying rate satisfying the Robbins–Monro conditions) the estimate settles near the true $Q^*(5,\text{Roll})$ and the greedy action stops changing. That's (e) and (f): no and no, both because a constant learning rate never stops reacting to the latest noisy sample. It's not about the value of the constant.

(For a deterministic game a constant $\alpha$ would be fine, since every sample is the same. The die is what makes it fail.)

For (c), an exploration function should be *larger* for actions tried less. $Q + k/N$ and the UCB-style $Q + \sqrt{\log(\sum N)/N}$ do it while keeping $Q$ in the picture. $Q + N$ does the opposite. $1/N^2$ technically favors rare actions, so the official answer ticks it, but notice it throws $Q$ away entirely: plugged into the Q-learning target, it means you're learning from $r + \gamma/N^2$, which has nothing to do with future reward. It "encourages exploration" in the narrow sense asked, and would be a terrible thing to actually use.

The (a)/(b) answers are conceptual. To evaluate a fixed $\pi$ without a model you need a model-free *evaluation* method: direct evaluation or TD learning. Q-learning learns $Q^*$, not $Q^\pi$. To learn the optimal policy from someone else's random play you need an *off-policy* method: Q-learning. Value and policy iteration need $T$. For (b)ii, every policy that gives both actions a fixed nonzero probability works (50/50; 1/3–2/3; $\epsilon$-greedy with $\epsilon > 0$); "always Roll" never tries Stop.

### By hand in the exam

Same Q-update table procedure as Problem 10. For the convergence questions, remember the two separate requirements: every $(s,a)$ visited infinitely often (an exploration question) *and* a learning rate that decays appropriately (a step-size question). The answer is "no" if either fails.

<div class="algo" markdown="1">
**Algorithm card — which RL method for which job**

1. Evaluate a given $\pi$, no model: direct evaluation, TD: $V(s) \leftarrow (1-\alpha)V(s) + \alpha[r + \gamma V(s')]$.
2. Find $\pi^*$ from arbitrary (exploratory) data: Q-learning (off-policy).
3. Have $T$ and $R$: value iteration / policy iteration (no learning needed).
4. Exploration function: $f(s,a) = Q(s,a) + \dfrac{k}{N(s,a)}$; use it in the target: $r + \gamma\max_{a'}f(s',a')$.
5. Convergence to $Q^*$: visits $\to\infty$ for all $(s,a)$ and $\sum_t\alpha_t = \infty$, $\sum_t\alpha_t^2 < \infty$ (e.g. $\alpha = 1/N$). Constant $\alpha$ with stochastic transitions: no guarantee.
</div>

**Official answers.** (a) i. direct evaluation and TD; ii. Q-learning. (b) i. the $\max_{a'}$ update; ii. 50/50, $\epsilon$-greedy, 1/3–2/3. (c) $Q + k/N$, the square-root bonus, $1/N^2$. (d) $Q(2,\text{Roll}) = 2.5$, $Q(4,\text{Roll}) = 6$, $Q(7,\text{Stop}) = 7$, the rest unchanged. (e) no. (f) no. All confirmed. The $1/N^2$ tick is right only in the narrow sense explained above. The (f) explanation's bound "$Q(s,\text{Stop})\in[s-0.2, s+0.2]$" is looser than needed (Stop is deterministic, so with $\alpha = 0.5$ it converges to exactly $s$), but the conclusion stands.

<div class="trap" markdown="1">
**Watch out (if they change the numbers)**

- Process the trajectory in order, each update using the table as it is *at that moment*. If the trajectory revisits a state, the second update uses the first update's result.
- A terminal "Done" has no actions: future value 0, so sample $= r$.
- If they ask about $\epsilon$-greedy with $\epsilon_k \to 0$ too fast, exploration can stop; with fixed $\epsilon > 0$, every action is tried infinitely often.
- "Constant $\alpha$ converges?" is no for stochastic environments regardless of the value, but yes if the environment is deterministic (every sample identical).
</div>

## Problem 14 — Probabilistic inference: a d-separation workout

### The problem

The network: $A \to B \leftarrow C$, $B \to D$, $B \to E \leftarrow F$, $C \to F \to G$. Twelve short questions:

1. Polytree? 2. $A \perp C$? 3. $C \perp E$? 4. $D \perp C$?
5. A variable whose observation changes answer 2. 6. A single variable whose observation changes answer 3. 7. One that changes answer 4.
8. Number of parameters if all binary. 9. An expression for $P(D\mid C)$ from the CPTs. 10. The factor created by eliminating $B$ first when computing $P(A\mid G)$. 11. The Markov blanket of $B$. 12. The likelihood weight for sample $\langle a,b,c,d,f,g\rangle$ when computing $P(E{=}e\mid A{=}a)$.

### Solving it in Python

I'll test d-separation with the "ancestral moral graph" method: keep only the query and evidence variables and their ancestors, marry every pair of co-parents, drop arrow directions, delete the evidence, and check whether X and Y are still connected. Then I'll confirm every independence claim *numerically* on random CPTs, so we're not trusting the graph method blindly either.

```python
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
```

```text
1. polytree? False
A indep C: graph says True, numbers say True
   single observations that flip it: ['B', 'D', 'E']
C indep E: graph says False, numbers say False
   single observations that flip it: none
D indep C: graph says False, numbers say False
   single observations that flip it: ['B']
   C indep E given {B,F}? True True
8. parameters: 16
11. Markov blanket of B: ['A', 'C', 'D', 'E', 'F']
10. eliminating B first creates f ('A', 'C', 'D', 'E', 'F')
    A indep G? True  so P(A|G) = P(A)
```

### What the experiments say

The graph method and the random-CPT check agree on every claim. The interesting results are the "which variable flips it" lists:

- **Question 5** ($A\perp C$ by default, because B is an unobserved collider): observing **B, D, or E** makes them dependent. B is the collider itself; D and E are its descendants, and observing a descendant of a collider opens it too. The official answer names B, which is correct; D and E are also correct. This is the one most people miss.
- **Question 6** ($C$ and $E$ are dependent through two paths, $C\to B\to E$ and $C\to F\to E$): no single variable blocks both. It takes $\{B, F\}$, which the code confirms.
- **Question 7** ($D$ depends on $C$ through $C\to B\to D$): observing B blocks it. The other route $C\to F\to E\leftarrow B\to D$ is blocked at the collider E unless E is observed.

Question 8: $P(A)$, $P(C)$: 1 each; $P(B\mid A,C)$, $P(E\mid B,F)$: 4 each; $P(D\mid B)$, $P(F\mid C)$, $P(G\mid F)$: 2 each; total 16. Question 11: parents A, C; children D, E; co-parent of a child: F.

Question 9: $P(D\mid C) = \sum_b\sum_a P(D\mid b)P(b\mid a, C)P(a)$. Everything else ($E$, $F$, $G$) is a non-ancestor of $D$ and $C$ and sums to 1, so it doesn't belong in the expression. Let me check that formula against brute-force enumeration:

```python
r14 = np.random.default_rng(7)
cpt14 = {v: {pv: r14.uniform(0.1, 0.9) for pv in product((0, 1), repeat=len(ps))} for v, ps in parents14.items()}
for c in (0, 1):
    pa = lambda a: cpt14["A"][()] if a else 1 - cpt14["A"][()]
    pb = lambda b, a: cpt14["B"][(a, c)] if b else 1 - cpt14["B"][(a, c)]
    formula = sum(cpt14["D"][(b,)] * pb(b, a) * pa(a) for a in (0, 1) for b in (0, 1))
    brute, _ = enumerate_query(parents14, cpt14, ORDER14, "D", {"C": c})
    print(f"P(D=1 | C={c}): formula {formula:.6f}   enumeration {brute:.6f}")
```

```text
P(D=1 | C=0): formula 0.425552   enumeration 0.425552
P(D=1 | C=1): formula 0.490268   enumeration 0.490268
```

Question 12: in likelihood weighting the weight is the product of $P(e_i\mid\text{parents})$ over the *evidence* variables only. The only evidence is $A = a$, a root, so the weight is $P(A{=}a)$ for every sample. Every sample gets the same weight, which means the weights don't matter at all here: likelihood weighting with root evidence is just prior sampling with $A$ clamped. That's the best possible case for it.

Question 10: the factors touching B are $P(B\mid A,C)$, $P(D\mid B)$, $P(E\mid B,F)$, giving $f(A,C,D,E,F)$. The solution's remark that "many answers are correct because $A$ is independent of $G$" is true in spirit: a smart solver would prune D and E (barren nodes: not ancestors of the query or evidence) before eliminating anything, and would get $P(A\mid G) = P(A)$ without any work.

### By hand in the exam

For each independence question, list every undirected path between the two variables and check each triple on it: chains and forks are blocked by observing the middle; colliders are blocked unless the middle *or one of its descendants* is observed. Independent iff every path has a blocked triple.

<div class="algo" markdown="1">
**Algorithm card — d-separation and friends**

1. Triples: $X\to Z\to Y$ and $X\leftarrow Z\to Y$ are active iff $Z$ is unobserved. $X\to Z\leftarrow Y$ is active iff $Z$ or a descendant of $Z$ is observed.
2. $X\perp Y\mid \mathcal{Z}$ iff every undirected path has at least one inactive triple.
3. Markov blanket = parents + children + children's other parents. Given it, a node is independent of everything else.
4. Parameters (binary): $\sum_X 2^{|\mathrm{parents}(X)|}$.
5. Likelihood weight $= \prod_{\text{evidence } e_i} P(e_i\mid \mathrm{parents}(e_i))$; root evidence gives a constant weight.
6. Polytree = no cycle in the undirected skeleton. Here: B–C–F–E–B.
</div>

**Official answers.** 1. No. 2. Yes. 3. No. 4. No. 5. B. 6. none (needs B and F). 7. B. 8. 16. 9. $\sum_b\sum_a P(D\mid b)P(b\mid a,C)P(a)$. 10. $f(A,C,D,E,F)$. 11. A, C, D, E, F. 12. $P(A{=}a)$. All confirmed; for 5, D and E are equally valid answers.

<div class="trap" markdown="1">
**Watch out (if they change the question)**

- "Name a variable that makes A and C dependent": any descendant of the collider counts, not just the collider.
- If they ask about $C\perp E$ given $\{B\}$ only: the path $C\to F\to E$ is still open, so still dependent. Given $\{F\}$ only: $C\to B\to E$ is open. You need both.
- Likelihood weighting for evidence on a non-root (say $E = e$): the weight is $P(e\mid b, f)$ and changes from sample to sample.
- Parameter counts change fast with arity: a three-valued B with binary parents A, C needs $2\cdot 4 = 8$ parameters for $P(B\mid A,C)$ alone.
</div>

## The whole chapter on one napkin

- **Generative vs discriminative:** naive Bayes models $P(C)$ and $P(X\mid C)$ (so it can generate text); logistic regression models $P(C\mid X)$ only. Bag-of-words can never produce word order.
- **Linear models can't do XOR.** Naive Bayes (binary features), logistic regression and the perceptron are all linear; a full lookup table or a nonlinear net can fit it. The perceptron never converges on non-separable training data.
- **Duplicating a class** shifts priors and discriminative posteriors; maximum-likelihood class-conditionals don't move.
- **Count parameters** carefully: NB with $n$ binary features is $1+2n$; full joint is $2^{n+1}-1$; Bayes net is $\sum 2^{|\text{parents}|}$.
- **Backprop** is a sum over paths of products of local derivatives; zero-derivative paths vanish; added biases are redundant. Squared loss through a sigmoid gives $w \leftarrow w + \eta(y-h)h(1-h)x$.
- **Q-learning by hand:** process samples in order, unvisited Q-values are 0, terminal future is 0. Converges only with infinite exploration *and* decaying $\alpha$; constant $\alpha$ keeps flip-flopping on a stochastic game.
- **Variable elimination:** the new factor's scope is the union of touched scopes minus the variable. Eliminate small leaves/roots first; hubs like B and E are bad.
- **Rare evidence:** rejection sampling wastes $1 - P(e)$ of its samples; likelihood weighting struggles when evidence is at the leaves; Gibbs clamps it and doesn't care.
- **HMM smoothing:** forward vector $\times$ backward vector, normalize. Battery: $P(S_2) = (1/2, 7/18, 1/9)$; given dead on day 4, $(2/13, 7/13, 4/13)$.
- **d-separation:** observing a collider *or any descendant* opens it. Errors in this answer key were in explanations and notation, not in the ticked answers: the H-placement reasoning in 11(e), the notation in 12(c), and incomplete answer lists (D and E also work in 14.5).
