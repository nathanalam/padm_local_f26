# Chapter 14 — Drawing a Line: Perceptrons

In the last chapter we built a spam filter the careful way. We wrote down a probability model, a Bayes net,
estimated every table by counting, and then did inference. It worked. But it is a bit like learning to throw
a ball by first writing down Newton's laws.

A child does not do that. A child throws, misses to the left, adjusts, throws again, misses a bit to the
right, adjusts less. No model of the world, just a rule for *fixing mistakes*. The perceptron is that child.
It does not try to learn probabilities at all. It keeps a list of weights, makes a guess, and every time it
gets one wrong it nudges the weights so it would have been a little less wrong. That is the whole algorithm,
and it is one line long. What makes it interesting is *why* that line works, and the geometry hiding
inside it.

## 14.1 A weighted vote

Take the email from the lecture: "Do you want free printr cartriges? Why pay more when you can get them
ABSOLUTELY FREE!" Extract some features, the same as last chapter: `# free` = 2, `YOUR_NAME` = 0,
`MISSPELLED` = 2, `FROM_FRIEND` = 0.

Now imagine each feature gets a vote, and each vote has a weight. "free" is evidence for spam, so give it
a big positive weight. Getting your name right is evidence for a real person, so a negative weight. Coming
from a friend: strongly negative. Multiply each feature value by its weight, add them up, and look at the
sign. Positive means spam (+1). Negative means ham (−1).

```python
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
```

```text
printer-cartridge spam   w.f = +10  ->  +1 (SPAM)
note from a friend       w.f = -3  ->  -1 (HAM)
```

That sum is a **dot product**, $w\cdot f(x) = \sum_i w_i f_i(x)$, and the number it produces is called the
**activation**. A classifier of this shape, "dot product, then threshold", is a **linear classifier**. The
picture people draw is a cartoon neuron: inputs come in on wires, each wire has a strength, the cell body
adds them up and fires if the total is over threshold. Rosenblatt built exactly this in hardware in 1957
(the Mark I Perceptron), with motor-driven potentiometers as the weights. The biology is a very loose
inspiration. The math is what matters.

## 14.2 The geometry: a weight vector is a wall

Here is the thing I want you to really see. The dot product has a second definition:

$$a\cdot b = \sum_i a_i b_i = |a|\,|b|\cos\theta,$$

where $\theta$ is the angle between the two vectors. So the *sign* of $w\cdot f$ only depends on the angle.
If $f$ points within $90^\circ$ of $w$, the dot product is positive. If it points more than $90^\circ$ away,
negative. Exactly at $90^\circ$, zero.

Now think of every email as a point in feature space. The set of points where $w\cdot f = 0$ is everything
perpendicular to $w$: in two dimensions it is a line through the origin, in three a plane, in general a
**hyperplane**. The weight vector is the arrow sticking out of that wall, pointing to the +1 side. Every
weight vector *is* a decision boundary. Learning weights means moving a wall around until the +1 points are
on one side and the −1 points on the other.

One problem: a wall through the origin is too restrictive. What if the right boundary is "spam if
$4\cdot\text{free} + 2\cdot\text{money} > 3$"? The fix is a trick so simple it feels like cheating. Add a
feature that is *always 1*, called **BIAS**. Its weight, here $-3$, shifts the wall away from the origin.
From now on every feature vector in this chapter ends with a 1, and you never have to think about the
threshold separately again.

## 14.3 Learning: fix your mistakes

How do we find $w$? Start with $w = 0$. Then go through the training examples one at a time:

- Classify with the current weights: $y = +1$ if $w\cdot f \ge 0$, else $-1$.
- If $y$ equals the true label $y^*$: do nothing.
- If wrong: $w \leftarrow w + y^*\, f$. Add the feature vector if the true answer was +1, subtract it if
  it was −1.

Why that update? Suppose we predicted +1 but the truth was −1, so we want $w\cdot f$ to go *down*. After
the update,

$$(w - f)\cdot f = w\cdot f - f\cdot f = w\cdot f - |f|^2.$$

Since $|f|^2 > 0$, the activation on this example strictly decreased. The other case is symmetric. One
update does not necessarily fix the mistake, but it always moves in the right direction for that example.
In words: the weight vector swings a bit toward the misclassified positive point, or away from the
misclassified negative point.

Here is the lecture's tiny example. Features are `[BIAS, win, game, vote, the]`, and we want "win the
game" to be +1 (sports) and the political sentences to be −1. (One convention to pin down: with $w=0$ the
activation is 0, and I let ties go to +1.)

```python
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
```

```text
           x            w.f  y*  mistake?  w after = ['BIAS', 'win', 'game', 'vote', 'the']
win the vote          +0  -1  True      [-1 -1  0 -1 -1]
win the election      -3  -1  False     [-1 -1  0 -1 -1]
win the game          -3  +1  True      [ 0  0  1 -1  0]
win the game          +1  +1  False     [ 0  0  1 -1  0]
```

### What just happened

Step one: $w=0$, activation 0, we guess +1, the truth is −1. Subtract the features. Now every word that
appeared in "win the vote" has weight −1. Step two: "win the election" scores −3, correctly negative; no
change. Step three: "win the game" also scores −3, but this one should be +1. Add its features. Look at
the final weights: BIAS, "win" and "the" have been added once and subtracted once and are back to zero.
They appear in every sentence, so they cannot tell the classes apart, and the perceptron has figured that
out by itself. "game" ended at +1 and "vote" at −1. Those are the words that matter. Step four confirms:
"win the game" now scores +1.

Nobody told the algorithm which words were informative. Mistakes did.

## 14.4 Watching the wall move in 2-D

Let's do it on a cloud of points so we can see it. I generate 50 points in the square $[-1,1]^2$, label
them by a secret line, and throw away points too close to that line (so the data are **separable** with a
comfortable gap). Each point's feature vector is $[x_1, x_2, 1]$, bias included. We sweep the data
repeatedly (each pass is an **epoch**) until a whole pass makes zero mistakes.

```python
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
```

```text
mistakes per epoch: [5, 4, 2, 0]
final w (x1, x2, bias): [ 2.42 -2.9   1.  ]
|       o o           o       o           ......+|
|                  o  o o  o   o   o  ...........|
|o   o                             ........+.....|
|                     o   o    ..................|
| o   oo            o       .....................|
|              o        .........+...............|
|    o     o        .............................|
|            o   .........................+......|
|            ........................+........+..|
|         ..............+.....+...+..............|
|     ......................++...............+...|
|  .......................+....+.................|
|...................+...+.............+..........|
|................+..................+............|
|.+...............+..............................|
|.+.........+.................+.........+.++.....|
```

### What just happened

The dotted region is where the final $w$ says +1; blank is −1. Every `+` sits in the dots and every `o` in
the blank: training data perfectly separated. Mistakes per epoch went 5, 4, 2, 0, and once a whole epoch is
mistake-free the weights stop changing forever (no mistakes, no updates), so we are done.

Notice that the learned wall is *not* the secret line. The secret line had $w \propto (0.8, -1, 0.3)$. We
got $(2.42, -2.9, 1)$, which, divided by 2.9, is about $(0.83, -1, 0.34)$. Close, but the perceptron has no
reason to prefer the true line. It stops at the *first* wall that happens to separate the training points.
The lecture calls this **mediocre generalization**: it finds a "barely" separating solution. Some wall,
not the best wall.

Is it a fluke that it stopped? No. There is a theorem.

**Convergence (Novikoff, 1962).** If the data are separable, meaning some unit vector $u$ classifies every
example correctly with margin $\gamma > 0$ ($y^*\, u\cdot f \ge \gamma$ for all examples), and every
feature vector has length at most $R$, then the binary perceptron makes at most $(R/\gamma)^2$ mistakes,
total, no matter the order of examples. The lecture writes the same idea as "mistakes < (# of features) /
(width of margin)²": wide margin, few mistakes; thin margin, many.

The proof idea is lovely and short. Each mistake increases $w\cdot u$ by at least $\gamma$ (so $w$ makes
steady progress toward $u$), but increases $|w|^2$ by at most $R^2$ (because we only update when
$w\cdot f$ had the wrong sign). Progress grows like the number of mistakes $m$, length grows only like
$\sqrt{m}$, and since the cosine of the angle can never exceed 1, $m$ cannot grow forever. Let's check it
with the secret line as $u$ (its margin is a lower bound on the best possible margin, so the bound we
compute is still valid, just looser):

```python
R = max(np.linalg.norm(f) for f in X)
u = np.array([0.8, -1.0, 0.3]); u = u / np.linalg.norm(u)      # the secret separator, unit length
gamma = min(t * np.dot(u, f) for f, t in zip(X, y))              # its worst-case margin
print(f"R = {R:.2f}, gamma = {gamma:.3f}")
print(f"total mistakes = {sum(history)}, Novikoff bound (R/gamma)^2 = {(R / gamma) ** 2:.1f}")
```

```text
R = 1.67, gamma = 0.116
total mistakes = 11, Novikoff bound (R/gamma)^2 = 207.8
```

Eleven mistakes, against a guarantee of at most about 208. Bounds like this are usually loose; the point
is that it is *finite*.

<div class="algo" markdown="1">
**Algorithm card — Binary perceptron**

1. $w \leftarrow 0$ (features include a constant BIAS = 1).
2. Repeat over training examples $(f(x), y^*)$, epoch after epoch:
   1. Predict $y = +1$ if $w\cdot f(x) \ge 0$, else $-1$.
   2. If $y = y^*$: no change.
   3. Else: $w \leftarrow w + y^* f(x)$.
3. Stop when an epoch has no mistakes (or after a fixed number of epochs).

$$y = \mathrm{sign}(w\cdot f(x)), \qquad w \leftarrow w + y^* f(x) \text{ on a mistake}$$

$$\#\text{mistakes} \le \left(\frac{R}{\gamma}\right)^2 \quad (\text{separable data, margin } \gamma, \ |f|\le R)$$

*Converges:* yes, if the training data are linearly separable (binary case). *Optimal margin:* no, stops at any separator. *Non-separable data:* never converges; weights thrash. *Per update:* $O(\#\text{features})$. *Model-free:* learns a decision rule, no probabilities.
</div>

## 14.5 More than two classes

What about digits, ten classes? Or sorting news into politics, sports and tech? Give every class $y$ its
own weight vector $w_y$. The score of class $y$ is $w_y\cdot f(x)$. Highest score wins:

$$y = \arg\max_y\ w_y\cdot f(x).$$

The learning rule is the obvious generalization. On a mistake, where we guessed $y$ but the truth was
$y^*$: lower the score of the wrong answer and raise the score of the right one.

$$w_y \leftarrow w_y - f(x), \qquad w_{y^*} \leftarrow w_{y^*} + f(x).$$

Same proof as before: the wrong class's score drops by $|f|^2$ and the right class's score rises by
$|f|^2$. And here is a cute fact: the binary perceptron is just the multiclass one with two classes where
the −1 class keeps its weight vector at zero forever. "Is $w\cdot f$ bigger than $0$?" is the same as
"does class +1 outscore class −1?".

Three blobs of points, labeled 0, 1, 2:

```python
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
```

```text
mistakes per epoch: [4, 0]
W (rows = classes a, b, c; columns = x1, x2, bias):
[[-1.46 -0.73  0.  ]
 [ 0.8  -0.17  0.  ]
 [ 0.66  0.89  0.  ]]
training accuracy: 1.0
|aaaaaaaccccccccccccccccccccccccccccccccccccccccc|
|aaaaaaaaaccccccccccCcccccccccccccccccccccccccccc|
|aaaaaaaaaaaccCccccCCCCCCcccccccccccccccccccccccc|
|aaaaaaaaaaaaaacccccccCCCCccccCcCcccccccccccccccc|
|aaaaaaaaaaaaaaaaccccCcCCccCccccccccccccccccccccc|
|aaaaaaaaaaaaaaaaaaccCcccCCccccCccccCcccccccccccc|
|aaaaaaaaaaaaaaaaaaaaaccccccccccccccccccccccccccc|
|aaaaaaaaaaaaaaaaaaaaaaaccccccccccccbbbbbbbbbbbbb|
|aaaaaaaaaAaaaaaaaaaaaaaabbbbbbbbbbbbbbbbbbbbbbbb|
|aaaaaaaaaaaaaaaaaaaaaaaaabbbbbbbbbbbbbbbbbbbbbbb|
|aaaaaaaaAaAaAAAaAaaaaaaaaabbbbbbbBbbbbBBbBbbbbbb|
|aaaaaaaAaaAAAaaaaaaaaaaaaaabbbBBbbBbBBbbBBbbbbbb|
|aaaaaAaaaaAaaaaaaaaaaaaaaaabbbbBbbbbBbBbBbBbbbbb|
|aaaaaaaaAaaaAaaaaaaAaaaaaaaabbBbBbbBbbbbBbbbbbbb|
|AaaaaaaaaaaaaaaaaaaaaaaaaaaaabbbbbbbbbbbbBbbbbbb|
|aaaaaaaaaaaaaaaaaaaaaaaaaaaaaabbbbbbbbbbbbbbbbbb|
```

### What just happened

Lowercase letters show which class wins at each spot on the plane; uppercase letters are the training
points. The plane is carved into three wedge-shaped regions, and every point sits in its own region. Look at
the rows of $W$: class `a` (lower left) has a weight vector pointing left and down, $(-1.46, -0.73)$; class
`b` (lower right) points right; class `c` (top) points up and right. Each class's weight vector points
toward "its" region, which is the dot-product geometry again: highest score means the smallest angle to
$f$.

The boundaries between regions are where two scores tie, $w_a\cdot f = w_b\cdot f$, that is,
$(w_a - w_b)\cdot f = 0$. That is a hyperplane. So a multiclass linear classifier carves space into
convex regions with straight walls. Keep that in mind; in Chapter 16 it is precisely what we will want to
escape.

## 14.6 When the data won't cooperate

Real data are noisy. A ham message that says "you won!" sits among the spam. Then *no* wall separates the
training data, the convergence theorem says nothing, and the perceptron never settles. Every epoch it finds
some mistakes and lurches. The lecture calls this **thrashing**.

The cheap and remarkably effective fix is the **averaged perceptron**: run the normal algorithm, but keep a
running sum of the weight vector after *every* example, and at the end predict with the average. A weight
vector that survived many examples without being changed gets counted many times; a weight vector that was
replaced right away barely counts. The jittery wall gets replaced by its center of mass.

Two overlapping clouds, 100 training points, and 1000 held-out points to measure accuracy:

```python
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
```

```text
epoch  mistakes   w (x1, x2, bias)        held-out acc: last-w  averaged-w
    1        32   [2.33 0.47 0.  ]        0.784   0.778
    2        20   [1.77 0.7  0.  ]        0.779   0.780
    3        22   [1.92 0.93 0.  ]        0.769   0.776
    4        24   [1.87 0.4  0.  ]        0.785   0.781
    5        23   [ 1.58 -0.03 -1.  ]     0.619   0.783
    6        28   [ 1.72  0.51 -1.  ]     0.641   0.783
    7        27   [2.64 0.91 0.  ]        0.780   0.783
    8        22   [1.7  1.13 0.  ]        0.749   0.780
    9        32   [2.13 0.2  0.  ]        0.790   0.783
   10        23   [ 0.6   0.45 -1.  ]     0.501   0.784
```

### What just happened

Look at the mistakes column: 20 to 32 every single epoch. It never drops to zero, because it can't. Now
look at the last-$w$ column. The bias weight flips between 0 and −1, the $x_2$ weight wanders between
about −0.03 and 1.13, and held-out accuracy swings with it: 0.78, then 0.62, back to 0.78, and finally a
dismal 0.50 at epoch 10, coin-flip level, because the last few updates happened to shove the wall to a bad
place. If you stopped training at a random moment you would get a random-quality classifier.

The averaged column is boring, in the best way: 0.776 to 0.784 throughout. Averaging cancels the jitter.
(The best possible accuracy here is about 0.81, since the clouds genuinely overlap.) This is why practical
perceptron implementations almost always average.

There is a related failure called **overtraining**: as you run more epochs, held-out accuracy often rises,
then falls, because the weights keep contorting to fit the noisy training points. It is a form of
overfitting, and the cure is the one from Chapter 13: watch a held-out set and stop when it stops
improving. We will build exactly that ("early stopping") in Chapter 16.

And notice what the perceptron *cannot* say. A point right on the wall and a point far inside the spam
region both get the same answer, "+1", with the same conviction. For noisy, overlapping data what we would
really like is "70% spam". Making the perceptron say *how sure* it is will be the whole of the next chapter.

<div class="algo" markdown="1">
**Algorithm card — Multiclass and averaged perceptron**

1. One weight vector per class, all zero.
2. For each example: $\hat y = \arg\max_y w_y\cdot f(x)$.
3. If $\hat y \ne y^*$: $w_{\hat y} \leftarrow w_{\hat y} - f(x)$, $\ w_{y^*} \leftarrow w_{y^*} + f(x)$.
4. Averaged version: after every example add the current weights to a running sum; predict with $\bar w = \frac{1}{T}\sum_t w^{(t)}$.

$$\text{score}(y) = w_y\cdot f(x), \qquad \text{boundary between } y, y': (w_y - w_{y'})\cdot f = 0$$

*Binary* = multiclass with $w_{-1} \equiv 0$. *Decision regions:* convex, separated by hyperplanes. *Non-separable:* weights thrash; averaging stabilizes. *Overtraining:* held-out accuracy can fall with more epochs; stop early.
</div>

<div class="world" markdown="1">
**Out in the world**

- **Rosenblatt's Mark I Perceptron (1957-58)** — a Cornell Aeronautical Laboratory machine that learned to recognize simple shapes from a 20x20 grid of photocells, with weights stored in motor-driven potentiometers.
- **Natural language processing** — Collins' structured (averaged) perceptron (2002) was a standard way to train part-of-speech taggers and parsers for years; the same "predict, compare, add the right features, subtract the wrong ones" rule, with averaging.
- **Online and large-scale linear classifiers** — tools like Vowpal Wabbit and scikit-learn's `Perceptron`/`SGDClassifier` train linear models one example at a time on data streams too large to hold in memory, e.g. ad click prediction and text filtering.
- **Every neural network** — each unit in a modern network computes a weighted sum plus bias, exactly the perceptron's activation, followed by a smooth nonlinearity instead of a hard threshold.
</div>

<div class="trap" markdown="1">
**Watch out (exam traps)**

- The perceptron updates **only on mistakes**. Correct predictions change nothing, even if the activation was barely positive.
- The update is $w \leftarrow w + y^* f$ (true label times features), not $w + \hat y f$.
- Convergence is guaranteed **only for linearly separable** training data, and the clean theorem is for the binary case. It converges to *a* separator, not the max-margin one.
- The mistake bound depends on the margin: wider margin, fewer mistakes. It does **not** depend on the number of training examples.
- Without a BIAS feature the boundary must pass through the origin.
- Multiclass update touches exactly two weight vectors: the wrongly predicted class (minus $f$) and the true class (plus $f$).
- The perceptron is not probabilistic: it outputs a label, not a confidence.
- XOR is not linearly separable: no single perceptron can learn it (Chapter 16).
</div>

## 14.7 Recitation workout: hand updates and feature maps

Two kinds of perceptron questions show up on exams again and again. "Do one update by hand." And "here
is a picture of some points; which features would let a perceptron separate them?" Recitation 11 has both,
twice. Let's run them.

The first story: a basketball player labels shots as success (+1) or fail (−1) from two integer features,
spin and angle offset. Four shots: $(-5, 1)$ is +, $(3,-2)$ is −, $(-2,-1)$ is −, $(4,2)$ is +. No bias
feature. The weights start at $w_\text{spin} = 1$, $w_\text{angle} = -1$. Then part (g) shows two scatter
plots of $(x_1, x_2)$ points and asks which feature maps make them perceptron-separable. I read the point
coordinates off the figures (approximately; only the arrangement matters), and instead of arguing about
each feature map, I just *run the perceptron* on each one. If a full pass ever makes zero mistakes, that
feature map separates the data.

```python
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
```

```text
(e) activation on shot 1: -6 -> predict -1  truth 1
    weights after the update [w_spin, w_angle] = [-4  0]
(f) w = [0, 1] predicts [1, -1, -1, 1]  truth [1, -1, -1, 1]
(g) plot 1 (parabola-shaped classes):
   x1, x2             still making mistakes after 5000 epochs
   x1, x2, 1          still making mistakes after 5000 epochs
   x1, x2, x1^2       still making mistakes after 5000 epochs
   x1, x2, x1^2, 1    separates after 4 epochs
    plot 2 (two rows of points):
   x1, x2             still making mistakes after 5000 epochs
   x1, x2, 1          separates after 4 epochs
   x1, x2, x1^2       separates after 52 epochs
   x1, x2, x2^2, 1    separates after 2 epochs
```

### What just happened

**(e)** The activation on the first shot is $1\cdot(-5) + (-1)\cdot 1 = -6$, so we predict −1, but the shot
succeeded. Mistake on a positive example: *add* the features. $[1,-1] + [-5, 1] = [-4, 0]$. (The official
solution writes the activation as $1\cdot -5 + -1\cdot -1 = -4$; that plugs in the wrong sign for the angle,
which is $+1$. The activation is $-6$. It does not matter for the answer, because all the update needs is the
sign, and both are negative, but don't copy the arithmetic.)

**(f)** Separable? Yes, and you don't need to run anything: every success has a positive angle and every
failure a negative one. The wall "angle = 0", that is $w = [0, 1]$, gets all four right, as printed.

**(g), plot 1.** The positives form a cap: they sit *above* a U-shaped curve, the negatives below and
outside it. No straight line works, with or without a bias. A parabola $x_2 = a x_1^2 + c$ does, but notice
the + at $(0, -0.5)$: the parabola must pass *below the origin*, so $c \ne 0$, and that needs the constant
feature. Only $\{x_1, x_2, x_1^2, 1\}$ works. You can even see why $\{x_1, x_2, x_1^2\}$ fails by hand: the
+ at $(0,-0.5)$ forces $w_{x_2} < 0$; then the + points at $x_1 = \pm1$ force $w_{x_1^2} - |w_{x_1}| > 0.5|w_{x_2}|$, and
the − at $(-1, -1.5)$ needs the opposite. (The recitation also lists "$x_1, x_2, Y$": a feature equal to the
label trivially works, and is cheating.)

**(g), plot 2.** Two − points on the row $x_2 = 2$ and two + points on the row $x_2 = 1$, all at
$x_1 \in \{-2, -1\}$. The wall $x_2 = 1.5$ separates them, but it does not pass through the origin, so
$\{x_1, x_2\}$ fails and $\{x_1, x_2, 1\}$ works. $\{x_1, x_2, x_2^2, 1\}$ works too (extra features never
hurt separability). And here my run disagrees with the official answer key, which says $\{x_1, x_2, x_1^2\}$
does *not* work. The perceptron found a separator. Here is one by hand: $w = (w_{x_1}, w_{x_2}, w_{x_1^2}) =
(-3, -1.5, -1)$. The trick is that $-3x_1 - x_1^2$ equals 2 at *both* $x_1 = -2$ and $x_1 = -1$, so on these
four points the pair of features $x_1, x_1^2$ can fake a constant bias of 2, and then $2 - 1.5x_2$ is
positive at $x_2 = 1$ and negative at $x_2 = 2$. The key's reasoning ("a parabola in $x_1$ can't separate
the points") is right about the *shape* but forgets that two features can combine into a constant on a
finite data set. The lesson for the exam: a feature set works if *some* weight vector works, and any feature
that is not constant across all points but is constant on the points you have can stand in for a bias.

The second story: elves predict whether a gift is enjoyed (+1) or not (−1) from cost $x_1$ and popularity
$x_2$. Five samples: $(1,3)$ −, $(1,-1.5)$ −, $(2,2)$ +, $(3,1)$ −, $(4,1)$ +. The first weight is the bias.
(a) Do any of $[4,1,1]$, $[2,-1,1]$, $[-2,1,-1]$ separate them? (b) Which extra feature $x_3$ would make
them separable? (c) With $x_3 = x_1 - x_2$ and $w = [1, 2, 2, 0]$, do one update on sample 1.
(d) With three classes, how big is the multiclass weight matrix?

```python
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
```

```text
(a) w = [4, 1, 1]    classifies 2 of 5 correctly
(a) w = [2, -1, 1]   classifies 2 of 5 correctly
(a) w = [-2, 1, -1]  classifies 2 of 5 correctly
(b) add x3 = |x1| + |x2|        x3 = [4.0, 2.5, 4.0, 4.0, 5.0]  -> no clean pass in 5000 epochs
(b) add x3 = x1 * x2            x3 = [3.0, -1.5, 4.0, 3.0, 4.0]  -> separable (clean pass at epoch 3)
(b) add x3 = (x1 mod 2) * |x2|  x3 = [3.0, 1.5, 0.0, 1.0, 0.0]  -> separable (clean pass at epoch 2)
(c) activation 9 -> predict 1  truth -1;  new w = [ 0  1 -1  2]
```

**(a)** None of the three weight vectors gets more than 2 of 5, and no line could: the + at $(2,2)$ sits
exactly between the − points $(1,3)$ and $(3,1)$ on the line $x_1 + x_2 = 4$. If a wall puts both ends of a
segment on the − side, the middle of the segment is on the − side too. Answer: none of the above.

**(b)** $|x_1| + |x_2|$ fails for the same reason: it equals 4 at all three of those collinear points, so
they stay collinear in 3-D with the + in the middle. $x_1 x_2$ works: the + points have $x_1x_2 = 4$, the −
points have $3, -1.5, 3$, so "$x_1x_2 > 3.5$" separates. $(x_1 \bmod 2)\cdot|x_2|$ works: it is 0 for the
even-cost gifts (both +) and positive for the odd-cost ones (all −).

**(c)** Sample 1 has features $[1, 1, 3, 1 - 3] = [1,1,3,-2]$. Activation $1 + 2 + 6 + 0 = 9 > 0$, predict
+1, truth −1. Subtract: $[1,2,2,0] - [1,1,3,-2] = [0, 1, -1, 2]$.

**(d)** A multiclass perceptron has one weight vector per class, each as long as the feature vector. Three
classes, features [bias, cost, popularity]: a $3\times 3$ matrix. (The answer key's justification says the
perceptron "assigns probabilities to each class"; it doesn't, it assigns *scores* and takes the argmax.
The size is right.)

<div class="algo" markdown="1">
**Algorithm card — perceptron exam moves**

1. One update: compute $w\cdot f$; predict $\mathrm{sign}$; if wrong, $w \leftarrow w + y^* f$ (add for a missed +, subtract for a missed −).
2. Separable? Look for a single feature or simple line that splits the classes; if a + lies on a segment between two − points (or vice versa), no linear separator exists.
3. Feature maps: a set works if *some* $w$ separates the mapped points. Boundary must leave the origin → need a constant (or something that acts constant on the data). Curved boundary → need a squared/product feature.
4. Multiclass size: $(\#\text{classes}) \times (\#\text{features incl. bias})$.

$$x_2 = a x_1^2 + c \ \Longleftrightarrow\ w = (0,\ 1,\ -a,\ -c) \text{ on features } (x_1, x_2, x_1^2, 1)$$
</div>

## The whole chapter on one napkin

- A linear classifier scores $w\cdot f(x)$ and takes the sign (binary) or the argmax over classes (multiclass).
- Geometrically, $w$ is the normal vector of a hyperplane; the sign of $w\cdot f$ tells which side $f$ is on. A BIAS feature (always 1) lets the plane leave the origin.
- Perceptron learning: on a mistake, $w \leftarrow w + y^* f$. This strictly moves that example's activation in the right direction (by $|f|^2$).
- Multiclass: $w_{\hat y} \mathrel{-}= f$, $w_{y^*} \mathrel{+}= f$. Binary is the special case with a zero weight vector for −1.
- Separable data: converges, with at most $(R/\gamma)^2$ mistakes. It finds *a* separator, not the best one.
- Non-separable data: weights thrash forever. Averaging the weights over time fixes most of the damage.
- Overtraining is overfitting: use held-out data to decide when to stop.
- The perceptron has no notion of confidence. That motivates logistic regression.
- Feature maps make curved boundaries linear: $x_1^2$ for parabolas, $x_1x_2$ for products. A feature set works if *any* weight vector separates the mapped points.
