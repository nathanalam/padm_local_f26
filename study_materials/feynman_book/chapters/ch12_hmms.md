# Chapter 12 — Tracking Hidden Things: HMMs, Filtering, and Particle Filters

Imagine you're locked in a windowless office for a week. You can't see the weather. But every morning your colleague walks in, and either she's carrying an umbrella or she isn't. On Monday: umbrella. Tuesday: umbrella. Wednesday: no umbrella. Is it raining today?

Two things are going on here, and it's worth separating them. First, the weather has *momentum*: rainy days tend to follow rainy days. So even with no evidence at all, yesterday's belief tells you something about today. Second, the umbrella is *evidence*, but noisy evidence: some people carry umbrellas on sunny days, and some get caught in the rain without one. Your belief about the weather should be pushed around by both: it drifts forward in time according to how weather changes, and it gets yanked toward whatever the latest umbrella suggests.

That's the setting of this chapter: a hidden state that changes over time, and a stream of noisy observations of it. It's the problem of tracking a ghost in Pacman, a word in a speech signal, an airplane on radar, and the robot in Project 3. The model is called a *hidden Markov model*. We'll start with the "momentum" part alone, then add evidence, then learn to find the single most likely story, and finally replace exact tables with clouds of particles so the method scales to robots moving in continuous space.

## Markov chains and where they settle

### The puzzle

Forget the umbrella for a moment. Suppose all you know is how the weather changes: if it's sunny today, it's sunny tomorrow with probability $0.9$; if it's rainy today, it's rainy tomorrow with probability $0.7$. That's a *transition model* $P(X_t \mid X_{t-1})$. Assume it's the same every day (*stationarity*) and that tomorrow depends only on today, not on last week (the *Markov assumption*: the future is independent of the past given the present).

If today is a coin flip between sun and rain, what about tomorrow? Next week? Next year? Here's a curious thing you'll see: it stops mattering what you start with. The chain forgets.

### The code

```python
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
```

```text
start 50/50 P(sun) at t=0..5: 0.500 0.600 0.660 0.696 0.718 0.731 ... t=30: 0.750
start sun   P(sun) at t=0..5: 1.000 0.900 0.840 0.804 0.782 0.769 ... t=30: 0.750
start rain  P(sun) at t=0..5: 0.000 0.300 0.480 0.588 0.653 0.692 ... t=30: 0.750
stationary distribution: {'sun': 0.75, 'rain': 0.25}
```

### What just happened

The update is the lecture's "mini-forward algorithm." To get tomorrow's belief, consider each way today could be, and push its probability through the transition model:

$$P(X_{t}) = \sum_{x_{t-1}} P(X_{t} \mid x_{t-1})\, P(x_{t-1}).$$

From 50/50: $0.5\langle 0.9, 0.1\rangle + 0.5\langle 0.3, 0.7\rangle = \langle 0.6, 0.4\rangle$, then $0.66$, then $0.696$, exactly the lecture's numbers. In matrix form it's multiplying by $T^\top$.

But look at all three rows. Whether you start certain of sun, certain of rain, or undecided, by day 30 you believe $P(\text{sun}) = 0.75$. The initial distribution washes out. The belief where the chain settles is the *stationary distribution* $P_\infty$, and it satisfies "one more step changes nothing":

$$P_\infty = T^\top P_\infty \quad\Rightarrow\quad 0.9p + 0.3(1 - p) = p \quad\Rightarrow\quad p = 0.75.$$

That's why numpy's eigenvector with eigenvalue 1 gives the same answer. Physically: in the long run, 75% of days are sunny. If you have no observations, uncertainty only grows over time until you reach this distribution, and then it stays there.

<div class="algo" markdown="1">
**Algorithm card — Markov chains**

1. Model: initial $P(X_0)$, transition $P(X_t\mid X_{t-1})$ (stationary, first-order Markov).
2. Joint: $P(X_0,\ldots,X_T) = P(X_0)\prod_{t=1}^T P(X_t\mid X_{t-1})$.
3. Mini-forward (prediction): $P(X_t) = \sum_{x_{t-1}} P(X_t\mid x_{t-1})P(x_{t-1})$, i.e. $p_t = T^\top p_{t-1}$.
4. Stationary distribution: $P_\infty = T^\top P_\infty$ (eigenvector of $T^\top$ with eigenvalue 1), independent of $P(X_0)$ for most (ergodic) chains.

*Cost:* $O(|X|^2)$ per step.
</div>

<div class="world" markdown="1">
**Out in the world**

- **PageRank** — Google's original ranking was the stationary distribution of a "random surfer" Markov chain over web pages: a page is important if the surfer spends a lot of time there in the long run.
- **Text prediction** — $n$-gram language models (the next word depends on the previous few) are Markov chains, and were the backbone of phone keyboards and speech recognizers for decades.
- **Queueing and reliability** — models of call centers, machine breakdowns and repair, or credit-rating migrations (a bond moving between AAA, AA, ... default) are Markov chains whose stationary distributions give long-run averages.
</div>

## Hidden Markov models and the forward algorithm

### The puzzle

Now bring back the umbrella. An HMM has three pieces: an initial distribution $P(X_0)$, the transition model $P(X_t \mid X_{t-1})$, and a *sensor* (emission) model $P(E_t \mid X_t)$. Here, $P(\text{umbrella}\mid\text{rain}) = 0.9$ and $P(\text{umbrella} \mid \text{sun}) = 0.2$. As a Bayes' net it's a chain of hidden states, each with its own observation hanging off it:

$$P(X_0, X_{1:T}, E_{1:T}) = P(X_0)\prod_{t=1}^T P(X_t \mid X_{t-1})\, P(E_t \mid X_t).$$

The question we want answered every day is *filtering*: what's my belief about today's state given all the evidence so far, $B_t(X) = P(X_t \mid e_{1:t})$? This is the agent's *belief state*, the thing a rational agent acts on.

We could run variable elimination on the whole unrolled net every day, but that gets more expensive as the days pile up. The beautiful thing is that we don't need to. Yesterday's belief summarizes *everything* about the past that matters. Each day is two moves: let time pass (*predict*, or *elapse*), then look at the evidence (*update*, or *observe*), then normalize.

### The code

```python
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
```

```text
t=1 umbrella=True   predict P(sun)=0.600  ->  update P(sun)=0.250, P(rain)=0.750
t=2 umbrella=True   predict P(sun)=0.450  ->  update P(sun)=0.154, P(rain)=0.846
t=3 umbrella=False  predict P(sun)=0.392  ->  update P(sun)=0.838, P(rain)=0.162
t=4 umbrella=False  predict P(sun)=0.803  ->  update P(sun)=0.970, P(rain)=0.030
t=5 umbrella=True   predict P(sun)=0.882  ->  update P(sun)=0.624, P(rain)=0.376
```

### What just happened

Day 1: prediction moves 50/50 to $\langle 0.6, 0.4\rangle$ (sun is the more stable state). Then we see an umbrella. The update multiplies each state by how well it explains the umbrella: sun gets $0.6 \times 0.2 = 0.12$, rain gets $0.4 \times 0.9 = 0.36$. Normalize: $P(\text{sun}) = 0.25$. Day 2: predict pulls a little back toward sun ($0.45$), another umbrella yanks it down to $0.154$. These are exactly the numbers on the lecture slide.

On day 3, no umbrella: a big swing back toward sun. Notice the rhythm: predict always nudges the belief toward the stationary distribution (time blurs things), and observation sharpens it toward whatever the evidence supports.

Here is the derivation, which you should be able to reproduce because every step uses one rule:

$$
\begin{aligned}
P(X_{t+1}\mid e_{1:t+1}) &= \alpha\, P(e_{t+1}\mid X_{t+1}, e_{1:t})\,P(X_{t+1}\mid e_{1:t}) &&\text{Bayes' rule}\\
&= \alpha\, P(e_{t+1}\mid X_{t+1})\,P(X_{t+1}\mid e_{1:t}) &&\text{evidence depends only on state}\\
&= \alpha\, P(e_{t+1}\mid X_{t+1})\sum_{x_t} P(X_{t+1}\mid x_t)\,P(x_t\mid e_{1:t}) &&\text{condition on } X_t\text{, Markov}
\end{aligned}
$$

The cost per step is $O(|X|^2)$ (every state can transition to every state), and, the important part, it doesn't grow with $t$. Memory is constant too. In matrix form, $f_{1:t+1} = \alpha\, O_{t+1} T^\top f_{1:t}$, where $O_{t+1}$ is a diagonal matrix of the evidence likelihoods.

<div class="algo" markdown="1">
**Algorithm card — Forward algorithm (filtering)**

1. Start with $B_0(X) = P(X_0)$ (often uniform).
2. For each new time step:
   - **Elapse / predict:** $B'(X_{t+1}) = \sum_{x_t} P(X_{t+1}\mid x_t)\,B_t(x_t)$
   - **Observe / update:** $B_{t+1}(X_{t+1}) \propto P(e_{t+1}\mid X_{t+1})\,B'(X_{t+1})$
   - **Normalize.**

$$P(X_{t+1}\mid e_{1:t+1}) = \alpha\,P(e_{t+1}\mid X_{t+1})\sum_{x_t}P(X_{t+1}\mid x_t)P(x_t\mid e_{1:t})$$

*Exact:* yes. *Cost:* $O(|X|^2)$ time per step, $O(|X|)$ memory, independent of $t$. *Other tasks:* prediction $P(X_{t+k}\mid e_{1:t})$ (elapse without observing), smoothing $P(X_k\mid e_{1:t})$, $k<t$, most likely explanation (next section).
</div>

<div class="world" markdown="1">
**Out in the world**

- **Apollo navigation** — the Kalman filter, which is this exact predict/update loop for continuous states with linear dynamics and Gaussian noise, was used for trajectory estimation in the Apollo program; today it runs in every GPS receiver and phone.
- **Medical monitoring** — HMM-style filters track a patient's hidden physiological state (for example sleep stages from EEG) from noisy sensor streams.
- **Bioinformatics** — profile HMMs (the HMMER tool and the Pfam database) model protein families, with hidden states for match, insert, and delete positions.
</div>

<div class="trap" markdown="1">
**Watch out (exam traps)**

- In an HMM, evidence variables are **not** independent of each other (they're linked through the hidden chain). Each $E_t$ is independent of everything else *given* $X_t$.
- Elapse uses the transition model only; observe uses the sensor model only. Order within a step: predict, then update.
- The belief after predicting does not need normalizing (it's already a distribution); the belief after observing does.
- Prediction with no evidence converges to the stationary distribution: uncertainty grows.
</div>

## The most likely explanation: Viterbi

### The puzzle

Filtering tells you about *today*. Sometimes you want the whole story: what is the single most probable *sequence* of weather, given the umbrella sequence? In speech recognition this is the question: "what sequence of words best explains this sound?"

There are $|X|^T$ sequences, so we won't list them. But picture a *trellis*: a column of states for each time step, and an arc from every state at time $t-1$ to every state at time $t$ with weight $P(x_t \mid x_{t-1})P(e_t\mid x_t)$. The probability of a sequence (jointly with the evidence) is the product of the weights along its path. The best sequence is the best path. And the best path to a state at time $t$ must extend the best path to *some* state at time $t-1$, which is exactly the principle behind dynamic programming and shortest paths.

So: the forward algorithm *sums* over all paths into each state. Viterbi takes the *max*. Same structure, swap $\sum$ for $\max$, and remember which predecessor won (a *backpointer*) so you can trace the path back at the end. And since products of many small probabilities underflow, we work with logarithms: maximizing a product is minimizing a sum of $-\log$ probabilities, which is literally a shortest-path problem.

### The code

```python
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
```

```text
evidence U1..U3:    [True, False, True]
Viterbi x0..x3:     ['rain', 'rain', 'rain', 'rain']  P(path, e) = 0.01389
brute force x0..x3: ['rain', 'rain', 'rain', 'rain']  P(path, e) = 0.01389
longer evidence:    ['U', 'U', '-', 'U', 'U', 'U', '-']
Viterbi x1..x7:     ['rain', 'rain', 'rain', 'rain', 'rain', 'rain', 'sun']
```

### What just happened

For the lecture's example (umbrella, no umbrella, umbrella), the most likely story is rain every single day, including the day with no umbrella. Why not "rain, sun, rain"? Because that story needs two weather changes, and each change costs a factor of $0.3$ (rain to sun) or $0.1$ (sun to rain), while a forgetful colleague on a rainy day costs only a factor of $0.1$ for the missing umbrella. The brute-force search over all $2^4 = 16$ sequences agrees, with the same probability $0.01389$. On the longer sequence, the lone "no umbrella" in the middle is again explained away as forgetfulness, but the final one isn't: at the end of the sequence there's no later umbrella to argue for rain, so a single sunny day wins. That tradeoff is what the transition model buys you: the weather's stickiness argues against flipping back and forth.

Look at how small the code is. The line `scores = m[:, None] + logT` builds, for every pair (previous state $i$, next state $j$), the log-probability of the best path to $i$ followed by the step to $j$. `argmax(axis=0)` records which $i$ was best for each $j$. That's the backpointer. At the end we pick the best final state and walk the backpointers in reverse.

Why work in logs? Try multiplying a thousand numbers around $0.1$: you get $10^{-1000}$, which a double can't represent; it underflows to zero, and every path ties at zero. Logs turn the product into a sum that stays perfectly representable.

<div class="algo" markdown="1">
**Algorithm card — Viterbi (most likely explanation)**

1. $m_0(x) = P(x_0)$ (in logs: $\log P(x_0)$).
2. For $t = 1..T$, for each state $x_t$:
$$m_t(x_t) = P(e_t\mid x_t)\max_{x_{t-1}} P(x_t\mid x_{t-1})\,m_{t-1}(x_{t-1}), \qquad \text{bp}_t(x_t) = \arg\max_{x_{t-1}}[\cdots]$$
3. $x_T^* = \arg\max_x m_T(x)$; then $x_{t-1}^* = \text{bp}_t(x_t^*)$ going backward.

Forward: $f_{t} = \alpha P(e_t\mid X_t)\sum_{x_{t-1}} P(X_t\mid x_{t-1}) f_{t-1}$. Viterbi: same with $\sum \to \max$, no normalization needed.

$$\arg\max_{x_{1:t}} P(x_{1:t}\mid e_{1:t}) = \arg\max_{x_{1:t}} P(x_{1:t}, e_{1:t}) = \arg\min_{x_{1:t}} \sum_t -\log\big[P(x_t\mid x_{t-1})P(e_t\mid x_t)\big]$$

*Time:* $O(|X|^2 T)$. *Space:* $O(|X|T)$ for backpointers. (Versus $O(|X|^T)$ paths.) Equivalent to a shortest path in the trellis with $-\log$ costs.
</div>

<div class="world" markdown="1">
**Out in the world**

- **Digital communications** — Andrew Viterbi invented the algorithm in 1967 to decode convolutional codes; it has been used in satellite and deep-space links, dial-up modems, and cellular standards.
- **Speech recognition** — classic recognizers (HMM-based systems such as CMU Sphinx and HTK) used Viterbi search over a trellis of phone states to find the best word sequence.
- **Gene finding** — tools like GENSCAN decode the most likely labeling of a DNA sequence into exons, introns, and intergenic regions with Viterbi.
</div>

<div class="trap" markdown="1">
**Watch out (exam traps)**

- The most likely *sequence* is not necessarily the sequence of individually most likely states. Viterbi maximizes the joint path; filtering and smoothing give per-time marginals.
- The Viterbi message $m_t(x)$ is the probability of the best path ending at $x$ jointly with the evidence. It is not a distribution over $X_t$; normalizing it would not give a belief state (rescaling doesn't change the argmax, but logs are the standard fix for underflow).
- Complexity: $O(|X|^2 T)$ time, $O(|X| T)$ space, same order as forward over $T$ steps (forward needs only $O(|X|)$ space if you only want the final belief).
</div>

## A robot in a hallway: exact filtering, then particles

### The puzzle

Let's make it physical. A robot lives in a circular hallway of 20 cells. Some cells have doors. The robot knows the map (where the doors are) but not where it is. Each step it tries to move one cell forward; 80% of the time it does, 10% of the time its wheels slip and it stays put, 10% of the time it overshoots by one. Its door sensor is right 90% of the time. That's an HMM: hidden state = cell, transition = noisy motion, evidence = "door" or "wall."

At first it has no idea where it is: uniform belief. When it sees a door, every door cell gets brighter. Then it moves, the belief shifts forward and blurs. It sees another door, and only the places where "door, then a door one step later" is consistent with the map stay bright. Before long, the *pattern* of doors pins the robot down.

### The code

```python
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
```

```text
map  |_DD___D____D_D___D__|
t=1  |.@@...@....@.@...@..|  saw door  P(true cell)=0.01
           ^               
t=2  | :@.  :.   :.-.  :. |  saw door  P(true cell)=0.08
            ^              
t=3  |   @:  :.   : -.  :.|  saw wall  P(true cell)=0.08
             ^             
t=4  |.  .@-  :.     -.  :|  saw wall  P(true cell)=0.08
              ^            
t=5  |:   :@   :.    .-   |  saw wall  P(true cell)=0.09
               ^           
t=6  |:   .@:=.:*    .=...|  saw wall  P(true cell)=0.15
                ^          
t=7  | :    @    *     =  |  saw door  P(true cell)=0.24
                 ^         
t=8  |   .   @.   *     = |  saw wall  P(true cell)=0.24
                  ^        
t=9  |        .    @      |  saw door  P(true cell)=0.62
                   ^       
t=10 |         .    @.    |  saw wall  P(true cell)=0.57
                    ^      
```

### What just happened

Read it top to bottom like a flip-book. The `@` is the most probable cell at that time; spaces are cells the robot has essentially ruled out; the caret marks where the robot really is.

Now follow the story, because it's a good one. At $t=1$ the robot saw a door, so every door cell lit up. But look where the caret is: the robot was actually in front of a *wall*. That first reading was one of the 10% sensor errors. The filter had no way to know that, so for the next several steps its favorite hypothesis (the `@`) is a robot that started near the doors at cells 1 and 2, and that hypothesis happens to fit the next few readings well. The true cell holds only 8 to 24% of the probability. This is not a bug; given the evidence, it was the most reasonable belief.

But notice the filter never threw the truth away. The true cell always kept *some* probability, because a sensor error is unlikely, not impossible. At $t=9$ the robot sees a door that the wrong hypothesis can't explain (the leading hypothesis is in front of a wall), and the belief snaps onto the right cell: $0.62$. That's the power of carrying a full distribution instead of a single best guess.

Notice also the elapse step is just `np.roll`: shift the whole belief one cell forward (and a bit of it zero or two cells), which is the sum $\sum_{x_t} P(X_{t+1}\mid x_t)B(x_t)$ for this particular transition model. The observe step multiplies by a vector that's $0.9$ on cells matching the reading and $0.1$ elsewhere. Same forward algorithm as the umbrella, just with 20 states instead of 2.

### Particle filtering

That worked because there were only 20 cells. Project 3's robot lives in a continuous plane with a continuous heading: $(x, y, \theta)$. Discretize that finely and you have millions of states, and the $O(|X|^2)$ forward update is hopeless. The lecture also points out that likelihood weighting over the unrolled net fails: the weights degenerate as time goes on, because the samples drift away from the evidence.

The fix is called a *particle filter*. Represent the belief not as a table but as a bag of $N$ samples, called *particles*. Each particle is a guess of the state. The belief at a cell is (approximately) the fraction of particles sitting there. Then do the same three moves as the forward algorithm, but with samples:

1. **Elapse:** move each particle by *sampling* its next state from the transition model.
2. **Weight:** give each particle a weight equal to the evidence likelihood $P(e \mid x)$ (likelihood weighting, one step at a time).
3. **Resample:** draw $N$ new particles *with replacement* in proportion to the weights. Now all weights are equal again.

The resampling step is the clever part. It kills particles in implausible places and clones the ones in plausible places, so your samples stay concentrated where the probability is, instead of wandering off as likelihood weighting's do.

```python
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
```

```text
map  |_DD___D____D_D___D__|
t=1  |.%@  .@.  .#.@. .@ .|  occupied cells=20  TV to exact=0.059
t=2  | -@.  :.   : -   .. |  occupied cells=20  TV to exact=0.085
t=3  |   @.  :.   : :.  ..|  occupied cells=19  TV to exact=0.069
t=4  |.  .@-  ..     -:  .|  occupied cells=16  TV to exact=0.070
t=5  |.   :@   ..    .-   |  occupied cells=18  TV to exact=0.071
t=6  |:    @:+.:+    .+ :.|  occupied cells=19  TV to exact=0.077
t=7  | -    @    +     +  |  occupied cells=16  TV to exact=0.075
t=8  |       @:   +     + |  occupied cells=18  TV to exact=0.096
t=9  |        .    @      |  occupied cells=20  TV to exact=0.050
t=10 |         :    @.    |  occupied cells=18  TV to exact=0.052
```

The particle cloud tracks the exact belief closely, including its mistake and its recovery: same wrong favorite for most of the run, same snap to the right cell at $t=9$. The total variation distance (half the sum of absolute differences, so 0 means identical and 1 means completely disjoint) stays under about $0.1$. All with nothing but sampling, weighting, and resampling. Now look at the count of occupied cells. With 1000 particles, there are almost always a few particles left in nearly every cell, including the low-probability true cell during the confused stretch. Those few survivors are what let the filter recover at $t=9$. Any cell with *no* particles has estimated probability exactly zero, and no reading can ever revive it.

That last fact is the particle filter's characteristic weakness. Run the same hallway with a dozen particles and an early sensor error, and all of them can end up following the wrong hypothesis, with none left near the truth to be rescued by the next good reading. This is called *particle deprivation*. Practical fixes: use more particles, inject a few random particles each step, or add a little noise ("blur" or "roughening") to particles after resampling, which is exactly what Project 3 asks you to do.

<div class="algo" markdown="1">
**Algorithm card — Particle filter**

Belief $\approx$ $N$ particles $x^{(1)},\ldots,x^{(N)}$; $\hat P(x) = (\#\text{particles at } x)/N$.

1. **Elapse:** $x^{(j)}_{t+1} \sim P(X_{t+1}\mid x^{(j)}_t)$ for each particle.
2. **Weight:** $w^{(j)} = P(e_{t+1}\mid x^{(j)}_{t+1})$; normalize the weights.
3. **Resample:** draw $N$ particles with replacement with probability $\propto w^{(j)}$; reset weights to $1/N$.

*Consistent:* yes as $N\to\infty$. *Cost:* $O(N)$ per step, independent of $|X|$, so it works for continuous and huge state spaces. *Weakness:* particle deprivation (no particles near the truth); states with zero particles get probability zero. Fixes: more particles, random injection, post-resampling blur.
</div>

## Project 3: localization and SLAM with particles

### The puzzle

In Project 3 the hallway becomes a plane. The robot's state is a *pose* $(x, y, \theta)$. It drives with commands $[\Delta p, \Delta\theta]$ ("go forward this far, turn this much"), and its motion is corrupted by Gaussian noise:

$$x_{t+1} = x_t + \cos\theta_t(\Delta p_t + \omega_t),\quad y_{t+1} = y_t + \sin\theta_t(\Delta p_t + \omega_t),\quad \theta_{t+1} = \theta_t + \Delta\theta_t + \nu_t.$$

There are landmarks at known positions, and the robot measures the *range* and *relative bearing* to each one it can see, also with Gaussian noise. That's an HMM with a continuous state, a nonlinear transition, and a continuous sensor. The forward algorithm's sum becomes an integral nobody can do. But the particle filter doesn't care. Elapse means "push each particle through the noisy motion model," weight means "how likely are these range and bearing readings if the robot were at this particle's pose," resample means the same as before.

Here's the whole pipeline in miniature. It's not the project's code (and not its exact interface), but it does the same three steps, including the numerically careful weighting in log space and the blur after resampling.

### The code

```python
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
```

```text
t=1: position error of particle mean =  0.53 m,  particle spread =  0.04 m
t=2: position error of particle mean =  0.54 m,  particle spread =  0.05 m
t=3: position error of particle mean =  0.42 m,  particle spread =  0.07 m
t=4: position error of particle mean =  0.42 m,  particle spread =  0.08 m
t=5: position error of particle mean =  0.36 m,  particle spread =  0.09 m
t=6: position error of particle mean =  0.25 m,  particle spread =  0.11 m
t=7: position error of particle mean =  0.07 m,  particle spread =  0.10 m
t=8: position error of particle mean =  0.07 m,  particle spread =  0.10 m
```

### What just happened

The robot started completely lost: 1000 particles scattered over the whole $10 \times 10$ area with random headings. After the first set of measurements, only particles whose predicted ranges and bearings to the four landmarks roughly match the real readings survive resampling, and the cloud collapses. But look at the first line carefully: a spread of 4 cm and an error of half a meter. The filter is *overconfident*. With only 1000 particles spread over a 3-D space of poses, no particle happened to start very close to the truth, so the cloud collapsed onto the best of a poor lot, a little off. This is particle deprivation in action. What rescues it is the blur: after each resampling, the copies are jiggled a few centimeters, so the cloud can creep toward poses that explain the measurements better. Step by step the error shrinks, and by $t=7$ the filter is within a few centimeters of the truth, with the cloud a bit wider and more honest about its uncertainty.

Three implementation details from Project 3 are visible here:

- **Weights in log space.** Each particle's likelihood is a product of Gaussians over all landmarks and both measurement components. With many landmarks this underflows, so we sum log-likelihoods, subtract the maximum, and exponentiate. (The project uses `logsumexp` for the same reason.) Subtracting a constant doesn't change anything after normalization.
- **Angle wrapping.** A bearing error of $359°$ is really $-1°$. Forgetting `wrap` on the bearing error is a classic bug that makes good particles look terrible.
- **Blur after resampling.** Resampling creates exact duplicates. Adding a little noise spreads the copies out, which fights particle deprivation and lets the cloud explore nearby poses.

**SLAM.** Now take away the map. In *simultaneous localization and mapping*, the robot doesn't know the landmark positions either. Project 3 handles this with the same particle filter, but each particle now carries a *whole possible world*: a pose *and* a position for every landmark seen so far. When a landmark is seen for the first time, each particle initializes it from its own pose plus the measured range and bearing, with some added noise. When a landmark is seen again, each particle's weight is computed against *its own* copy of the map. Resampling then keeps whole (pose, map) hypotheses that are consistent with everything observed, and throws the inconsistent ones away. This is the idea behind FastSLAM (Montemerlo, Thrun, and colleagues). Full FastSLAM goes one step further: given a particle's path, the landmarks are independent of each other, so each particle keeps a small Kalman filter per landmark instead of a single sampled point. Project 3's version keeps sampled landmark points (with a little blur), which is simpler and works well when there are enough particles. Its experiments let you see the tradeoffs: more particles help, and a limited sensing range makes the map grow gradually and makes the problem harder.

<div class="algo" markdown="1">
**Algorithm card — Particle filter localization and SLAM (Project 3 style)**

1. **Motion model:** for each particle, $x' = x + \cos\theta(\Delta p + \omega)$, $y' = y + \sin\theta(\Delta p+\omega)$, $\theta' = \theta + \Delta\theta + \nu$, with sampled noise $\omega, \nu$.
2. **(SLAM only)** Add newly seen landmarks to each particle: location from the particle's pose and the measurement, plus initialization noise.
3. **Weights:** predicted $r = \sqrt{(l_x-x)^2 + (l_y-y)^2}$, $b = \operatorname{atan2}(l_y-y, l_x-x) - \theta$; $\log w = \sum_{\text{landmarks}} \log\mathcal{N}([z_r - r, \operatorname{wrap}(z_b - b)];\,0, \Sigma)$; normalize with log-sum-exp.
4. **Resample** with replacement $\propto w$, then **blur** with small Gaussian noise.

*Localization:* landmark map known, particle = pose. *SLAM:* particle = pose + landmark map. *Cost:* $O(N \cdot \#\text{landmarks})$ per step.
</div>

<div class="world" markdown="1">
**Out in the world**

- **Museum tour-guide robots** — Monte Carlo localization (the particle filter for robot pose) was developed by Dellaert, Fox, Burgard, and Thrun in the late 1990s, growing out of their work on museum tour-guide robots such as RHINO and MINERVA; it's still the default localizer (AMCL) in the ROS navigation stack.
- **Self-driving cars and mobile robots** — vehicles localize against a prior map by matching lidar returns, and many indoor robots build their maps with particle-filter SLAM such as GMapping (Grisetti et al., the source of the lecture's SLAM video).
- **Tracking** — particle filters track objects in video, aircraft on radar, and positions in indoor navigation systems that fuse step counts with Wi-Fi signal strengths.
</div>

<div class="trap" markdown="1">
**Watch out (exam traps)**

- A particle filter step is **elapse (sample from transition) → weight (by evidence likelihood) → resample**. Weighting alone, without resampling, is likelihood weighting, which degenerates over time.
- Particle filter cost per step is linear in the number of particles, not quadratic in $|X|$.
- With finitely many particles, many states have estimated probability exactly 0.
- Resampling is with replacement; afterwards all weights are equal ($1/N$).
- If the motion model's noise is set to match a coarse control rate and you then send commands 10 times as often, you must rescale the noise (Project 3's experiments 5 and 6): noise accumulates per step.
</div>

## The whole chapter on one napkin

- **Markov chain:** $P(X_0)\prod_t P(X_t\mid X_{t-1})$. Predicting forward without evidence converges to the **stationary distribution** $P_\infty = T^\top P_\infty$ (weather example: $0.75$ sun).
- **HMM** = initial distribution + transition model $P(X_t\mid X_{t-1})$ + sensor model $P(E_t\mid X_t)$. Evidence is independent of everything else given the current state.
- **Filtering (forward algorithm):** predict $\sum_{x_t} P(X_{t+1}\mid x_t)B(x_t)$, update by $P(e_{t+1}\mid X_{t+1})$, normalize. $O(|X|^2)$ per step, constant memory.
- **Viterbi:** same recursion with $\max$ instead of $\sum$, plus backpointers; do it in log space (shortest path with $-\log$ costs). $O(|X|^2T)$ time, $O(|X|T)$ space.
- Most likely sequence $\ne$ sequence of most likely states.
- **Particle filter:** belief as samples; elapse by sampling, weight by evidence, resample with replacement. Cost linear in particles; works for continuous states. Watch for particle deprivation; blur and more particles help.
- **Project 3:** localization = particles over poses with Gaussian range-bearing weights (in log space, with angle wrapping); SLAM = each particle carries its own pose *and* landmark map (FastSLAM idea).
