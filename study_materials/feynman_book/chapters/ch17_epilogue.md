# Chapter 17 — Epilogue: One Idea Wearing Many Hats

Here is something Feynman loved: discovering that two things you learned separately are secretly the same thing. Electricity and magnetism. Heat and the jiggling of atoms. This course has a few of those, and if you see them, the final exam shrinks by half.

The trick is this. Almost every algorithm we wrote does one of two things at each step. It either **averages** over things it can't control (nature, noise, the dice, a hidden state) or it **maximizes** over things it can (its own actions, the best explanation). Swap the word "sum" for "max" and you often get the other famous algorithm for free.

Let me show you with code, because that's how we've done everything.

## Same tree, two opponents

Take one tiny game tree. In the first version the opponent is an adversary, so we take the **min**. In the second the opponent is a coin, so we take the **average**. The only difference is one line.

```python
TREE = [[3, 12, 8], [2, 4, 6], [14, 5, 2]]   # MAX picks a branch, then the opponent picks a leaf

def value(tree, opponent):
    return max(opponent(branch) for branch in tree)

minimax    = value(TREE, min)                                # adversary: assume the worst
expectimax = value(TREE, lambda b: sum(b) / len(b))          # chance: average the outcomes
print("minimax value   :", minimax)
print("expectimax value:", round(expectimax, 3))
```

```text
minimax value   : 3
expectimax value: 7.667
```

Against an enemy, the best guarantee is 3 (the first branch). Against a fair coin, the third branch averages 7.0 and the first averages 7.667, so expectimax also picks the first branch, and expects more. Same machinery, different belief about who's on the other side.

## Same Bellman update, with and without a choice

Policy evaluation *averages* over the next state with the action fixed. Value iteration also averages over the next state, and then takes a **max** over actions. Here is a two-state MDP where both run side by side.

```python
# T[s][a] = list of (prob, next_state, reward)
T = {"cool": {"slow": [(1.0, "cool", 1)], "fast": [(0.5, "cool", 2), (0.5, "warm", 2)]},
     "warm": {"slow": [(0.5, "cool", 1), (0.5, "warm", 1)], "fast": [(1.0, "warm", -10)]}}
gamma = 0.9

def q(V, s, a):                       # the average over outcomes: this part never changes
    return sum(p * (r + gamma * V[s2]) for p, s2, r in T[s][a])

V_pi = {s: 0.0 for s in T}
V_star = {s: 0.0 for s in T}
policy = {"cool": "slow", "warm": "slow"}
for _ in range(200):
    V_pi = {s: q(V_pi, s, policy[s]) for s in T}                  # evaluation: action given
    V_star = {s: max(q(V_star, s, a) for a in T[s]) for s in T}   # iteration: MAX over actions
print("V^pi (always slow):", {s: round(v, 2) for s, v in V_pi.items()})
print("V*               :", {s: round(v, 2) for s, v in V_star.items()})
print("greedy policy    :", {s: max(T[s], key=lambda a: q(V_star, s, a)) for s in T})
```

```text
V^pi (always slow): {'cool': 10.0, 'warm': 10.0}
V*               : {'cool': 15.5, 'warm': 14.5}
greedy policy    : {'cool': 'fast', 'warm': 'slow'}
```

## Same trellis, filtering versus explaining

The forward algorithm *sums* over the previous hidden state ("how likely is it to be raining now?"). Viterbi takes a **max** ("what is the single most likely story?"). Again, one word apart.

```python
P0 = {"rain": 0.5, "sun": 0.5}
TRANS = {"rain": {"rain": 0.7, "sun": 0.3}, "sun": {"rain": 0.3, "sun": 0.7}}
EMIT = {"rain": {"umbrella": 0.9, "none": 0.1}, "sun": {"umbrella": 0.2, "none": 0.8}}
obs = ["umbrella", "umbrella", "none", "umbrella"]

def trellis(combine):
    m = {x: P0[x] * EMIT[x][obs[0]] for x in P0}
    for e in obs[1:]:
        m = {x: EMIT[x][e] * combine(TRANS[xp][x] * m[xp] for xp in m) for x in P0}
    return m

fwd = trellis(sum)          # sum over the past  -> P(X_t, e_1:t)
vit = trellis(max)          # max over the past  -> best path probability ending in X_t
z = sum(fwd.values())
print("filtering  P(rain | e) =", round(fwd["rain"] / z, 3))
print("viterbi best-path score:", {x: round(v, 5) for x, v in vit.items()})
```

```text
filtering  P(rain | e) = 0.731
viterbi best-path score: {'rain': 0.01837, 'sun': 0.00953}
```

## Same update rule, learning instead of knowing

TD learning nudges $V(s)$ toward $r + \gamma V(s')$. Q-learning nudges $Q(s,a)$ toward $r + \gamma \max_{a'} Q(s', a')$. And the **sample** stands in for the **sum** over $T$: when you don't know the probabilities, you let the world do the averaging for you, one experience at a time.

```python
import random
random.seed(0)
Q = {(s, a): 0.0 for s in T for a in T[s]}
alpha, eps = 0.1, 0.2
s = "cool"
for step in range(20000):
    a = random.choice(list(T[s])) if random.random() < eps else max(T[s], key=lambda a: Q[(s, a)])
    p_r = random.random(); acc = 0.0
    for p, s2, r in T[s][a]:                     # the WORLD samples the outcome; we never read p
        acc += p
        if p_r <= acc:
            break
    target = r + gamma * max(Q[(s2, b)] for b in T[s2])
    Q[(s, a)] += alpha * (target - Q[(s, a)])
    s = s2
print("learned greedy policy:", {x: max(T[x], key=lambda a: Q[(x, a)]) for x in T})
print("learned V ~", {x: round(max(Q[(x, a)] for a in T[x]), 1) for x in T}, " (true V*: 15.5, 14.5)")
```

```text
learned greedy policy: {'cool': 'fast', 'warm': 'slow'}
learned V ~ {'cool': 15.3, 'warm': 14.4}  (true V*: 15.5, 14.5)
```

Q-learning never looked at a probability. It found the same policy value iteration did, and its values land within sampling noise of the true $V^*$.

<div class="algo" markdown="1">
**The whole course on one card — sum vs. max**

| You average (sum) over... | ...and if you also maximize, you get |
|---|---|
| chance nodes: **expectimax** | adversary nodes: **minimax** |
| next states with $\pi$ fixed: **policy evaluation** | best action: **value iteration** |
| past hidden states: **forward algorithm** | best explanation: **Viterbi** |
| samples of $V(s')$: **TD learning** | samples of $\max_{a'}Q(s',a')$: **Q-learning** |
| hidden variables: **variable elimination** $P(Q\mid e)$ | hidden variables: **MAP / most likely explanation** |
| paths, by cost: **UCS** frontier ($\min g$) | with a hunch: **A\*** ($\min g+h$) |

Search, logic, CSPs, and planning are all one loop: *pick something off a frontier, check it, expand it.* Only the frontier's ordering and the pruning rules change.
</div>

<div class="world" markdown="1">
**Out in the world — where it all comes together**

- **Self-driving cars** run nearly every chapter at once: particle filters and Kalman filters for localization (Ch. 12), A\* and lattice planners on road graphs and sampling-based planners in tight spaces (Ch. 1–3), behavior prediction that treats other drivers as noisy agents (Ch. 7–8), and neural networks for perception (Ch. 16).
- **Game-playing systems like AlphaGo** combined MCTS (Ch. 7) with neural networks (Ch. 16) trained by reinforcement learning (Ch. 9) from self-play.
- **Chat assistants** are trained to imitate text, then fine-tuned with RL from human feedback: a learned reward model plays the role of $R$, and the "state" is the conversation so far (Ch. 9, 15, 16).
- **Warehouse robots** plan multi-robot routes with search (Ch. 1–2), assign tasks with constraint solvers (Ch. 5), and localize with probabilistic filters (Ch. 12).
</div>

## The whole chapter on one napkin

- Decide = **max**. Hedge against what you can't control = **sum** (expectation).
- Minimax ↔ expectimax, value iteration ↔ policy evaluation, Viterbi ↔ forward, Q-learning ↔ TD: each pair differs by one operator.
- When you don't know the probabilities, **sample** and keep a running average. That turns planning into learning.
- When the state space is too big, **approximate**: heuristics in search, features in RL, particles in filtering, neural networks in learning.
- Every chapter's code is in `code/`. Run it, break it, and fix it. If you can create it, you understand it.
