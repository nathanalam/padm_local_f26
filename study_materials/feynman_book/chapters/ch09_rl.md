# Chapter 9 — Learning by Doing: Reinforcement Learning

In the last chapter we were spoiled. Someone handed us the whole MDP: every transition probability, every
reward. We sat at a desk, ran value iteration, and out came the optimal policy without the robot ever
taking a step. That's *planning*.

Now take the map away. You are dropped into a new city with no map and no guidebook. Which restaurants are
good? Which streets are fast? You don't know $T$ and you don't know $R$. The only way to find out is to go
out, try things, and pay attention to what happens. Sometimes you'll eat a terrible meal. That's the price
of learning. This is **reinforcement learning**: the agent still lives in an MDP, still wants a policy that
maximizes expected discounted reward, but it learns from experience: a stream of transitions
$(s, a, s', r)$.

There are three questions in this chapter, and they are worth keeping separate in your head:

1. **Passive RL**: someone gives you a fixed policy and a pile of experience. How good is the policy?
2. **Active RL**: you choose the actions. How do you find the *best* policy, and how do you balance
   trying new things (exploration) against using what you already know (exploitation)?
3. **Approximate RL**: what if there are too many states to keep a table of them?

## 9.1 A tiny world and four episodes

Let's start with the example from the lecture. There are five states, A through E. We follow a fixed
policy and record four episodes, with $\gamma=1$. Every move costs −1; exiting from D gives +10, exiting
from A gives −10.

```python
import random
from collections import defaultdict
import numpy as np

# Each episode is a list of (s, a, s', r) transitions, exactly as the agent experienced them.
EPISODES = [
    [("B", "east", "C", -1), ("C", "east", "D", -1), ("D", "exit", "x", +10)],
    [("B", "east", "C", -1), ("C", "east", "D", -1), ("D", "exit", "x", +10)],
    [("E", "north", "C", -1), ("C", "east", "D", -1), ("D", "exit", "x", +10)],
    [("E", "north", "C", -1), ("C", "east", "A", -1), ("A", "exit", "x", -10)],
]

def learn_model(episodes):
    """Model-based step 1: count outcomes, normalize to estimate T and average to estimate R."""
    counts = defaultdict(lambda: defaultdict(int))
    reward_sum = defaultdict(float)
    for ep in episodes:
        for s, a, s2, r in ep:
            counts[(s, a)][s2] += 1
            reward_sum[(s, a, s2)] += r
    T_hat, R_hat = {}, {}
    for (s, a), outcomes in counts.items():
        total = sum(outcomes.values())
        for s2, n in outcomes.items():
            T_hat[(s, a, s2)] = n / total
            R_hat[(s, a, s2)] = reward_sum[(s, a, s2)] / n
    return T_hat, R_hat

def evaluate_learned_model(T_hat, R_hat, gamma, sweeps=100):
    """Model-based step 2: solve the learned MDP as if it were true (policy evaluation)."""
    V = defaultdict(float)                         # unseen / terminal states have value 0
    for _ in range(sweeps):
        new = defaultdict(float)
        for (s, a, s2), p in T_hat.items():
            new[s] += p * (R_hat[(s, a, s2)] + gamma * V[s2])
        V = new
    return V

T_hat, R_hat = learn_model(EPISODES)
for key in [("B", "east", "C"), ("C", "east", "D"), ("C", "east", "A")]:
    print(f"T_hat{key} = {T_hat[key]:.2f}   R_hat = {R_hat[key]:+.0f}")
V_mb = evaluate_learned_model(T_hat, R_hat, gamma=1.0)
print("model-based values:", {s: round(V_mb[s], 2) for s in "ABCDE"})
```

```text
T_hat('B', 'east', 'C') = 1.00   R_hat = -1
T_hat('C', 'east', 'D') = 0.75   R_hat = -1
T_hat('C', 'east', 'A') = 0.25   R_hat = -1
model-based values: {'A': -10.0, 'B': 3.0, 'C': 4.0, 'D': 10.0, 'E': 3.0}
```

### What just happened

This is **model-based learning**, the most obvious idea. Count. We were in C and went east four times;
three times we landed in D and once in A. So our best guess is $\hat T(C,\text{east},D)=0.75$ and
$\hat T(C,\text{east},A)=0.25$. Rewards we just record. Then we pretend the learned model is the truth and
solve it with the tools from Chapter 8. C is worth $-1+0.75\cdot10+0.25\cdot(-10)=4$, and B and E, which
both lead to C, are each worth $-1+4=3$.

It's simple and it uses data efficiently. The weaknesses: you must store a model whose size grows like
$|S|^2|A|$, and the model is only as good as your counts. If you've never tried an action, you know nothing
about it.

<div class="algo" markdown="1">
**Algorithm card — Model-based RL**

1. Act; for each experienced $(s,a,s')$ increment $N(s,a,s')$ and record $R(s,a,s')$.
2. Estimate $\hat T(s,a,s')=N(s,a,s')/\sum_{s''}N(s,a,s'')$ and $\hat R(s,a,s')$.
3. Solve the learned MDP (value iteration, policy evaluation, policy iteration).

Like computing an expected age by first estimating $\hat P(a)=\text{count}(a)/N$, then $\sum_a \hat P(a)\,a$.
</div>

## 9.2 Model-free: direct evaluation

Here is the other road. Why build a model at all? If you want the value of a state, which is an *average
return*, then just average the returns you actually saw. Every time you visit a state, write down the
discounted sum of rewards from there to the end of the episode. Average those. This is **direct
evaluation**, also called Monte Carlo evaluation. Problem Set 7 implements it with a first-visit rule:
only the first visit to a state in an episode counts.

```python
def direct_evaluation(episodes, gamma):
    returns = defaultdict(list)
    for ep in episodes:
        seen = set()
        for t, (s, a, s2, r) in enumerate(ep):
            if s in seen:                          # first-visit: count each state once per episode
                continue
            seen.add(s)
            G = sum(gamma ** k * step[3] for k, step in enumerate(ep[t:]))   # return from time t
            returns[s].append(G)
    return {s: sum(g) / len(g) for s, g in returns.items()}

V_de = direct_evaluation(EPISODES, gamma=1.0)
print("direct evaluation :", {s: round(V_de[s], 2) for s in "ABCDE"})
print("model-based       :", {s: round(V_mb[s], 2) for s in "ABCDE"})
```

```text
direct evaluation : {'A': -10.0, 'B': 8.0, 'C': 4.0, 'D': 10.0, 'E': -2.0}
model-based       : {'A': -10.0, 'B': 3.0, 'C': 4.0, 'D': 10.0, 'E': 3.0}
```

### What just happened

Look at B and E. Direct evaluation says B is worth +8 and E is worth −2. But under this policy both go to
C and then do exactly the same thing! How can they differ? Because each saw only two episodes, and E was
unlucky: one of its two episodes happened to slip from C into A. Direct evaluation treats every state as
an island. It never uses the fact that B and E both feed into C, and C's value has already been estimated
from four episodes. The model-based answer (3 for both) used that connection. The price: direct evaluation
needs a lot of samples, and it has to wait until the end of an episode before it can update anything.

<div class="algo" markdown="1">
**Algorithm card — Direct (Monte Carlo) evaluation**

For each (first) visit to $s$ in an episode, record $G=R_t+\gamma R_{t+1}+\gamma^2R_{t+2}+\cdots$ to the end.

$$\hat V^\pi(s)=\text{average of the recorded } G\text{'s for } s$$

Model-free, unbiased, converges with enough data; ignores how states connect, so it learns slowly; needs complete episodes.
</div>

## 9.3 Temporal difference learning: learn from every step

Let's go back to policy evaluation from the last chapter:

$$V^\pi(s)\leftarrow\sum_{s'}T(s,\pi(s),s')\big[R(s,\pi(s),s')+\gamma V^\pi(s')\big].$$

It uses the connections between states (good) but needs $T$ and $R$ (bad). How do you take a weighted
average without knowing the weights? Here's the trick: you don't need the weights if the world hands you
samples in the right proportions. Each time you're in $s$ and the world takes you to $s'$ with reward $r$,
the quantity $r+\gamma V(s')$ is one *sample* of that bracket. Likely outcomes show up more often, so
averaging samples gives the weighted average automatically.

But we can't rewind time to collect many samples from the same $s$. So we keep a **running average**:
nudge the old estimate a little toward each new sample,

$$V(s)\leftarrow(1-\alpha)V(s)+\alpha\,\big[r+\gamma V(s')\big].$$

That's **temporal difference (TD) learning**. The name comes from rewriting it as
$V(s)\leftarrow V(s)+\alpha\,[\text{sample}-V(s)]$: you move by a fraction of the *difference* between
what you predicted and what one step of experience suggests.

```python
def td_learning(episodes, gamma, alpha, V=None):
    V = defaultdict(float) if V is None else V
    for ep in episodes:
        for s, a, s2, r in ep:
            sample = r + gamma * V[s2]                    # one-step sample of the Bellman target
            V[s] = (1 - alpha) * V[s] + alpha * sample    # exponential moving average
    return V

V_td = td_learning(EPISODES, gamma=1.0, alpha=0.5)
print("TD, one pass over the 4 episodes, alpha=0.5:", {s: round(V_td[s], 2) for s in "ABCDE"})
V_td = defaultdict(float)
for _ in range(200):                                      # replay the same data many times
    V_td = td_learning(EPISODES, 1.0, 0.05, V_td)
print("TD, 200 replays, alpha=0.05             :", {s: round(V_td[s], 2) for s in "ABCDE"})
```

```text
TD, one pass over the 4 episodes, alpha=0.5: {'A': -5.0, 'B': -1.0, 'C': 1.56, 'D': 8.75, 'E': 1.75}
TD, 200 replays, alpha=0.05             : {'A': -10.0, 'B': 2.75, 'C': 3.61, 'D': 10.0, 'E': 3.26}
```

### What just happened

One pass with $\alpha=0.5$ gives rough numbers. Each state was nudged only a few times, and the episodes
arrived in a particular order. But replay the same four episodes many times with a small $\alpha$ and TD
settles close to the *model-based* answer (B at 2.75 and E at 3.26, both near 3; C at 3.61, near 4),
not the direct-evaluation answer (8 and −2). That's no accident. TD bootstraps: it updates B using the current estimate of C, so B and E share
whatever was learned about C. TD gets the benefit of state connections without ever writing down $T$.
(The small wiggle away from exactly 3 and 4 comes from the constant step size: a running average with
fixed $\alpha$ weights recent samples more heavily.)

About $\alpha$: the running average forgets old samples at a rate set by $\alpha$. Big $\alpha$ learns fast
but is noisy and tracks the last few samples; small $\alpha$ is smooth but slow. Shrinking $\alpha$ over
time (like $1/n$) gives a true average and convergence.

<div class="algo" markdown="1">
**Algorithm card — TD value learning (policy evaluation from samples)**

For each experienced transition $(s,\pi(s),s',r)$:

$$\text{sample}=r+\gamma V^\pi(s'),\qquad V^\pi(s)\leftarrow(1-\alpha)V^\pi(s)+\alpha\cdot\text{sample}$$

Equivalently $V^\pi(s)\leftarrow V^\pi(s)+\alpha[\text{sample}-V^\pi(s)]$. Model-free, updates every step, uses state connections. Still only *evaluates* a fixed policy; cannot extract a new policy without $T,R$.
</div>

### A real experiment: the Problem Set 7 gridworld

Four hand-written episodes are fine for intuition. Let's build a proper simulator, the same little world
as Problem Sets 6 and 7: a 3×3 grid, a goal at (2,2) worth +100 on arrival, an obstacle at (0,1) costing
−1000, both of which end the episode. An action goes the intended way with probability 0.8 and slips to
each perpendicular side with probability 0.1; moving off the grid means staying put. $\gamma=0.8$. The
learner only ever calls `env.step`. The true model is used for one thing: computing the exact answer so
we can grade the learners.

```python
ACTIONS = {"up": (0, 1), "down": (0, -1), "right": (1, 0), "left": (-1, 0)}
PERP = {"up": ("right", "left"), "down": ("right", "left"), "right": ("up", "down"), "left": ("up", "down")}

def build_grid_mdp(n, p, obstacles, goal, goal_reward=100.0, obstacle_reward=-1000.0, step_reward=0.0):
    """mdp[s][a] = list of (s', prob, reward). Goal and obstacles are terminal (no actions)."""
    def move(s, a):
        nxt = (s[0] + ACTIONS[a][0], s[1] + ACTIONS[a][1])
        return nxt if 0 <= nxt[0] < n and 0 <= nxt[1] < n else s
    mdp = {}
    for x in range(n):
        for y in range(n):
            s = (x, y)
            mdp[s] = {}
            if s == goal or s in obstacles:
                continue
            for a in ACTIONS:
                probs = defaultdict(float)
                for d, q in [(a, p), (PERP[a][0], (1 - p) / 2), (PERP[a][1], (1 - p) / 2)]:
                    probs[move(s, d)] += q
                mdp[s][a] = [(s2, q, goal_reward if s2 == goal else obstacle_reward if s2 in obstacles
                              else step_reward) for s2, q in probs.items()]
    return mdp

class GridEnv:
    """The world. Learners may only call step(); the model inside is hidden from them."""
    def __init__(self, mdp, seed=0):
        self._mdp, self.rng = mdp, random.Random(seed)
        self.states = [s for s in mdp if mdp[s]]           # non-terminal states
    def actions(self, s):
        return list(self._mdp[s])
    def terminal(self, s):
        return not self._mdp[s]
    def step(self, s, a):
        outcomes = self._mdp[s][a]
        i = self.rng.choices(range(len(outcomes)), weights=[q for _, q, _ in outcomes])[0]
        return outcomes[i][0], outcomes[i][2]               # (s', r)

def generate_episodes(env, policy, num, max_steps=100):
    eps = []
    for _ in range(num):
        s, ep = env.rng.choice(env.states), []
        for _ in range(max_steps):
            s2, r = env.step(s, policy[s])
            ep.append((s, policy[s], s2, r))
            s = s2
            if env.terminal(s):
                break
        eps.append(ep)
    return eps

def exact_policy_value(mdp, policy, gamma):                  # the answer key (uses the hidden model)
    states = list(mdp); idx = {s: i for i, s in enumerate(states)}
    A = np.eye(len(states)); b = np.zeros(len(states))
    for s in states:
        if mdp[s]:
            for s2, q, r in mdp[s][policy[s]]:
                A[idx[s], idx[s2]] -= gamma * q
                b[idx[s]] += q * r
    v = np.linalg.solve(A, b)
    return {s: v[idx[s]] for s in states}

GAMMA = 0.8
mdp7 = build_grid_mdp(3, 0.8, obstacles={(0, 1)}, goal=(2, 2))
go_right = {s: "right" for s in mdp7 if mdp7[s]}
V_true = exact_policy_value(mdp7, go_right, GAMMA)

def max_err(V):
    return max(abs(V.get(s, 0.0) - V_true[s]) for s in go_right)

print("episodes   direct-eval error   TD error (alpha=0.05)")
for num in [100, 1000, 10000]:
    eps = generate_episodes(GridEnv(mdp7, seed=1), go_right, num)
    print(f"{num:8d}   {max_err(direct_evaluation(eps, GAMMA)):17.2f}   {max_err(td_learning(eps, GAMMA, 0.05)):10.2f}")

eps = generate_episodes(GridEnv(mdp7, seed=2), go_right, 1000)
print("TD with 1000 episodes, varying alpha:",
      {a: round(float(max_err(td_learning(eps, GAMMA, a))), 1) for a in [0.0001, 0.001, 0.01, 0.1, 0.5]})
```

```text
episodes   direct-eval error   TD error (alpha=0.05)
     100              123.35        74.44
    1000               27.14        49.78
   10000               14.25        22.73
TD with 1000 episodes, varying alpha: {0.0001: 101.2, 0.001: 86.2, 0.01: 28.2, 0.1: 73.8, 0.5: 123.4}
```

### What just happened

The numbers are the worst error over the 7 non-terminal states, in reward units (the true values range
over hundreds, because of the +100 and the −1000). Both methods improve with more data, but notice the
crossover. With only 100 episodes, TD wins clearly: every single step of experience updates something,
and information about the goal and the obstacle flows backward through the bootstrapped estimates.
With lots of data, direct evaluation pulls ahead. Why? Our TD uses a *constant* $\alpha=0.05$, so it is an
exponential moving average that keeps jittering around the answer, weighting the latest few dozen
samples. It never fully averages out the noise. Direct evaluation is a true average, so its error keeps
shrinking like $1/\sqrt{N}$. (A decaying learning rate would fix TD's noise floor.) The last line is
Problem Set 7's learning-rate experiment: a tiny $\alpha$ barely moves away from zero, a big $\alpha$ keeps
chasing the latest sample and never settles. Somewhere in between, here around $\alpha=0.01$, is the
sweet spot.

## 9.4 Q-learning: from evaluating to choosing

TD has a fatal flaw for *control*. Suppose TD tells you $V^\pi$ perfectly. To improve the policy you need
policy extraction, $\arg\max_a\sum_{s'}T[R+\gamma V(s')]$, and that needs $T$ and $R$, the very things we
don't have. The fix is to learn **Q-values** instead. With $Q(s,a)$ in hand, choosing an action is just
$\arg\max_a Q(s,a)$. No model needed.

So take Q-value iteration, $Q_{k+1}(s,a)=\sum_{s'}T[R+\gamma\max_{a'}Q_k(s',a')]$, and do the same sampling
trick as TD. Each transition $(s,a,s',r)$ gives one sample $r+\gamma\max_{a'}Q(s',a')$; fold it into a
running average. That is **Q-learning**.

```python
def greedy(Q, s, actions):
    return max(actions, key=lambda a: Q[(s, a)])

def q_learning(env, episodes, gamma, alpha, choose, max_steps=100, seed=0):
    """Tabular Q-learning. `choose(Q, s, actions, rng)` is the behaviour policy (how we explore)."""
    rng, Q = random.Random(seed), defaultdict(float)
    for _ in range(episodes):
        s = rng.choice(env.states)
        for _ in range(max_steps):
            a = choose(Q, s, env.actions(s), rng)
            s2, r = env.step(s, a)
            future = 0.0 if env.terminal(s2) else max(Q[(s2, b)] for b in env.actions(s2))
            Q[(s, a)] = (1 - alpha) * Q[(s, a)] + alpha * (r + gamma * future)   # the Q-learning update
            s = s2
            if env.terminal(s):
                break
    return Q

def random_actions(Q, s, actions, rng):              # pure exploration: ignore Q entirely
    return rng.choice(actions)

def optimal_policy(mdp, gamma, sweeps=500):           # answer key via value iteration (hidden model)
    V = defaultdict(float)
    for _ in range(sweeps):
        V = {s: max((sum(q * (r + gamma * V.get(s2, 0)) for s2, q, r in mdp[s][a]) for a in mdp[s]), default=0)
             for s in mdp}
    return {s: max(mdp[s], key=lambda a: sum(q * (r + gamma * V[s2]) for s2, q, r in mdp[s][a]))
            for s in mdp if mdp[s]}

ARROW = {"up": "^", "down": "v", "right": ">", "left": "<"}
def show_policy(pi, n, goal, obstacles):
    for y in reversed(range(n)):
        print(" ".join("G" if (x, y) == goal else "#" if (x, y) in obstacles else ARROW[pi[(x, y)]]
                       for x in range(n)))

env7 = GridEnv(mdp7, seed=3)
Q = q_learning(env7, 3000, GAMMA, 0.1, random_actions)
pi_q = {s: greedy(Q, s, env7.actions(s)) for s in env7.states}
pi_star = optimal_policy(mdp7, GAMMA)
print("Q-learned policy (while acting completely at random):")
show_policy(pi_q, 3, (2, 2), {(0, 1)})
print("matches the value-iteration policy:", pi_q == pi_star)
print("Q((1,1), .):", {a: round(Q[((1, 1), a)], 1) for a in ACTIONS})
```

```text
Q-learned policy (while acting completely at random):
^ > G
# > ^
v > ^
matches the value-iteration policy: True
Q((1,1), .): {'up': -9.3, 'down': -258.5, 'right': 74.8, 'left': -754.2}
```

### What just happened

This is the amazing part. The agent *never once acted on its Q-values*. It picked every action uniformly
at random, bumbling around, and yet the greedy policy read off its Q-table is the optimal one. That
property is called **off-policy learning**: Q-learning learns the value of the *optimal* policy while
following a different (here, terrible) behaviour policy. The secret is the $\max_{a'}$ in the target:
however you acted, the update asks "what if I acted optimally from $s'$ on?"

The policy is smart in a way nobody programmed. Square (0,0) sits right under the −1000 obstacle, and its
arrow points *down*, into the wall. Bumping the wall wastes a step, but it can never slip upward into the
obstacle; from there the robot only escapes when a sideways slip carries it to (1,0). The Q-values at
(1,1) show the same caution in numbers: "left" walks into the obstacle 80% of the time, and its Q-value is
about −754.

There are conditions. You must explore enough (every state-action pair tried infinitely often in the
limit), and the learning rate must eventually get small, but not too quickly. Basically, in the limit, it
doesn't matter how you select actions.

<div class="algo" markdown="1">
**Algorithm card — Q-learning**

For each experienced transition $(s,a,s',r)$:

$$\text{sample}=r+\gamma\max_{a'}Q(s',a'),\qquad Q(s,a)\leftarrow(1-\alpha)Q(s,a)+\alpha\cdot\text{sample}$$

(with $\max_{a'}Q(s',a')=0$ if $s'$ is terminal). Act with any behaviour policy that keeps exploring. Policy: $\pi(s)=\arg\max_aQ(s,a)$.

*Off-policy:* converges to $Q^*$ even when acting suboptimally, given sufficient exploration and a suitably decaying $\alpha$.
</div>

<div class="world" markdown="1">
**Out in the world**

- **Atari (DeepMind DQN, 2015)** — Q-learning with a neural network for $Q$, trained from raw screen pixels with ε-greedy exploration, reached human-level play on many of 49 Atari games. The state is an 84×84 image (so roughly $256^{84\cdot84}$ possible states); there are 18 joystick actions; $T$ and $R$ are the game code and score, which the agent cannot see.
- **Learning from logged data** — because Q-learning is off-policy, it can in principle learn from experience collected by someone else's policy (offline RL), e.g. from historical records, though in practice that needs extra care.
</div>

## 9.5 Exploration versus exploitation

Random actions worked above, but they are a terrible way to *live*. Suppose the agent is learning while
actually doing a job. Every random action is a wasted step. On the other hand, if it always takes the
action that currently looks best, it may never discover something better. Think of a restaurant: you
found a decent one on your first night. Do you keep going back, or keep trying new places?

The simplest compromise is **ε-greedy**: with small probability $\epsilon$ act randomly, otherwise act
greedily. Let's watch it on a bigger gridworld with several obstacles, always starting from the bottom-left.

```python
def epsilon_greedy(eps):
    def choose(Q, s, actions, rng):
        if rng.random() < eps:
            return rng.choice(actions)                # explore
        best = max(Q[(s, a)] for a in actions)        # exploit (break ties at random)
        return rng.choice([a for a in actions if Q[(s, a)] == best])
    return choose

def run_learning(env, start, episodes, gamma, alpha, choose, max_steps=100, seed=0, Q=None, N=None,
                 explore_k=None):
    """Q-learning that also records the discounted return of each training episode.
    If explore_k is given, uses the exploration function f(u,n) = u + k/(n+1) in the update."""
    rng = random.Random(seed)
    Q = defaultdict(float) if Q is None else Q
    N = defaultdict(int) if N is None else N
    f = (lambda s, a: Q[(s, a)] + explore_k / (N[(s, a)] + 1)) if explore_k else (lambda s, a: Q[(s, a)])
    returns = []
    for _ in range(episodes):
        s, G, disc = start, 0.0, 1.0
        for _ in range(max_steps):
            a = choose(Q, s, env.actions(s), rng) if not explore_k else \
                max(env.actions(s), key=lambda b: (f(s, b), rng.random()))
            s2, r = env.step(s, a)
            N[(s, a)] += 1
            G += disc * r; disc *= gamma
            future = 0.0 if env.terminal(s2) else max(f(s2, b) for b in env.actions(s2))
            Q[(s, a)] += alpha * (r + gamma * future - Q[(s, a)])
            s = s2
            if env.terminal(s):
                break
        returns.append(G)
    return Q, returns

# 5x5 grid, start (0,0), goal (4,4) worth +100, a -100 pit in the middle, -1 per step, slip 0.2.
mdp5 = build_grid_mdp(5, 0.8, {(2, 2)}, goal=(4, 4), obstacle_reward=-100.0, step_reward=-1.0)
pi5 = optimal_policy(mdp5, 0.9)
V5 = exact_policy_value(mdp5, pi5, 0.9)
print(f"optimal policy: V*(start) = {V5[(0, 0)]:.1f}, mean V* over states = {np.mean([V5[s] for s in pi5]):.1f}")
print("epsilon | avg return while training | greedy policy afterwards: V(start)  mean V")
for eps in [0.0, 0.1, 0.5, 1.0]:
    train, v_start, v_mean = [], [], []
    for seed in range(5):                                   # average over 5 independent runs
        Q, rets = run_learning(GridEnv(mdp5, seed=seed), (0, 0), 1000, 0.9, 0.1, epsilon_greedy(eps), seed=seed)
        V_learned = exact_policy_value(mdp5, {s: greedy(Q, s, list(ACTIONS)) for s in pi5}, 0.9)
        train.append(np.mean(rets)); v_start.append(V_learned[(0, 0)])
        v_mean.append(np.mean([V_learned[s] for s in pi5]))
    print(f"{eps:7.1f} | {np.mean(train):25.1f} | {np.mean(v_start):33.1f}  {np.mean(v_mean):6.1f}")
```

```text
optimal policy: V*(start) = 31.5, mean V* over states = 59.3
epsilon | avg return while training | greedy policy afterwards: V(start)  mean V
    0.0 |                      17.6 |                              18.5    42.7
    0.1 |                      22.0 |                              30.4    57.3
    0.5 |                      -2.6 |                              31.1    59.0
    1.0 |                     -23.5 |                              31.2    58.3
```

### What just happened

Two different scores, and they pull in opposite directions. The middle column is how well the agent
*did* while learning: the reward it actually collected. The last two columns are how much it *knows*:
we freeze its greedy policy and compute (with the hidden model) how good that policy really is, from the
start and averaged over every state. With $\epsilon=1$ (pure exploration) the agent learns a near-optimal
policy everywhere but collects terrible rewards while doing it, because it never uses what it knows. With
$\epsilon=0$ (pure exploitation) it latches onto the first route that works; its training reward is
mediocre and its knowledge is the worst of all, since it never checks whether a better route exists.
$\epsilon=0.1$ gets the best training reward *and* nearly optimal knowledge: a little curiosity goes a
long way. The usual practical refinement is to start with a large $\epsilon$ and decay it over time.

### Smarter exploration: exploration functions

ε-greedy explores *blindly*: even after it has tried an action a thousand times, it keeps trying it at
random. A better idea: explore the things whose badness is not yet established, and stop once it is. Give
each Q-value an optimism bonus that shrinks with the visit count $n$:

$$f(u,n)=u+\frac{k}{n}\quad(\text{we use } k/(n+1) \text{ to avoid dividing by zero}).$$

Then use $f$ inside the update, $Q(s,a)\leftarrow(1-\alpha)Q(s,a)+\alpha[r+\gamma\max_{a'}f(Q(s',a'),N(s',a'))]$,
and act greedily with respect to $f$. Putting $f$ in the *target* is important: it means optimism about
an unexplored state far away propagates back to the states that lead there.

To compare the two fairly we need a measure. Even an agent that eventually learns the optimal policy
makes mistakes along the way. **Regret** adds up those mistakes: the total reward an optimal agent would
have collected minus what you actually collected, including all your youthful errors. Minimizing regret
means *optimally learning to be optimal*.

Here's a world designed to embarrass ε-greedy, a corridor. From the left end you can grab a small +1 and
end the episode. Or you can walk right, step after step, to a +100 at the far end. Any left step sends you
back to the start.

```python
def corridor_mdp(L=8):
    """States 0..L-1. 'take' at 0 gives +1 and ends. 'right' advances (at L-1 it reaches +100 and ends).
    'left' goes back to 0. Deterministic."""
    mdp = {s: {"right": [(s + 1, 1.0, 0.0)], "left": [(0, 1.0, 0.0)]} for s in range(L)}
    mdp[0]["take"] = [("END", 1.0, 1.0)]
    mdp[L - 1]["right"] = [("END", 1.0, 100.0)]
    mdp["END"] = {}
    return mdp

L, G_C = 8, 0.95
corr = corridor_mdp(L)
best_return = 100 * G_C ** (L - 1)                    # walk right L times; reward arrives on step L
print(f"optimal return from state 0: {best_return:.1f}")
print("method                      regret after 300 eps   episodes that reached +100")
for name, kwargs in [("epsilon-greedy eps=0.1", dict(choose=epsilon_greedy(0.1))),
                     ("epsilon-greedy eps=0.5", dict(choose=epsilon_greedy(0.5))),
                     ("exploration fn k=100", dict(choose=None, explore_k=100.0))]:
    Q, rets = run_learning(GridEnv(corr, seed=5), 0, 300, G_C, 0.5, max_steps=30, **kwargs)
    regret = sum(best_return - g for g in rets)
    print(f"{name:26s}  {regret:20.0f}   {sum(g > 2 for g in rets):5d}")
```

```text
optimal return from state 0: 69.8
method                      regret after 300 eps   episodes that reached +100
epsilon-greedy eps=0.1                     20652       0
epsilon-greedy eps=0.5                     20664       0
exploration fn k=100                        1090     290
```

### What just happened

The ε-greedy agents found the +1 quickly and then mostly kept taking it, because reaching the +100 by
chance requires several right-moves in a row without one random left-move resetting you. Every episode
they settle for +1 costs them about 70 units of regret. The exploration-function agent behaves
differently: an action it has never tried looks wonderful ($k/1=100$), so it systematically tries "right"
in every state, the optimism flows back along the corridor through the $\max_{a'}f$ in the target, and
within a few episodes it is walking straight to the +100 every time. Its regret is a small fraction of
the others'. Both kinds of agent *could* eventually learn the optimal policy; the difference is how much
they pay to get there. That is exactly what Problem Set 7, Part 3 asks you to construct.

<div class="algo" markdown="1">
**Algorithm card — Exploration**

- **ε-greedy:** with probability $\epsilon$ random action, else $\arg\max_aQ(s,a)$. Simple; keeps thrashing after learning unless $\epsilon$ decays.
- **Exploration function:** $f(u,n)=u+k/n$. Update with $Q(s,a)\leftarrow(1-\alpha)Q(s,a)+\alpha\big[r+\gamma\max_{a'}f(Q(s',a'),N(s',a'))\big]$ and act greedily on $f$.
- **Regret** = (expected reward of optimal play) − (reward actually collected), summed over all of learning.

$x\leftarrow_\alpha v$ is shorthand for $x\leftarrow(1-\alpha)x+\alpha v$.
</div>

<div class="trap" markdown="1">
**Watch out (exam traps)**

- Direct evaluation and TD are *passive* (fixed policy, evaluation only). Q-learning is *active* and *off-policy*.
- TD learns $V^\pi$, which can't be turned into a policy without $T,R$. Q-learning fixes that.
- Q-learning converges to $Q^*$ regardless of the behaviour policy, *if* it explores enough and $\alpha$ decays properly (not too fast).
- Random exploration and exploration functions can both end up optimal; they differ in regret.
- The exploration bonus belongs in the update target (so optimism propagates), not only in action selection.
</div>

<div class="world" markdown="1">
**Out in the world**

- **Online recommendation and ads** — choosing which item to show is an explore/exploit problem; UCB-style optimism bonuses (the same spirit as $k/n$) and ε-greedy are both used in production bandit systems.
- **Clinical trials with adaptive allocation** — giving more patients the arm that looks better while still learning about the others is a regret-minimization problem.
- **Robot learning in the real world** — every exploratory action costs time and wear, which is why roboticists care about regret, not only about the final policy.
</div>

## 9.6 Approximate Q-learning: too many states for a table

Everything so far kept a table with one number per state (or state-action pair). Count the states in a
real problem. Pacman with a few ghosts and a board of dots has more states than you could visit in a
lifetime, let alone store. And worse, a table learns nothing about a state from its neighbors. If Pacman
learns that being next to a ghost is bad in *this* corner, the table doesn't know it's also bad in that
corner.

The fix is to describe a state (or state-action pair) by a few **features**, numbers that capture what
matters: distance to the nearest ghost, distance to the nearest dot, "is this move into a pit?" Then make
$Q$ a weighted sum:

$$Q(s,a)=w_1f_1(s,a)+w_2f_2(s,a)+\dots+w_nf_n(s,a).$$

Learning is the same Q-learning error, now used to nudge weights:

$$\text{difference}=\big[r+\gamma\max_{a'}Q(s',a')\big]-Q(s,a),\qquad w_i\leftarrow w_i+\alpha\cdot\text{difference}\cdot f_i(s,a).$$

The intuition is lovely: if something unexpectedly bad happens, blame the features that were "on", and
make every state with those features look a little worse.

```python
def next_cell(s, a, n):
    """Where action a would take us from s on an n x n grid (walls: stay put)."""
    nxt = (s[0] + ACTIONS[a][0], s[1] + ACTIONS[a][1])
    return nxt if 0 <= nxt[0] < n and 0 <= nxt[1] < n else s

def features(s, a, n, goal, pits):
    """Three features of a (state, action) pair, independent of the grid size."""
    nxt = next_cell(s, a, n)
    dist = abs(nxt[0] - goal[0]) + abs(nxt[1] - goal[1])
    return {"bias": 1.0, "dist-to-goal/10": dist / 10.0, "moves-into-pit": float(nxt in pits)}

def approx_q(w, s, a, n, goal, pits):
    return sum(w[k] * v for k, v in features(s, a, n, goal, pits).items())

def approx_q_learning(n, goal, pits, episodes, gamma=0.9, alpha=0.05, eps=0.2, seed=0):
    env = GridEnv(build_grid_mdp(n, 1.0, pits, goal, goal_reward=10.0, obstacle_reward=-10.0,
                                 step_reward=-1.0), seed=seed)
    rng, w = random.Random(seed), defaultdict(float)
    for _ in range(episodes):
        s = rng.choice(env.states)
        for _ in range(4 * n):
            acts = env.actions(s)
            a = rng.choice(acts) if rng.random() < eps else max(acts, key=lambda b: approx_q(w, s, b, n, goal, pits))
            s2, r = env.step(s, a)
            future = 0.0 if env.terminal(s2) else max(approx_q(w, s2, b, n, goal, pits) for b in env.actions(s2))
            diff = (r + gamma * future) - approx_q(w, s, a, n, goal, pits)
            for k, v in features(s, a, n, goal, pits).items():
                w[k] += alpha * diff * v                   # blame (or credit) the active features
            s = s2
            if env.terminal(s):
                break
    return dict(w)

def success_rate(w, n, goal, pits):
    """Follow the greedy policy from every non-terminal cell; count how many reach the goal."""
    ok, starts = 0, [(x, y) for x in range(n) for y in range(n) if (x, y) != goal and (x, y) not in pits]
    for s in starts:
        for _ in range(4 * n):
            a = max(ACTIONS, key=lambda b: approx_q(w, s, b, n, goal, pits))
            s = next_cell(s, a, n)                         # deterministic moves in this world
            if s == goal or s in pits:
                break
        ok += (s == goal)
    return ok, len(starts)

w = approx_q_learning(5, (4, 4), {(2, 2), (3, 1)}, episodes=300)
print("learned weights:", {k: round(v, 2) for k, v in w.items()})
for n, goal, pits in [(5, (4, 4), {(2, 2), (3, 1)}), (12, (0, 11), {(3, 3), (5, 8), (6, 9), (9, 2), (1, 10)})]:
    ok, total = success_rate(w, n, goal, pits)
    print(f"{n}x{n} grid: greedy policy reaches the goal from {ok}/{total} start cells "
          f"(a Q-table would need {4 * total} entries; we have {len(w)} weights)")
```

```text
learned weights: {'bias': 9.04, 'dist-to-goal/10': -15.22, 'moves-into-pit': -8.19}
5x5 grid: greedy policy reaches the goal from 20/22 start cells (a Q-table would need 88 entries; we have 3 weights)
12x12 grid: greedy policy reaches the goal from 129/138 start cells (a Q-table would need 552 entries; we have 3 weights)
```

### What just happened

Three numbers learned on a small 5×5 grid. Look at their signs: being farther from the goal makes
$Q$ lower (each extra step of distance costs about 1.5), and stepping into a pit is strongly negative
(worth about five extra steps of walking). Then we took those same three numbers to a 12×12 grid with a
different goal and different pits that the agent had *never seen*, and the greedy policy still walks to
the goal from 129 of 138 starts. A Q-table trained on the 5×5 grid would be useless there: it has no
entries for those states at all. That is generalization, the central idea of machine learning, and it is
why every large-scale RL system uses function approximation.

Now look at the failures, because they teach as much as the successes. On the 12×12 grid they are all in
column 6, which leads up into a dead end at (6,8): the pit (6,9) is above it and the pit (5,8) is to its
left, and those are exactly the two moves that reduce the distance to the goal at (0,11). The other two
moves increase the distance, so the agent steps back, then forward again, forever. On the 5×5 grid the
same thing happens at (2,1), boxed in by the pits (2,2) and (3,1). To escape a dead end you have to walk
*away* from the goal first, and a Q-function that only sees "distance after one step" simply cannot
express that. This is the warning label on function approximation: two situations with the same features
get the same Q-value, even if they are really very different. A better feature, say "shortest-path
distance avoiding pits", would fix it. Choosing features is where the
engineering lives (or, with deep RL, letting a neural network learn them). The formal justification for
the update is online least squares: it's a gradient-descent step on the squared error
$\tfrac12(\text{target}-Q(s,a))^2$.

<div class="algo" markdown="1">
**Algorithm card — Approximate (linear) Q-learning**

$$Q(s,a)=\sum_i w_if_i(s,a)$$

For each transition $(s,a,s',r)$:

$$\text{difference}=\big[r+\gamma\max_{a'}Q(s',a')\big]-Q(s,a)$$
$$w_i\leftarrow w_i+\alpha\cdot\text{difference}\cdot f_i(s,a)$$

(Exact Q-learning is the special case $Q(s,a)\leftarrow Q(s,a)+\alpha\cdot\text{difference}$.) Pros: tiny memory, generalizes to unseen states. Cons: states with equal features get equal values; convergence is no longer guaranteed in general.
</div>

## 9.7 Case studies: where this actually runs

The lecture closes with three case studies, and it's worth seeing how each one maps onto the MDP pieces
we've used all along: what is the state, the action, $T$, and $R$, and which of them the agent can see.

**Game playing (Atari).** State: the game screen, an 84×84 image. Actions: 18 joystick combinations.
$T$: the game code (hidden). $R$: the score (observed, but the function isn't known). The method: Q-learning
with a deep neural network as the function approximator and ε-greedy exploration. It is our Pacman setup,
scaled up.

**Robot locomotion.** State: camera images, joint angles, accelerometer readings: a continuous vector.
Actions: motor commands, also continuous. That breaks Q-learning's $\max_{a'}$, because you can't
enumerate infinitely many actions, so people use *policy search* methods (like PPO) or adapt Q-learning to
continuous actions. $T$ is the real world, and trial and error in the real world is slow and can break
the robot. So the standard trick is **sim-to-real**: learn in a physics simulator with lots of
randomization, then deploy on hardware. $R$ is hand-designed: stay upright, keep moving forward, don't
waste energy. Legged robots doing parkour (Cheng et al., 2023) were trained this way.

**Language assistants (RLHF).** First, train a large language model to imitate human-written text. Ask
it "What is the population of Cambridge?" and a human-like continuation might be "This question always
fascinated me!", which is plausible text but not helpful. So in step two we fine-tune with RL. State: the
words so far. Action: the next word (around 100,000 choices). $T$: trivial and known, just append the word.
$R$: the hard part. Humans rate completions (helpful answer +1, harmful answer −1), and since you can't ask
a human about every output, you learn a **reward model** $\hat R$ from those ratings and optimize against it
(a model-based flavour of RL). In practice the optimizer is usually a policy-search method such as PPO
(Ouyang et al., 2022).

<div class="world" markdown="1">
**Out in the world**

- **DeepMind's DQN (Mnih et al., Nature 2015)** — approximate Q-learning with a convolutional network learned dozens of Atari games from pixels and score alone.
- **Legged robots and dexterous hands** — locomotion controllers (e.g. extreme parkour on quadrupeds) and OpenAI's Rubik's-cube-solving robot hand were trained in simulation with heavy domain randomization, then transferred to hardware.
- **Tokamak plasma control (Degrave et al., Nature 2022)** — an RL policy trained in simulation controlled the magnetic coils that shape the plasma in a real fusion reactor.
- **Instruction-following language models (Ouyang et al., 2022)** — RL from human feedback with a learned reward model turned a text predictor into a helpful assistant; the same recipe underlies today's chat assistants.
</div>

## The whole chapter on one napkin

- RL = an MDP where you don't know $T$ or $R$; you learn from samples $(s,a,s',r)$.
- **Model-based:** count to estimate $\hat T,\hat R$, then solve the learned MDP.
- **Direct evaluation:** average the observed returns from each state. Simple, unbiased, slow; ignores state connections.
- **TD learning:** $V(s)\leftarrow(1-\alpha)V(s)+\alpha[r+\gamma V(s')]$. Learns every step, uses connections, but only evaluates a fixed policy.
- **Q-learning:** $Q(s,a)\leftarrow(1-\alpha)Q(s,a)+\alpha[r+\gamma\max_{a'}Q(s',a')]$. Off-policy: learns $Q^*$ even while acting randomly, given enough exploration and a decaying $\alpha$.
- **Exploration:** ε-greedy is simple but blind; exploration functions $f(u,n)=u+k/n$ explore what is still uncertain. Judge them by **regret**.
- **Approximate Q-learning:** $Q=\sum_iw_if_i$, $w_i\leftarrow w_i+\alpha\cdot\text{difference}\cdot f_i$. Generalizes to unseen states; states with equal features look identical.
- Real systems (Atari DQN, sim-to-real locomotion, RLHF with a learned reward model) are these same ideas plus neural networks.
