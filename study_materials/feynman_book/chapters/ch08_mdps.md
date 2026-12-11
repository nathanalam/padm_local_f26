# Chapter 8 — Deciding Under Uncertainty: Markov Decision Processes

Imagine you are driving a race car. Going fast earns you more points per lap, but it heats the engine.
A warm engine pushed hard might overheat, and then your race is over. You don't control *exactly* what
happens. Sometimes the engine stays cool when you floor it, sometimes it doesn't. What you control is
what you *try* to do, given where you are.

That's the new ingredient. In the search chapters, an action had one outcome. In the game chapter, the
outcome depended on an opponent or on dice, but we only planned for the current position. Now we want
something more ambitious: a rule that says what to do in *every* situation, chosen so that, averaged over
everything chance might do to us, we collect as much reward as possible. Planners call that rule a
**policy**, and the world it lives in a **Markov decision process**.

## 8.1 What an MDP is

An MDP has five parts. States $S$. Actions $A$. A **transition function** $T(s,a,s')=P(s'\mid s,a)$, the
probability that doing $a$ in $s$ lands you in $s'$ (people also call it the *model* or the *dynamics*).
A **reward function** $R(s,a,s')$. And a **discount** $\gamma$. "Markov" means the future depends only on
where you are now and what you do now, not on how you got here. This is the same assumption search made
about its successor function.

Let's write the race car down. Three states: cool, warm, overheated. Two actions: slow and fast. Going
slow earns +1; going fast earns +2; overheating costs −10 and ends the race.

```python
import numpy as np

# mdp[s][a] = list of (next_state, T(s,a,s'), R(s,a,s')).  A state with no actions is terminal.
RACING = {
    "cool":       {"slow": [("cool", 1.0, 1)],
                   "fast": [("cool", 0.5, 2), ("warm", 0.5, 2)]},
    "warm":       {"slow": [("cool", 0.5, 1), ("warm", 0.5, 1)],
                   "fast": [("overheated", 1.0, -10)]},
    "overheated": {},
}

def check_mdp(mdp):
    """Every action's outcome probabilities must sum to 1."""
    for s, acts in mdp.items():
        for a, outcomes in acts.items():
            assert abs(sum(p for _, p, _ in outcomes) - 1) < 1e-9, (s, a)
    return True

def discounted_return(rewards, gamma):
    """U([r0, r1, r2, ...]) = r0 + gamma*r1 + gamma^2*r2 + ..."""
    return sum(gamma ** t * r for t, r in enumerate(rewards))

print("racing MDP is well formed:", check_mdp(RACING))
print("U([1,2,3]) with gamma=0.5:", discounted_return([1, 2, 3], 0.5))
print("U([3,2,1]) with gamma=0.5:", discounted_return([3, 2, 1], 0.5))
```

```text
racing MDP is well formed: True
U([1,2,3]) with gamma=0.5: 2.75
U([3,2,1]) with gamma=0.5: 4.25
```

### What just happened

The dictionary *is* the MDP: for each state and action, a list of possible outcomes with probabilities
and rewards. Then we checked something that has nothing to do with the car: how much is a *sequence* of
rewards worth? We discount: a reward $t$ steps from now is multiplied by $\gamma^t$. With $\gamma=0.5$,
getting 3 first is worth more than getting 3 last ($3+1+0.25=4.25$ versus $1+1+0.75=2.75$). (One version
of the lecture slide prints 5.25 for the first sum; the arithmetic gives 4.25. Either way the order is the point.)

Why discount at all? Two reasons. A reward now is usually more certain and more useful than the same
reward later (think interest rates, or a robot whose battery might die). And mathematically, if the game
can go on forever, an undiscounted sum can be infinite; with $\gamma<1$ the sum is at most
$R_{\max}/(1-\gamma)$. The other ways out are a finite horizon (stop after $T$ steps; the best action then
depends on how much time is left) or an absorbing state that every policy eventually reaches, like
"overheated".

<div class="algo" markdown="1">
**Algorithm card — The MDP and its return**

MDP $=\langle S, A, T(s,a,s'), R(s,a,s'), \gamma\rangle$. A policy is $\pi: S\to A$.

$$U([r_0,r_1,r_2,\dots])=\sum_{t\ge 0}\gamma^t r_t \le \frac{R_{\max}}{1-\gamma}$$

Small $\gamma$ ⇒ short-sighted. Terminal (absorbing) states have $V=0$; their reward is collected on the transition *into* them.
</div>

## 8.2 The Bellman equation and value iteration

So what is a state *worth*? Call $V^*(s)$ the expected discounted reward you collect starting in $s$ and
acting optimally forever after. Picture the tree hanging below a state: you choose an action (a MAX node),
then nature chooses the outcome (a chance node), then you're in a new state, and the tree repeats. It is
exactly an expectimax tree! So:

$$V^*(s)=\max_a \sum_{s'} T(s,a,s')\,\big[R(s,a,s')+\gamma V^*(s')\big].$$

That's the **Bellman equation**. But it's circular: $V^*$ appears on both sides, and the tree is
infinite. Here's the trick. Define $V_k(s)$ = the best you can do if the game ends after $k$ more steps.
$V_0=0$ everywhere, because with no time left you get nothing. And if you know $V_k$ for every state, one
layer of expectimax gives you $V_{k+1}$. Repeat. That is **value iteration**.

```python
def q_value(mdp, s, a, V, gamma):
    """One-step lookahead: expected reward plus discounted value of where we land."""
    return sum(p * (r + gamma * V[s2]) for s2, p, r in mdp[s][a])

def bellman_backup(mdp, V, gamma):
    """One SYNCHRONOUS sweep: every new value is computed from the OLD dictionary V."""
    return {s: max((q_value(mdp, s, a, V, gamma) for a in mdp[s]), default=0.0) for s in mdp}

def value_iteration(mdp, gamma, tol=1e-10, max_iters=10_000):
    V = {s: 0.0 for s in mdp}                      # V_0 = 0
    for k in range(1, max_iters + 1):
        V_new = bellman_backup(mdp, V, gamma)
        delta = max(abs(V_new[s] - V[s]) for s in mdp)
        V = V_new
        if delta < tol:
            break
    return V, k

V = {s: 0.0 for s in RACING}
print("k   cool   warm   overheated   (gamma = 1)")
for k in range(4):
    print(f"{k}  {V['cool']:5.2f}  {V['warm']:5.2f}  {V['overheated']:5.2f}")
    V = bellman_backup(RACING, V, gamma=1.0)

V_star, iters = value_iteration(RACING, gamma=0.9)
print("gamma=0.9 converged after", iters, "sweeps:", {s: round(v, 3) for s, v in V_star.items()})
```

```text
k   cool   warm   overheated   (gamma = 1)
0   0.00   0.00   0.00
1   2.00   1.00   0.00
2   3.50   2.50   0.00
3   5.00   4.00   0.00
gamma=0.9 converged after 224 sweeps: {'cool': 15.5, 'warm': 14.5, 'overheated': 0.0}
```

### What just happened

Look at the $\gamma=1$ table. $V_1$: from cool, the best one-step reward is 2 (go fast); from warm it is 1
(go slow, because fast means −10). $V_2(\text{cool}) = 0.5(2+2)+0.5(2+1)=3.5$: go fast, and whichever
state you land in, you still have one step left worth $V_1$. Those are exactly the numbers on the lecture
slide. With $\gamma=1$ the values keep growing (the race never has to end), but with $\gamma=0.9$ they
settle down to fixed numbers. Value iteration has found $V^*$.

Each sweep looks at every state, every action, and every possible next state, so it costs $O(|S|^2|A|)$.
And notice the line in `bellman_backup`: the new dictionary is built entirely from the *old* one. That is
**synchronous** value iteration, and it is the convention this course uses. We'll see in a minute why it
matters.

<div class="algo" markdown="1">
**Algorithm card — Value iteration**

1. $V_0(s)=0$ for all $s$.
2. Repeat for every $s$ (using only $V_k$ on the right):
$$V_{k+1}(s)=\max_a\sum_{s'}T(s,a,s')\big[R(s,a,s')+\gamma V_k(s')\big]$$
3. Stop when $\max_s|V_{k+1}(s)-V_k(s)|$ is small.

$V_k$ = optimal value with $k$ steps left (= depth-$k$ expectimax). *Cost per sweep:* $O(|S|^2|A|)$. *Converges* to the unique $V^*$ for $\gamma<1$. The policy usually converges long before the values.
</div>

## 8.3 Gridworld: values, Q-values, and reading off a policy

Now the famous example from the lectures. A robot lives in a 4×3 grid with a wall in the middle. The top
right square is worth +1, the one below it −1; from those squares the only action is "exit", which
collects the reward and ends the episode. Movement is noisy: the robot goes where it intended 80% of the
time and slips to each side 10% of the time. Bumping into a wall means staying put.

```python
W, H = 4, 3
WALLS = {(1, 1)}
EXITS = {(3, 2): +1.0, (3, 1): -1.0}
MOVES = {"N": (0, 1), "S": (0, -1), "E": (1, 0), "W": (-1, 0)}
SIDES = {"N": "EW", "S": "EW", "E": "NS", "W": "NS"}         # the two slip directions

def gridworld(noise=0.2, living_reward=0.0):
    cells = [(x, y) for x in range(W) for y in range(H) if (x, y) not in WALLS]
    def step(c, d):                                        # where moving d from c ends up
        nxt = (c[0] + MOVES[d][0], c[1] + MOVES[d][1])
        ok = 0 <= nxt[0] < W and 0 <= nxt[1] < H and nxt not in WALLS
        return nxt if ok else c
    mdp = {"DONE": {}}                                     # terminal state, V = 0
    for c in cells:
        if c in EXITS:
            mdp[c] = {"exit": [("DONE", 1.0, EXITS[c])]}
            continue
        mdp[c] = {}
        for a in MOVES:
            probs = {}
            for d, p in [(a, 1 - noise)] + [(d, noise / 2) for d in SIDES[a]]:
                probs[step(c, d)] = probs.get(step(c, d), 0) + p
            mdp[c][a] = [(s2, p, living_reward) for s2, p in probs.items()]
    return mdp

def extract_policy(mdp, V, gamma):
    """Policy extraction: one-step lookahead (a mini-expectimax) using V."""
    return {s: max(mdp[s], key=lambda a: q_value(mdp, s, a, V, gamma)) for s in mdp if mdp[s]}

def show(V=None, pi=None):
    arrows = {"N": "^", "S": "v", "E": ">", "W": "<", "exit": "X"}
    for y in reversed(range(H)):
        row = []
        for x in range(W):
            c = (x, y)
            if c in WALLS: row.append("  ####" if V else "#")
            elif V: row.append(f"{V[c]:6.2f}")
            else: row.append(arrows[pi[c]])
        print(" ".join(row))

grid = gridworld(noise=0.2, living_reward=0.0)
V_grid, k = value_iteration(grid, gamma=0.9)
pi_grid = extract_policy(grid, V_grid, gamma=0.9)
print(f"V* (gamma=0.9, noise=0.2, living reward 0), {k} sweeps:")
show(V=V_grid)
print("optimal policy:")
show(pi=pi_grid)
```

```text
V* (gamma=0.9, noise=0.2, living reward 0), 35 sweeps:
  0.64   0.74   0.85   1.00
  0.57   ####   0.57  -1.00
  0.49   0.43   0.48   0.28
optimal policy:
> > > X
^ # ^ X
^ < ^ <
```

### What just happened

These are the numbers from the lecture slides: 0.64, 0.74, 0.85 along the top, 0.49 at the start in the
bottom-left. (Coordinates are (x, y) with (0,0) at the bottom-left.) Now look at the arrows, because they
are more interesting than they first appear. The square (2,1), right next to the −1 pit, says `^`: go up,
toward the +1 row and away from the pit. The bottom-right square (3,0), directly below the pit, says `<`.
And (1,0) also says `<`: from there the robot goes *back* toward the start and takes the long way up the
left side, rather than squeezing past the pit. Is that cowardice or wisdom? Don't argue about it; compute
the Q-values. That's the right way to settle such questions.

How did we get the arrows? That's **policy extraction**: for each state, do one step of expectimax using
$V^*$ and take the best action. Note that it needs $T$ and $R$. If instead we had stored **Q-values**,
$Q^*(s,a)$ = the value of doing $a$ in $s$ and acting optimally afterwards, picking the action would be a
plain $\arg\max$, with no model needed. Let's compute them directly with Q-value iteration.

```python
def q_value_iteration(mdp, gamma, sweeps):
    Q = {s: {a: 0.0 for a in mdp[s]} for s in mdp}
    for _ in range(sweeps):
        V_old = {s: max(Q[s].values(), default=0.0) for s in mdp}   # max_a' Q_k(s', a')
        Q = {s: {a: q_value(mdp, s, a, V_old, gamma) for a in mdp[s]} for s in mdp}
    return Q

Q = q_value_iteration(grid, gamma=0.9, sweeps=200)
for c in [(3, 0), (2, 1), (0, 0)]:
    qs = "  ".join(f"{a}:{q:+.3f}" for a, q in Q[c].items())
    print(f"Q*{c}: {qs}  -> argmax {max(Q[c], key=Q[c].get)}")
print("argmax Q agrees with extracted policy everywhere:",
      all(max(Q[s], key=Q[s].get) == pi_grid[s] for s in pi_grid))
```

```text
Q*(3, 0): N:-0.652  S:+0.267  E:+0.135  W:+0.277  -> argmax W
Q*(2, 1): N:+0.572  S:+0.304  E:-0.601  W:+0.531  -> argmax N
Q*(0, 0): N:+0.491  S:+0.436  E:+0.405  W:+0.448  -> argmax N
argmax Q agrees with extracted policy everywhere: True
```

At (3,0), North is a disaster (−0.65): 80% of the time it walks into the pit. The real contest is
between West (+0.277) and South (+0.267). South is perfectly safe: it bumps into the wall and stays put
80% of the time, and can never reach the pit. West makes progress but slips North into the pit 10% of the
time. West wins, barely, because with $\gamma=0.9$ waiting around is not free either. At (2,1) East
(into the pit) is terrible and North narrowly beats West. The robot is not just greedy for the goal; it is
weighing every possible slip against the cost of delay.

<div class="algo" markdown="1">
**Algorithm card — Q-values and policy extraction**

$$Q^*(s,a)=\sum_{s'}T(s,a,s')\big[R(s,a,s')+\gamma V^*(s')\big],\qquad V^*(s)=\max_a Q^*(s,a)$$

$$Q_{k+1}(s,a)=\sum_{s'}T(s,a,s')\big[R(s,a,s')+\gamma\max_{a'}Q_k(s',a')\big]$$

Policy extraction from values (needs $T,R$): $\pi^*(s)=\arg\max_a\sum_{s'}T\,[R+\gamma V^*(s')]$. From Q-values (no model): $\pi^*(s)=\arg\max_a Q^*(s,a)$.
</div>

<div class="world" markdown="1">
**Out in the world**

- **Inventory and supply chains** — "how much stock to reorder given today's inventory and random demand" is a textbook MDP solved with value iteration.
- **Robot navigation with slip** — planetary rovers and warehouse robots plan with stochastic motion models so they keep a margin from hazards, exactly like the gridworld robot avoiding the pit.
- **Healthcare treatment policies** — MDPs model sequential treatment decisions (when to start a drug, when to transplant) with uncertain patient responses.
</div>

## 8.4 Synchronous, please

Here's a trap that costs people points every year. In `bellman_backup` we built a *new* dictionary from
the old one. What if, to save memory, you update `V[s]` in place, so that states processed later in the
sweep see the new values of states processed earlier? Watch what happens in the first sweep.

```python
def in_place_sweep(mdp, V, gamma, order):
    V = dict(V)
    for s in order:                     # later states see values updated earlier in this sweep
        V[s] = max((q_value(mdp, s, a, V, gamma) for a in mdp[s]), default=0.0)
    return V

V0 = {s: 0.0 for s in grid}
order = sorted((s for s in grid if s != "DONE"), key=lambda c: (-c[0], -c[1])) + ["DONE"]
print("synchronous V_1:"); show(V=bellman_backup(grid, V0, 0.9))
print("in-place after one sweep (right-to-left order):"); show(V=in_place_sweep(grid, V0, 0.9, order))
```

```text
synchronous V_1:
  0.00   0.00   0.00   1.00
  0.00   ####   0.00  -1.00
  0.00   0.00   0.00   0.00
in-place after one sweep (right-to-left order):
  0.37   0.52   0.72   1.00
  0.27   ####   0.43  -1.00
  0.21   0.22   0.31   0.00
```

Synchronous $V_1$ is honest: with one step left, only the exit squares are worth anything, because only
there can you collect a reward in one step. The in-place sweep has already smeared value across the board,
because each square looked at neighbors that had *just* been updated. In-place updating still converges
to $V^*$ (it is a perfectly good algorithm, sometimes faster), but its intermediate numbers are not $V_k$.
On an exam, "compute $V_2$" means synchronous.

<div class="trap" markdown="1">
**Watch out (exam traps)**

- Synchronous VI: every value on the right-hand side is $V_k$. Never plug in a $V_{k+1}$ you just computed.
- The first sweep only "sees" one-step rewards: $V_1(s)=\max_a\sum_{s'}T\,R$.
- Terminal states have value 0; in gridworld the exit reward is collected by the exit action.
</div>

## 8.5 Evaluating a fixed policy

Suppose someone hands you a policy, maybe a bad one, and asks: how good is it? Now there's no max. In each
state there is exactly one action, so the expectimax tree becomes a plain chance tree:

$$V^\pi(s)=\sum_{s'}T(s,\pi(s),s')\big[R(s,\pi(s),s')+\gamma V^\pi(s')\big].$$

You can iterate that just like value iteration (each sweep costs $O(|S|^2)$, since there's one action per
state). But look at it again. Without the max, it is a set of *linear* equations, one per state. So you
can just solve them.

```python
def policy_evaluation_iterative(mdp, pi, gamma, sweeps):
    V = {s: 0.0 for s in mdp}
    for _ in range(sweeps):
        V = {s: q_value(mdp, s, pi[s], V, gamma) if s in pi else 0.0 for s in mdp}
    return V

def policy_evaluation_exact(mdp, pi, gamma):
    """Solve (I - gamma * T_pi) V = R_pi, where R_pi(s) = sum_s' T(s,pi(s),s') R(s,pi(s),s')."""
    states = list(mdp)
    idx = {s: i for i, s in enumerate(states)}
    T_pi = np.zeros((len(states), len(states)))
    R_pi = np.zeros(len(states))
    for s in pi:
        for s2, p, r in mdp[s][pi[s]]:
            T_pi[idx[s], idx[s2]] += p
            R_pi[idx[s]] += p * r
    V = np.linalg.solve(np.eye(len(states)) - gamma * T_pi, R_pi)
    return {s: V[idx[s]] for s in states}

# A naive policy: always head East (and exit when you can).
east = {s: ("exit" if "exit" in grid[s] else "E") for s in grid if grid[s]}
for sweeps in [1, 5, 50]:
    print(f"iterative, {sweeps:2d} sweeps:", round(policy_evaluation_iterative(grid, east, 0.9, sweeps)[(0, 0)], 4))
V_east = policy_evaluation_exact(grid, east, 0.9)
print("exact linear solve      :", round(V_east[(0, 0)], 4))
print("V^east for the whole grid:"); show(V=V_east)
```

```text
iterative,  1 sweeps: 0.0
iterative,  5 sweeps: -0.0672
iterative, 50 sweeps: -0.3015
exact linear solve      : -0.3015
V^east for the whole grid:
  0.51   0.63   0.72   1.00
  0.07   ####  -0.69  -1.00
 -0.30  -0.39  -0.44  -0.47
```

### What just happened

The iterative version creeps toward the answer (after 50 sweeps it agrees to four digits), and the linear
solve jumps straight there. The "always East" policy is worth −0.30 at the start, against +0.49 for the
optimal policy. The square (2,1) is worth −0.69 under it: marching East from there drives into the −1 pit
80% of the time. And the whole bottom row inherits that misery, because East along the bottom ends at
(3,0), and East from (3,0) bumps the wall until a slip carries the robot North into the pit. The
linear solve costs $O(|S|^3)$, which is great for small problems and hopeless for millions of states,
where the iterative sweeps win.

<div class="algo" markdown="1">
**Algorithm card — Policy evaluation**

Iterative ($O(|S|^2)$ per sweep):
$$V^\pi_{k+1}(s)=\sum_{s'}T(s,\pi(s),s')\big[R(s,\pi(s),s')+\gamma V^\pi_k(s')\big]$$

Exact ($O(|S|^3)$): $V^\pi = R^\pi + \gamma T^\pi V^\pi \iff (I-\gamma T^\pi)V^\pi = R^\pi$.
</div>

## 8.6 Policy iteration

Value iteration has an inefficiency. Every sweep takes a max over all actions in every state, but the
argmax rarely changes. The policy often stops changing long before the values do. So here's another
plan: fix a policy, evaluate it exactly, then improve it by one-step lookahead, and repeat. Each round the
policy gets better (or stays the same, and then we're done).

```python
def policy_iteration(mdp, gamma, pi0):
    pi, rounds = dict(pi0), 0
    while True:
        rounds += 1
        V = policy_evaluation_exact(mdp, pi, gamma)           # 1. evaluate
        new_pi = extract_policy(mdp, V, gamma)                # 2. improve (greedy one-step lookahead)
        changed = sum(new_pi[s] != pi[s] for s in pi)
        print(f"round {rounds}: V(start)={V[(0, 0)]:.4f}, actions changed: {changed}")
        if changed == 0:
            return pi, V
        pi = new_pi

pi_pi, V_pi = policy_iteration(grid, 0.9, east)
print("same policy as value iteration:", pi_pi == pi_grid)
```

```text
round 1: V(start)=-0.3015, actions changed: 6
round 2: V(start)=0.4907, actions changed: 2
round 3: V(start)=0.4907, actions changed: 0
same policy as value iteration: True
```

Three rounds (the third just confirms nothing changes), and policy iteration lands on the same optimal
policy that value iteration needed 35 sweeps to pin down to $10^{-10}$. Each round is more expensive (a full evaluation), but there are few rounds,
and there can only be finitely many, because there are only $|A|^{|S|}$ policies and we never revisit one.

<div class="algo" markdown="1">
**Algorithm card — Policy iteration**

1. Start with any policy $\pi_0$.
2. **Evaluate:** compute $V^{\pi_i}$ (iterate or solve the linear system).
3. **Improve:** $\pi_{i+1}(s)=\arg\max_a\sum_{s'}T(s,a,s')\big[R(s,a,s')+\gamma V^{\pi_i}(s')\big]$.
4. Stop when $\pi_{i+1}=\pi_i$; it is optimal.

Terminates in at most $|A|^{|S|}$ rounds; fewer but costlier rounds than VI. Both VI and PI compute $V^*$ and $\pi^*$.
</div>

<div class="world" markdown="1">
**Out in the world**

- **Fleet and machine maintenance** — "repair now or keep running" policies for engines, pumps and bridges are classic MDPs where policy iteration on a few hundred condition states converges in a handful of rounds.
- **Queueing and call-center staffing** — admission and routing policies are often found by policy iteration, since evaluating a fixed routing rule is just a linear solve.
- **Policy evaluation as a product question** — "how good is our current rule?" (a fixed policy) is often asked before "what is the best rule?"; that is exactly $V^\pi$.
</div>

## 8.7 Why value iteration converges

Here's the argument from lecture, and it's lovely. $V_k$ and $V_{k+1}$ are depth-$k$ and depth-$(k+1)$
expectimax trees. They are identical except at the bottom layer, where $V_{k+1}$ has real rewards and
$V_k$ has zeros. That bottom layer is $k$ steps down, so it is discounted by $\gamma^k$. Hence
$|V_{k+1}-V_k|\le\gamma^k R_{\max}$, which shrinks to zero. The fancy way to say it: the Bellman update is
a **contraction** in the max norm. Apply it to any two value functions and their distance shrinks by at
least a factor $\gamma$.

```python
def bellman_residuals(mdp, gamma, n):
    V, out = {s: 0.0 for s in mdp}, []
    for _ in range(n):
        V_new = bellman_backup(mdp, V, gamma)
        out.append(max(abs(V_new[s] - V[s]) for s in mdp))
        V = V_new
    return out

res = bellman_residuals(grid, 0.9, 40)
for k in [5, 10, 20, 30, 39]:
    print(f"k={k:2d}  ||V_k+1 - V_k|| = {res[k]:.2e}   ratio to previous = {res[k] / res[k-1]:.3f}")

# When does the greedy policy stop changing, versus when do the values settle?
V, last_change, prev = {s: 0.0 for s in grid}, 0, None
for k in range(1, 200):
    V = bellman_backup(grid, V, 0.9)
    pol = extract_policy(grid, V, 0.9)
    if pol != prev:
        last_change, prev = k, pol
print(f"greedy policy last changed at sweep {last_change}; values needed {value_iteration(grid, 0.9)[1]} sweeps for 1e-10")
```

```text
k= 5  ||V_k+1 - V_k|| = 2.13e-01   ratio to previous = 0.794
k=10  ||V_k+1 - V_k|| = 7.83e-03   ratio to previous = 0.447
k=20  ||V_k+1 - V_k|| = 1.01e-05   ratio to previous = 0.441
k=30  ||V_k+1 - V_k|| = 1.95e-09   ratio to previous = 0.417
k=39  ||V_k+1 - V_k|| = 6.64e-13   ratio to previous = 0.409
greedy policy last changed at sweep 10; values needed 35 sweeps for 1e-10
```

The ratio column never exceeds $\gamma=0.9$; here it is even better, around 0.4, because a lot of
probability drains out through the exits every step. And the greedy policy was final after 10 sweeps,
while the values kept polishing digits until sweep 35. That's why, in practice, you can often stop value iteration
early and still have the optimal policy. A standard stopping rule: if $\|V_{k+1}-V_k\|<\epsilon(1-\gamma)/\gamma$,
then $\|V_{k+1}-V^*\|<\epsilon$.

## 8.8 The knobs: discount and living reward

The policy is not a property of the grid alone. It depends on $\gamma$ and on the reward you get (or pay)
for each step you're still alive. Let's turn the knobs.

```python
def policy_rows(noise, living, gamma):
    mdp = gridworld(noise=noise, living_reward=living)
    V, _ = value_iteration(mdp, gamma)
    pi = extract_policy(mdp, V, gamma)
    arrows = {"N": "^", "S": "v", "E": ">", "W": "<", "exit": "X"}
    return ["".join("#" if (x, y) in WALLS else arrows[pi[(x, y)]] for x in range(W)) for y in reversed(range(H))]

settings = [(0.2, 0.0, 0.9), (0.2, -0.04, 0.9), (0.2, -0.4, 0.9), (0.2, -2.0, 0.9), (0.2, 0.0, 0.1), (0.0, 0.0, 0.9)]
cols = [policy_rows(*st) for st in settings]
print(" ".join(f"n={n},r={r},g={g}".ljust(20) for n, r, g in settings).rstrip())
for row in range(H):
    print(" ".join(c[row].ljust(20) for c in cols).rstrip())
```

```text
n=0.2,r=0.0,g=0.9    n=0.2,r=-0.04,g=0.9  n=0.2,r=-0.4,g=0.9   n=0.2,r=-2.0,g=0.9   n=0.2,r=0.0,g=0.1    n=0.0,r=0.0,g=0.9
>>>X                 >>>X                 >>>X                 >>>X                 >>>X                 >>>X
^#^X                 ^#^X                 ^#^X                 ^#>X                 ^#<X                 ^#^X
^<^<                 ^>^<                 ^>^<                 >>>^                 ^>^v                 ^>^<
```

### What just happened

Read the columns left to right (each is a 4×3 grid, top row first). With no living reward, the square
(1,0) points `<`: the robot takes the long, safe way up the left side. A small cost per step (−0.04) flips
(1,0) to `>`: now it is worth taking the shorter route right past the pit. At −0.4 the picture is the
same here. At −2, life is so painful that the robot dives into the pit: (2,1) points `>` and (3,0) points
`^`, both straight into −1, because ending the episode at −1 beats paying −2 per step to walk around.
With $\gamma=0.1$ the robot is short-sighted: the +1 is too many steps away to matter much, so near the pit
the only thing it cares about is not falling in ((2,1) goes `<`, and (3,0) goes `v`, harmlessly into the
wall). And with no noise the shortcut past the pit is perfectly safe, so the robot takes it.

<div class="trap" markdown="1">
**Watch out (exam traps)**

- Small $\gamma$ ⇒ short horizon; a negative living reward ⇒ the agent hurries (and may prefer a bad exit to living).
- For $\gamma<1$ the Bellman update is a $\gamma$-contraction: VI converges to the *unique* $V^*$ from any start.
- The greedy policy usually converges before the values do.
- Value iteration and policy iteration are *planning*: they need $T$ and $R$. Handed only samples $(s,a,s',r)$ and no model, you cannot run them "exactly" (Recitation 8 asks this); you need the RL methods of Chapter 9.
- If a commanded action is executed stochastically ("rebel drone"), $V^\pi(s)=\sum_a P(a\mid s,\pi(s))\sum_{s'}T(s,a,s')[R+\gamma V^\pi(s')]$. The effect is not guaranteed either way: noise can help a bad policy and hurt an optimal one.
</div>

## 8.9 An exam-style chain, and the self-loop trick

The Fall 2025 exam had a lovely little MDP. You are at level L1 of a game. You can **Quit** (reward 0,
game over) or **Play**. Each time you play, you lose with probability $p$ (reward −1, game over);
otherwise you advance a level. Winning from L3 gives +1. Only L1 lets you quit. With $p=0.1$ and
$\gamma=0.5$, should you play?

```python
def chain_mdp(p):
    return {
        "L1": {"quit": [("Exit", 1.0, 0.0)],
               "play": [("L2", 1 - p, 0.0), ("Exit", p, -1.0)]},
        "L2": {"play": [("L3", 1 - p, 0.0), ("Exit", p, -1.0)]},
        "L3": {"play": [("W", 1 - p, 1.0), ("Exit", p, -1.0)]},
        "W": {}, "Exit": {},
    }

chain = chain_mdp(0.1)
V1 = bellman_backup(chain, {s: 0.0 for s in chain}, 0.5)
print("one sweep, V_1:", {s: round(V1[s], 3) for s in ["L1", "L2", "L3"]})
Vc, _ = value_iteration(chain, 0.5)
print("V*:", {s: round(Vc[s], 3) for s in ["L1", "L2", "L3"]},
      "| best at L1:", extract_policy(chain, Vc, 0.5)["L1"])

def q_play_L1(p, g):                 # the symbolic answer: g^2 (1-p)^2 (1-2p) - g (1-p) p - p
    return g**2 * (1 - p)**2 * (1 - 2*p) - g * (1 - p) * p - p

for g in [0.2, 0.4, 0.5, 0.6, 0.8]:
    print(f"p=0.1, gamma={g}: Q(L1,play)={q_play_L1(0.1, g):+.4f} -> {'play' if q_play_L1(0.1, g) > 0 else 'quit'}")
print("quit iff p >", [p for p in np.arange(0.05, 0.41, 0.001) if q_play_L1(p, 0.5) < 0][0].round(3), "(gamma=0.5)")
```

```text
one sweep, V_1: {'L1': 0.0, 'L2': -0.1, 'L3': 0.8}
V*: {'L1': 0.017, 'L2': 0.26, 'L3': 0.8} | best at L1: play
p=0.1, gamma=0.2: Q(L1,play)=-0.0921 -> quit
p=0.1, gamma=0.4: Q(L1,play)=-0.0323 -> quit
p=0.1, gamma=0.5: Q(L1,play)=+0.0170 -> play
p=0.1, gamma=0.6: Q(L1,play)=+0.0793 -> play
p=0.1, gamma=0.8: Q(L1,play)=+0.2427 -> play
quit iff p > 0.108 (gamma=0.5)
```

### What just happened

One synchronous sweep gives $V_1$: L3 can win right away ($0.9\cdot 1+0.1\cdot(-1)=0.8$), L2 can only
lose in one step ($-0.1$), and L1 quits (0 beats $-0.1$). Then solve backward, because the chain has no
loops: $V^*(L3)=1-2p=0.8$, $V^*(L2)=(1-p)\gamma V^*(L3)-p=0.26$, $V^*(L1)=\max(0,(1-p)\gamma V^*(L2)-p)=0.017$.
Barely positive: play, but only just. The symbolic $Q(L1,\text{play})$ tells you the whole story at once:
with $p=0.1$ you should quit when $\gamma<0.468$, and with $\gamma=0.5$ you should quit when $p>0.108$.
Method for the exam: write $Q(\text{play})$ symbolically, then plug in each option.

What if there *is* a loop? Say from state $s$ an action succeeds with probability 0.3 (reward +10, done)
and otherwise leaves you where you were, with $\gamma=0.9$. The Bellman equation is

$$x = 0.3\cdot 10 + 0.7\cdot 0.9\,x .$$

That's the **self-loop trick**: an equation of the form $x=a+px$ solves to $x=a/(1-p)$.

```python
retry = {"s": {"try": [("done", 0.3, 10.0), ("s", 0.7, 0.0)]}, "done": {}}
closed_form = (0.3 * 10) / (1 - 0.7 * 0.9)
V_retry, k = value_iteration(retry, 0.9)
print(f"closed form a/(1-p) = {closed_form:.4f};  value iteration = {V_retry['s']:.4f} after {k} sweeps")
```

```text
closed form a/(1-p) = 8.1081;  value iteration = 8.1081 after 54 sweeps
```

Value iteration needed 54 sweeps to agree with what one line of algebra gave us. On an
exam, always look for the self-loop. (Another case from the F24 exam: hovering at D with
$V(D)=0.8V(S)+0.2V(D)$ just means $V(D)=V(S)$.)

<div class="world" markdown="1">
**Out in the world**

- **Game-show and gambling decisions** — "quit or keep playing" problems like this chain are optimal-stopping MDPs; the same math prices American options in finance.
- **Retry policies in networking and robotics** — a grasp or a packet that succeeds with probability $q$ per attempt is exactly the self-loop $x=a+(1-q)\gamma x$.
- **Medical decision analysis** — "treat now or wait another month" chains are modeled as small MDPs and solved by backward induction.
</div>

## The whole chapter on one napkin

- An MDP is $\langle S,A,T,R,\gamma\rangle$; the answer is a policy $\pi:S\to A$, not a plan.
- Return $=\sum_t\gamma^t r_t$. Small $\gamma$ = short-sighted; negative living reward = hurry.
- Bellman: $V^*(s)=\max_a\sum_{s'}T[R+\gamma V^*(s')]$ and $Q^*(s,a)=\sum_{s'}T[R+\gamma\max_{a'}Q^*(s',a')]$.
- Value iteration: start at 0, apply the Bellman update **synchronously**; $V_k$ = best value with $k$ steps left. $O(|S|^2|A|)$ per sweep.
- Policy evaluation: same update without the max ($O(|S|^2)$ per sweep), or solve $(I-\gamma T^\pi)V=R^\pi$ ($O(|S|^3)$).
- Policy extraction needs $T,R$ from $V$; from $Q$ it's just an argmax.
- Policy iteration: evaluate, improve greedily, repeat; few rounds, each costly; ends at $\pi^*$.
- Convergence: the Bellman update is a $\gamma$-contraction; the policy settles before the values.
- Self-loop: $x=a+px \Rightarrow x=a/(1-p)$. Chains without loops: solve backward.
