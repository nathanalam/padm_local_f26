# Chapter 11 — When Exact Is Too Expensive: Approximate Inference by Sampling

Here's a question. You've written two programs that play Monopoly, A and B. What is the probability that A wins?

In principle the answer is a sum. Let $s$ be the whole sequence of dice rolls and Chance cards in a game. Given $s$, the game is completely determined, so A either wins or doesn't, $V(s) \in \{0, 1\}$. The probability A wins is $\sum_s P(s)\,V(s)$. Now try to compute it. The number of possible sequences is, for all practical purposes, infinite. Variable elimination won't help you here.

What would you actually do? You'd play a hundred games and count. If A won 63 of them, you'd say "about 0.63." You wouldn't feel any shame about it either. That's the whole idea of this chapter: **when you can't sum over all the possibilities, sample some of them and count.** It's called the *Monte Carlo* method, after the casino. (The joke in lecture is that Monte Carlo is also "an algorithm that has some probability of producing an incorrect answer." Both are true.)

The last chapter ended with bad news: exact inference in Bayes' nets is NP-hard, and VE can blow up. Sampling is the escape hatch. It is simple, it uses very little memory, and it works on giant models. The price is that the answer is only approximately right, and how approximate depends on how cleverly you sample. We'll build four samplers, each fixing a flaw of the one before, all on the same burglar alarm network so you can watch them compete against the exact answer $P(+b \mid +j, +m) = 0.2842$.

## Sampling from a Bayes' net: prior sampling

### The puzzle

How does a computer roll a loaded die? It only has `random()`, which gives a number $u$ uniform on $[0, 1)$. The trick is to chop $[0,1)$ into pieces, one per outcome, with lengths equal to the probabilities. If red has probability $0.6$, green $0.1$, blue $0.3$, then $u < 0.6$ means red, $0.6 \le u < 0.7$ means green, and the rest is blue. The die lands where $u$ lands.

Now, a Bayes' net is a *recipe* for generating the world, if you read it top to bottom. Nature first decides whether there's a burglary (roll a die with $P(B)$). Then whether there's an earthquake. Then, *knowing those*, whether the alarm sounds: roll the die from the row $P(A \mid b, e)$ for the values you already rolled. Then John, then Mary. Walk the nodes in *topological order* (parents before children), sample each from its CPT given the parents' sampled values, and you have one complete possible world. This is *prior sampling*, sometimes called forward sampling or ancestral sampling.

### The code

```python
import random

# The alarm network as plain dictionaries: P(+X | parent values).  True = "+".
PARENTS = {"B": (), "E": (), "A": ("B", "E"), "J": ("A",), "M": ("A",)}
P_TRUE = {"B": {(): 0.001}, "E": {(): 0.002},
          "A": {(True, True): 0.95, (True, False): 0.94,
                (False, True): 0.29, (False, False): 0.001},
          "J": {(True,): 0.90, (False,): 0.05},
          "M": {(True,): 0.70, (False,): 0.01}}
ORDER = ["B", "E", "A", "J", "M"]                     # a topological order
CHILDREN = {v: [c for c in ORDER if v in PARENTS[c]] for v in ORDER}

def p_value(var, val, x):
    """P(var = val | parents' values in assignment x)."""
    pt = P_TRUE[var][tuple(x[p] for p in PARENTS[var])]
    return pt if val else 1.0 - pt

def exact(query, evidence):
    """Exact P(+query | evidence) by brute-force enumeration of all 32 worlds."""
    num = den = 0.0
    for bits in range(2 ** len(ORDER)):
        x = {v: bool(bits >> i & 1) for i, v in enumerate(ORDER)}
        if any(x[v] != val for v, val in evidence.items()):
            continue
        p = 1.0
        for v in ORDER:
            p *= p_value(v, x[v], x)
        den += p
        num += p if x[query] else 0.0
    return num / den

def sample_discrete(dist, rng):
    """Roll a loaded die: find which sub-interval of [0,1) the uniform u lands in."""
    u, cum = rng.random(), 0.0
    for outcome, p in dist.items():
        cum += p
        if u < cum:
            return outcome
    return outcome                                   # guard against round-off

def prior_sample(rng):
    """One complete world, sampling each variable given its already-sampled parents."""
    x = {}
    for v in ORDER:
        x[v] = rng.random() < p_value(v, True, x)
    return x

rng = random.Random(0)
die = {"red": 0.6, "green": 0.1, "blue": 0.3}
print("8 die rolls:", [sample_discrete(die, rng) for _ in range(8)])
fmt = lambda x: ",".join(("+" if x[v] else "-") + v.lower() for v in ORDER)
print("3 prior samples:", [fmt(prior_sample(rng)) for _ in range(3)])

N = 200_000
samples = [prior_sample(rng) for _ in range(N)]
for var in ["A", "J"]:
    est = sum(s[var] for s in samples) / N
    print(f"P(+{var.lower()}): estimate {est:.5f}   exact {exact(var, {}):.5f}")
with_ja = [s for s in samples if s["J"] and s["M"]]
print(f"samples with +j,+m: {len(with_ja)} of {N}   exact P(+j,+m) = "
      f"{exact('J', {}) * exact('M', {'J': True}):.5f}")
```

```text
8 die rolls: ['blue', 'blue', 'red', 'red', 'red', 'red', 'blue', 'red']
3 prior samples: ['-b,-e,-a,-j,-m', '-b,-e,-a,-j,-m', '-b,-e,-a,-j,-m']
P(+a): estimate 0.00251   exact 0.00252
P(+j): estimate 0.05228   exact 0.05214
samples with +j,+m: 451 of 200000   exact P(+j,+m) = 0.00208
```

### What just happened

The die rolls look like a die with a heavy red side, as they should. The prior samples are mostly boring worlds: no burglar, no quake, no alarm, nobody calls. That is exactly what the alarm network believes about a typical day.

Why does counting work? Each sample is produced with probability equal to the product of the CPT entries we rolled through, which is exactly the Bayes' net's joint:

$$S_{PS}(x_1, \ldots, x_n) = \prod_i P(x_i \mid \text{parents}(X_i)) = P(x_1, \ldots, x_n).$$

So if $N_{PS}(x)$ counts how many times world $x$ shows up, then $N_{PS}(x)/N \to P(x)$ as $N \to \infty$. An estimator that converges to the right answer in the limit is called *consistent*. Our estimate of $P(+a)$ is within a few ten-thousandths of exact.

But look at the last line. We want $P(B \mid +j, +m)$, and of 200,000 samples only a few hundred had both neighbors calling. Prior sampling gives you the *joint*. We usually want a *conditional*, and samples that disagree with the evidence are useless for that. Hold on to that number; it's the problem the next three algorithms attack.

<div class="algo" markdown="1">
**Algorithm card — Prior sampling**

1. For $i = 1, \ldots, n$ in topological order: sample $x_i \sim P(X_i \mid \text{parents}(X_i))$.
2. Return $(x_1, \ldots, x_n)$. Repeat $N$ times; estimate $\hat P(x) = N_{PS}(x)/N$.

$$S_{PS}(x_1..x_n) = \prod_{i} P(x_i \mid \text{parents}(X_i)) = P(x_1..x_n), \qquad \lim_{N\to\infty} \frac{N_{PS}(x)}{N} = P(x)$$

*Consistent:* yes, for the joint and anything computed from it. *Cost:* $O(n)$ per sample, $O(n)$ memory. *Weakness:* says nothing efficient about $P(Q\mid e)$ when $e$ is rare.
</div>

<div class="world" markdown="1">
**Out in the world**

- **Monte Carlo simulation in engineering** — reliability engineers estimate failure probabilities of complex systems by forward-simulating random component failures, a prior sampler over a fault model.
- **Generative models** — sampling an image from a modern autoregressive model is ancestral sampling: each piece is drawn conditioned on the pieces already generated.
- **Sports and election forecasting** — forecasters simulate a season or an election thousands of times from a probabilistic model and report the fraction of simulations in which each outcome happens.
</div>

## Rejection sampling

### The puzzle

The obvious fix: if we want $P(B \mid +j, +m)$, just throw away every sample that doesn't have $+j, +m$, and count $B$ among the survivors. That's *rejection sampling*. Even better, we can throw a sample away *early*: the moment we sample $J = -j$, there's no point sampling $M$.

It's correct (consistent), because the surviving samples are distributed exactly according to $P(\text{everything} \mid e)$: we're just doing the select-and-normalize trick from Chapter 10 with counts instead of probabilities. The trouble is efficiency. On average, a fraction $P(e)$ of the samples survive. If the evidence is rare, almost everything is thrown away.

### The code

```python
def rejection_sample(evidence, rng):
    """Prior-sample in topological order; give up as soon as evidence is contradicted."""
    x = {}
    for v in ORDER:
        x[v] = rng.random() < p_value(v, True, x)
        if v in evidence and x[v] != evidence[v]:
            return None                              # reject: no sample this cycle
    return x

def rejection_estimate(query, evidence, N, rng):
    kept = [s for s in (rejection_sample(evidence, rng) for _ in range(N)) if s is not None]
    est = sum(s[query] for s in kept) / len(kept) if kept else float("nan")
    return est, len(kept)

rng = random.Random(1)
EV = {"J": True, "M": True}
print(f"exact P(+b | +j,+m) = {exact('B', EV):.4f}")
for N in [1_000, 10_000, 100_000]:
    est, kept = rejection_estimate("B", EV, N, rng)
    print(f"N={N:>7}: kept {kept:4d} ({kept / N:.3%})  estimate {est:.4f}")
est, kept = rejection_estimate("J", {"B": True}, 100_000, rng)
print(f"P(+j | +b): kept {kept} of 100000, estimate {est:.4f}, exact {exact('J', {'B': True}):.4f}")
```

```text
exact P(+b | +j,+m) = 0.2842
N=   1000: kept    3 (0.300%)  estimate 0.0000
N=  10000: kept   27 (0.270%)  estimate 0.3333
N= 100000: kept  185 (0.185%)  estimate 0.2919
P(+j | +b): kept 92 of 100000, estimate 0.7717, exact 0.8490
```

### What just happened

The acceptance rate is about 0.2%, which is just $P(+j, +m)$. With a thousand samples we kept three, and an estimate from three samples is not an estimate, it's a coin toss. Even at 100,000 samples we have only a couple of hundred survivors. And the query $P(+j \mid +b)$ is worse: burglaries happen 1 day in 1000, so 99.9% of our work goes in the trash.

Here's a subtle point that PS9 makes you confront. You might think rejection sampling is fine as long as each piece of evidence is individually likely. That's wrong. What matters is the probability of the evidence *together*. Here is a little net with a hidden switch $H$ and two sensors that disagree about it.

```python
def tiny_net_accept_rate(N, rng):
    """H -> E1, H -> E2. Each sensor reads +1 half the time, but they read +1
    under opposite settings of H, so both reading +1 at once is rare."""
    kept = e1_count = e2_count = 0
    for _ in range(N):
        h = rng.random() < 0.5
        e1 = rng.random() < (0.95 if h else 0.05)
        e2 = rng.random() < (0.05 if h else 0.95)
        e1_count += e1
        e2_count += e2
        kept += e1 and e2
    return e1_count / N, e2_count / N, kept / N

p1, p2, both = tiny_net_accept_rate(100_000, random.Random(2))
print(f"P(+e1) ~ {p1:.3f}   P(+e2) ~ {p2:.3f}   P(+e1,+e2) ~ {both:.4f}")
print(f"exact P(+e1,+e2) = {0.5 * 0.95 * 0.05 + 0.5 * 0.05 * 0.95:.4f}")
```

```text
P(+e1) ~ 0.500   P(+e2) ~ 0.499   P(+e1,+e2) ~ 0.0469
exact P(+e1,+e2) = 0.0475
```

Each sensor reading is a fifty-fifty event. Yet the *combination* happens less than 5% of the time, because the sensors are correlated through $H$ in opposite directions: whatever $H$ is, one of them has to be wrong. So rejection sampling throws away 95% of its work on evidence where every piece looks harmless. Stack up more of these structures (more hidden causes, more sensors that "pull in different directions") and you can drive the joint evidence probability as low as you like, with no CPT entry anywhere near 0 or 1. That's the idea behind PS9's adversarial net problem; the exact construction is yours to work out.

<div class="algo" markdown="1">
**Algorithm card — Rejection sampling**

1. For $i = 1, \ldots, n$ in topological order: sample $x_i \sim P(X_i \mid \text{parents}(X_i))$.
   If $X_i$ is evidence and $x_i \ne e_i$: **reject** (return nothing this cycle).
2. Return the sample. Estimate $\hat P(q \mid e) = N(q, e) / N(e)$.

Expected fraction kept $= P(e)$, the probability of the *joint* evidence.

*Consistent:* yes. *Weakness:* hopeless when $P(e)$ is small, which happens with many evidence variables, rare evidence, or individually-likely evidence that is jointly unlikely.
</div>

<div class="world" markdown="1">
**Out in the world**

- **Approximate Bayesian computation (ABC)** — in population genetics and epidemiology, when the likelihood can't be written down, researchers simulate data from the model and *reject* parameter draws whose simulated data don't match the observed data closely enough.
- **Rare-event simulation** — estimating the chance of a power-grid blackout or a structural failure by plain simulation is rejection sampling with a tiny $P(e)$, which is why that field invented importance sampling methods instead.
- **Random generation with constraints** — "generate random puzzles until one has a unique solution" is rejection sampling, and it's fine exactly when the constraint is often satisfied.
</div>

## Likelihood weighting

### The puzzle

Rejection sampling is wasteful because it lets nature *choose* the evidence values and then complains when nature chooses wrong. Why not just *set* the evidence variables to their observed values and sample only the rest? Then nothing is ever rejected.

But wait. That's cheating, and the sample distribution comes out wrong. Think of a net where Shape causes Color and you've observed Color = blue. If you sample Shape from its prior and just paint everything blue, you'll get pyramids exactly as often as the prior says, even though pyramids are rarely blue. You've ignored what the evidence says about the shape.

The fix is to keep score. Every time we force an evidence variable to its observed value, multiply a weight by how likely that value was, given its parents: $w \leftarrow w \cdot P(e_i \mid \text{parents}(E_i))$. A sample in which the evidence was plausible gets a big weight; a sample in which nature would almost never have produced that evidence gets a tiny weight. Then estimate with *weighted* counts. This is *likelihood weighting*, and it's a special case of *importance sampling*: draw from an easy distribution $Q$ and weight by $P/Q$.

### The code

```python
def weighted_sample(evidence, rng):
    """Fix evidence, sample everything else; weight = product of P(e_i | parents)."""
    x, w = {}, 1.0
    for v in ORDER:
        if v in evidence:
            x[v] = evidence[v]
            w *= p_value(v, x[v], x)
        else:
            x[v] = rng.random() < p_value(v, True, x)
    return x, w

def lw_estimate(query, evidence, N, rng):
    num = den = sq = 0.0
    for _ in range(N):
        x, w = weighted_sample(evidence, rng)
        den += w
        sq += w * w
        num += w if x[query] else 0.0
    ess = den * den / sq                     # "effective sample size" of the weights
    return num / den, ess

rng = random.Random(3)
x, w = weighted_sample(EV, rng)
print("one weighted sample:", fmt(x), f" w = {w:.6f}")
for N in [1_000, 10_000, 100_000]:
    est, ess = lw_estimate("B", EV, N, rng)
    print(f"N={N:>7}: LW estimate of P(+b | +j,+m) = {est:.4f}   effective samples ~ {ess:7.1f}")
est, ess = lw_estimate("J", {"B": True}, 1_000, rng)
print(f"P(+j | +b) with N=1000: LW estimate {est:.4f} (exact {exact('J', {'B': True}):.4f}),"
      f" effective samples ~ {ess:.0f}")
```

```text
one weighted sample: -b,-e,-a,+j,+m  w = 0.000500
N=   1000: LW estimate of P(+b | +j,+m) = 0.0000   effective samples ~     5.7
N=  10000: LW estimate of P(+b | +j,+m) = 0.1746   effective samples ~    35.0
N= 100000: LW estimate of P(+b | +j,+m) = 0.2712   effective samples ~   432.4
P(+j | +b) with N=1000: LW estimate 0.8520 (exact 0.8490), effective samples ~ 1000
```

### What just happened

Look at the last line first, because that's where likelihood weighting shines. To estimate $P(+j \mid +b)$, we clamp $B = +b$ and every sample gets the same weight $0.001$. The evidence is at the top of the network, so every downstream variable is sampled *given* the evidence: $A$ comes from $P(A \mid +b, e)$, which is exactly right. All 1000 samples count, and the estimate is good. Rejection sampling needed 100,000 samples to keep about 100.

Now the alarm query. It's better than rejection sampling (no samples wasted outright), but the effective sample size tells the real story. A sample where the alarm didn't go off has weight $P(+j \mid -a)P(+m\mid -a) = 0.05 \times 0.01 = 0.0005$. A sample with the alarm on has weight $0.9 \times 0.7 = 0.63$, over a thousand times bigger. But alarms are rare in the prior, so most samples are low-weight junk and the answer is dominated by the few lucky ones. The effective sample size, $(\sum w)^2 / \sum w^2$, is roughly how many *equally weighted* samples you're really getting. At 100,000 samples it's a few hundred, the same ballpark as the number rejection sampling kept.

The reason is in the direction of the arrows. Likelihood weighting lets evidence influence variables *downstream* of it, because they're sampled after it. But variables *upstream* of the evidence ($B$, $E$, $A$, all above $J$ and $M$) are sampled from their priors, blind to the evidence. Evidence at the leaves is the worst case. With $k$ evidence leaves, the weights shrink like $O(2^{-k})$ and one lucky sample can dominate everything.

Why is it still correct? The sampling distribution is $S_{WS}(z, e) = \prod_j P(z_j \mid \text{parents}(Z_j))$ (only non-evidence variables are sampled), and the weight is $w(z, e) = \prod_i P(e_i \mid \text{parents}(E_i))$. Multiply them:

$$S_{WS}(z, e) \cdot w(z, e) = \prod_j P(z_j \mid \text{parents}) \prod_i P(e_i \mid \text{parents}) = P(z, e).$$

The weighted samples are distributed according to the true joint with the evidence fixed, so normalized weighted counts converge to $P(Q \mid e)$. Consistent.

<div class="algo" markdown="1">
**Algorithm card — Likelihood weighting**

1. $w \leftarrow 1$.
2. For $i = 1, \ldots, n$ in topological order:
   - if $X_i$ is evidence: set $x_i = e_i$ and $w \leftarrow w \cdot P(e_i \mid \text{parents}(X_i))$;
   - else sample $x_i \sim P(X_i \mid \text{parents}(X_i))$.
3. Return $(x, w)$. Estimate $\hat P(q\mid e) = \dfrac{\sum_{\text{samples with } q} w}{\sum_{\text{all}} w}$.

$$S_{WS}(z,e)\,w(z,e) = P(z,e)$$

*Consistent:* yes (importance sampling with $Q = S_{WS}$, weight $P/Q$). *Strength:* no rejections; evidence influences *downstream* variables. *Weakness:* upstream variables ignore downstream evidence; weights degenerate with many evidence leaves.
</div>

<div class="world" markdown="1">
**Out in the world**

- **Computer graphics** — Monte Carlo path tracing in film renderers (e.g. Pixar's RenderMan) uses importance sampling to send more light paths where they matter, weighting each by $P/Q$ to stay unbiased.
- **Particle filters** — the weighting step of a particle filter (Chapter 12, and Project 3's localization) is likelihood weighting applied one time step at a time.
- **Probabilistic programming** — languages like WebPPL and Pyro offer importance sampling, the generalization of likelihood weighting, as a basic inference method for models with observed variables.
</div>

## Gibbs sampling

### The puzzle

We'd like every variable to "see" all the evidence, upstream and downstream. Here's a completely different idea. Instead of generating fresh, independent samples from scratch, *wander*. Start with any complete assignment that agrees with the evidence. Then repeatedly pick one non-evidence variable and resample it, conditioned on the current values of *everything else*. Never touch the evidence.

It's like a person slowly adjusting a story to fit the facts. "Suppose there was no burglary, no earthquake, and the alarm is on. Given that both neighbors called and there was no quake, how likely is the alarm? Resample it. Given the alarm is on and there was no quake, how likely is a burglar? Resample it." Each step only makes a local change. But after many steps, the fraction of time the wanderer spends in each state settles down to the true posterior $P(\text{state} \mid e)$. This is *Gibbs sampling*, the most common member of the *Markov chain Monte Carlo* (MCMC) family. "Markov chain" because each state depends only on the previous one; "Monte Carlo" because we average what we see.

Resampling "conditioned on everything else" sounds expensive. It isn't, thanks to Chapter 10: a variable is independent of everything else given its *Markov blanket* (parents, children, and children's other parents). So

$$P(X_i \mid \text{all others}) = \alpha\, P(X_i \mid \text{parents}(X_i)) \prod_{Y_j \in \text{children}(X_i)} P(y_j \mid \text{parents}(Y_j)).$$

Only the CPTs that mention $X_i$ matter. Everything else cancels in the normalization.

### The code

```python
def markov_blanket_prob(var, x):
    """P(var = True | everything else), using only var's CPT and its children's CPTs."""
    score = {}
    for val in (True, False):
        y = dict(x, **{var: val})
        s = p_value(var, val, y)
        for c in CHILDREN[var]:
            s *= p_value(c, y[c], y)
        score[val] = s
    return score[True] / (score[True] + score[False])

def gibbs_estimate(query, evidence, N, rng, burn_in=1_000):
    hidden = [v for v in ORDER if v not in evidence]
    x = dict(evidence)
    for v in hidden:
        x[v] = rng.random() < 0.5                    # arbitrary starting state
    count = 0
    for sweep in range(burn_in + N):
        for v in hidden:                             # resample each hidden var in turn
            x[v] = rng.random() < markov_blanket_prob(v, x)
        if sweep >= burn_in:                         # only count after burn-in
            count += x[query]
    return count / N

rng = random.Random(4)
x0 = {"B": False, "E": False, "A": True, "J": True, "M": True}
print("P(+a | blanket of A in state -b,-e,+j,+m) =", round(markov_blanket_prob("A", x0), 4))
print("P(+b | blanket of B in state -e,+a)       =", round(markov_blanket_prob("B", x0), 4))
for N in [1_000, 10_000, 100_000]:
    print(f"N={N:>7}: Gibbs estimate of P(+b | +j,+m) = {gibbs_estimate('B', EV, N, rng):.4f}")
```

```text
P(+a | blanket of A in state -b,-e,+j,+m) = 0.5578
P(+b | blanket of B in state -e,+a)       = 0.4848
N=   1000: Gibbs estimate of P(+b | +j,+m) = 0.3200
N=  10000: Gibbs estimate of P(+b | +j,+m) = 0.2813
N= 100000: Gibbs estimate of P(+b | +j,+m) = 0.2855
```

### What just happened

Look at the two blanket probabilities first. In the state "no burglar, no quake, both called," the alarm's blanket says: $P(+a \mid -b,-e) = 0.001$ a priori, but $+j$ and $+m$ are a thousand times more likely with the alarm on. The alarm's own prior and the neighbors' testimony roughly cancel ($0.001 \times 0.63$ against $0.999 \times 0.0005$), and the alarm comes out on with probability about $0.56$, up from $0.001$. Gibbs lets downstream evidence pull upstream variables, which is exactly what likelihood weighting couldn't do. Then, given the alarm is on and no quake, a burglar becomes nearly a coin flip ($0.485$): either a 1-in-1000 burglary or a 1-in-1000 false trigger. The wanderer bounces between "burglar" and "false alarm" stories in roughly the right proportions.

The estimates converge toward $0.284$. Two details in the code matter.

*Burn-in.* The starting state was random and possibly silly. The chain needs some steps to "forget" it before its states look like draws from the posterior, so we discard the first 1000 sweeps.

*Correlation.* Successive Gibbs samples are not independent; each is a small modification of the last. So $N$ Gibbs samples are worth fewer than $N$ independent ones. How much fewer depends on how quickly the chain moves around.

And that's the danger. Why is Gibbs correct at all? Each step is a transition $K(x' \mid x)$ of a Markov chain over complete states. Gibbs steps are designed so that the posterior $\pi = P(x \mid e)$ is a stationary distribution, $K\pi = \pi$. If the chain is *ergodic* (it can get from any state to any other, and isn't periodic), the stationary distribution is unique and the chain converges to it from any start. The lecture's sufficient condition: all the conditional probabilities are bounded away from 0 and 1. Watch what happens when they aren't.

```python
def gibbs_two_copies(p_copy, N, rng):
    """X -> Y with Y = X except with prob 1 - p_copy. True P(+x) = 0.5."""
    x, y, count, switches = True, True, 0, 0
    for _ in range(N):
        # P(X | y) is proportional to P(X) P(y | X); P(X) = 0.5 cancels.
        like_t = p_copy if y else 1 - p_copy
        new_x = rng.random() < like_t / (like_t + (1 - like_t))
        switches += new_x != x
        x = new_x
        y = rng.random() < (p_copy if x else 1 - p_copy)
        count += x
    return count / N, switches

rng = random.Random(5)
for p_copy in [0.7, 0.99, 0.99999]:
    est, switches = gibbs_two_copies(p_copy, 20_000, rng)
    print(f"P(y = x) = {p_copy:<7}: estimate of P(+x) = {est:.3f} (true 0.5),"
          f" X changed value {switches} times in 20000 sweeps")
```

```text
P(y = x) = 0.7    : estimate of P(+x) = 0.489 (true 0.5), X changed value 8311 times in 20000 sweeps
P(y = x) = 0.99   : estimate of P(+x) = 0.512 (true 0.5), X changed value 407 times in 20000 sweeps
P(y = x) = 0.99999: estimate of P(+x) = 0.933 (true 0.5), X changed value 2 times in 20000 sweeps
```

With a loose coupling, the chain flips between "both true" and "both false" constantly and gets about $0.5$. As the coupling tightens, the flips get rarer. With $X$ and $Y$ nearly copies of each other, the chain starts at (true, true), and to reach (false, false) it has to pass through a state where they disagree, which happens with probability about $10^{-5}$ per step. It essentially never leaves, so it reports $P(+x) = 0.93$ when the truth is $0.5$, after changing value only twice in 20,000 sweeps. And notice: nothing in the estimate itself warns you. Only the switch count gives it away. The chain is still consistent *in the limit*, but the limit is very far away. That's the PS9 question about which CPT made Gibbs do a poor job: near-deterministic relationships trap the chain.

<div class="algo" markdown="1">
**Algorithm card — Gibbs sampling (MCMC)**

1. Fix evidence variables to $e$. Initialize the other variables arbitrarily.
2. Repeat: choose a non-evidence variable $X_i$ (usually each in turn) and resample
$$x_i' \sim P(X_i \mid \text{markov\_blanket}(X_i)) = \alpha\, P(X_i\mid \text{parents}(X_i))\prod_{Y_j \in \text{children}(X_i)} P(y_j \mid \text{parents}(Y_j))$$
3. Discard a burn-in period; estimate $\hat P(q\mid e)$ = fraction of later states with $Q = q$.

Markov blanket = parents + children + children's other parents.

*Consistent:* yes, if the chain is ergodic (sufficient: all conditionals bounded away from 0 and 1, every variable chosen fairly). Stationary: $\pi_{t+1} = K\pi_t$, $K\pi = \pi = P(x\mid e)$. *Strength:* every variable sees all the evidence. *Weakness:* samples are correlated; slow mixing with near-deterministic CPTs.
</div>

<div class="world" markdown="1">
**Out in the world**

- **Statistical software** — BUGS ("Bayesian inference Using Gibbs Sampling") and JAGS ("Just Another Gibbs Sampler") are built around exactly this algorithm. Stan uses a more sophisticated MCMC method (Hamiltonian Monte Carlo) for the same goal.
- **Topic models** — the collapsed Gibbs sampler for latent Dirichlet allocation (LDA) resamples each word's topic given all other assignments; it was the standard way to fit topic models to document collections.
- **Statistical physics** — the Metropolis algorithm (1953), the ancestor of MCMC, was invented to simulate particles in physics; Gibbs-style updates on the Ising model of magnetism resample one spin at a time given its neighbors, which are its Markov blanket.
</div>

## Head to head

Let's put all four methods on the same query with the same budget and see the whole story at once.

```python
rng = random.Random(6)
truth = exact("B", EV)
print(f"P(+b | +j,+m) exact = {truth:.4f}")
print(f"{'N':>7} | {'reject: kept':>12} {'est':>7} | {'LW est':>7} | {'Gibbs est':>9}")
for N in [500, 5_000, 50_000]:
    r_est, kept = rejection_estimate("B", EV, N, rng)
    lw, _ = lw_estimate("B", EV, N, rng)
    gb = gibbs_estimate("B", EV, N, rng, burn_in=500)
    print(f"{N:>7} | {kept:>12} {r_est:>7.4f} | {lw:>7.4f} | {gb:>9.4f}")
```

```text
P(+b | +j,+m) exact = 0.2842
      N | reject: kept     est |  LW est | Gibbs est
    500 |            2  0.5000 |  0.0003 |    0.2940
   5000 |            5  0.0000 |  0.1583 |    0.2854
  50000 |          107  0.3364 |  0.2789 |    0.2826
```

With 500 samples, rejection sampling kept two, so its "estimate" of $0.5$ is pure luck; at 5000 it kept five and says $0$. (With even fewer samples it can keep none at all, and the code returns `nan` because there is nothing to average.) Likelihood weighting gives *an* answer but a noisy one, because its weights are dominated by a handful of alarm-on samples. Gibbs, which lets the evidence pull on every variable, is in the right neighborhood early. As $N$ grows, all three head toward $0.284$, which is what "consistent" promises. Consistency is a statement about the limit; the practical question is always how fast you get there, and that depends on where the evidence sits and how deterministic the CPTs are.

<div class="trap" markdown="1">
**Watch out (exam traps)**

- All four samplers are **consistent** (in the limit). They differ in efficiency, not correctness.
- Rejection sampling keeps a fraction $P(e)$ of samples, where $P(e)$ is the *joint* evidence probability. Individually likely evidence can be jointly very unlikely.
- Rejection sampling is a good idea for $P(\text{child} \mid \text{parent} = \text{likely value})$, a bad idea for anything conditioned on a rare value. For $P(K \mid B=b)$ vs $P(B \mid K=k)$ questions, ask: how probable is the evidence under the prior?
- Likelihood weighting: evidence affects only *downstream* variables. Upstream variables are sampled from the prior.
- In likelihood weighting the weight is a product over **evidence** variables only: $w = \prod_i P(e_i \mid \text{parents}(E_i))$.
- Gibbs samples are **not independent**. Burn-in discards early states. Near-deterministic CPTs make mixing extremely slow.
- Gibbs resamples from $P(X_i\mid \text{Markov blanket})$; remember to include the children's CPTs, not just the parents'.
</div>

## Recitation workout: sampling by hand

### The puzzle

On an exam you won't run a sampler. You'll be handed a short list of samples, already drawn, and asked what each algorithm would *do* with them: what it estimates, which samples it throws away, what weight each one gets, whether a sequence of states could have come from Gibbs at all. Recitation 10 is full of these. They're easy once you have the four algorithms clear in your head, and very easy to fumble if you don't. So let's write the four hand rules as code and run them on the recitation's samples.

The first problem uses a chain $A \to B \to C \to D$ with $P(+a) = 1/4$; $P(+b \mid +a) = 1/5$, $P(+b \mid -a) = 1/3$; $P(+c \mid +b) = 1/2$, $P(+c\mid -b) = 3/4$; $P(+d \mid +c) = 1/6$, $P(+d \mid -c) = 7/8$. I'll use exact fractions so the answers come out the way you'd write them by hand.

### The code

```python
from fractions import Fraction as Fr

# Recitation 10, problem 3: the chain A -> B -> C -> D.  P(+X | parent's value).
CH_ORDER = "ABCD"
CH_PAR = {"A": None, "B": "A", "C": "B", "D": "C"}
CH_P = {"A": {None: Fr(1, 4)}, "B": {True: Fr(1, 5), False: Fr(1, 3)},
        "C": {True: Fr(1, 2), False: Fr(3, 4)}, "D": {True: Fr(1, 6), False: Fr(7, 8)}}

def ch_p(var, val, x):
    """P(var = val | its parent's value in assignment x)."""
    pt = CH_P[var][x[CH_PAR[var]] if CH_PAR[var] else None]
    return pt if val else 1 - pt

def parse(s):
    """'+a -b +c -d' -> {'A': True, 'B': False, ...}"""
    return {t[1].upper(): t[0] == "+" for t in s.split()}

def matches(x, evidence):
    return all(x[v] == val for v, val in evidence.items())

SAMPLES = [parse(s) for s in ["+a +b -c -d", "-a +b +c -d", "+a -b -c +d", "-a +b -c +d",
                              "+a -b +c -d", "-a -b +c -d", "+a +b +c -d", "-a -b +c -d"]]
# (a-i) prior sampling: just count.
print("(a-i)  P(+c) ~", Fr(sum(x["C"] for x in SAMPLES), len(SAMPLES)))
# (a-ii) rejection sampling for P(+c | +a, -d): keep only samples that match the evidence.
ev = {"A": True, "D": False}
kept = [x for x in SAMPLES if matches(x, ev)]
print(f"(a-ii) kept {len(kept)} of {len(SAMPLES)};  P(+c | +a,-d) ~", Fr(sum(x["C"] for x in kept), len(kept)))
# (b, c) likelihood weighting for P(-a | +b, -d): weight = product of P(evidence | parents).
ev = {"B": True, "D": False}
num = den = Fr(0)
for x in [parse(s) for s in ["-a +b +c -d", "+a +b +c -d", "+a +b -c -d", "-a +b -c -d"]]:
    w = 1
    for v in ev:
        w *= ch_p(v, ev[v], x)
    den += w
    num += w if not x["A"] else 0
    print(f"(b)    sample {' '.join(('+' if x[v] else '-') + v.lower() for v in CH_ORDER)}:"
          f"  w = P(+b|{'+' if x['A'] else '-'}a) P(-d|{'+' if x['C'] else '-'}c) = {w}")
print(f"(c)    P(-a | +b,-d) ~ {num / den} = {float(num / den):.3f}")

def ch_exact(query_var, query_val, evidence):
    """Exact answer by enumerating all 16 worlds, for comparison."""
    tot = hit = Fr(0)
    for bits in range(16):
        x = {v: bool(bits >> i & 1) for i, v in enumerate(CH_ORDER)}
        if matches(x, evidence):
            p = 1
            for v in CH_ORDER:
                p *= ch_p(v, x[v], x)
            tot += p
            hit += p if x[query_var] == query_val else 0
    return hit / tot
print(f"       exact P(-a | +b,-d) = {float(ch_exact('A', False, ev)):.3f}")
```

```text
(a-i)  P(+c) ~ 5/8
(a-ii) kept 3 of 8;  P(+c | +a,-d) ~ 2/3
(b)    sample -a +b +c -d:  w = P(+b|-a) P(-d|+c) = 5/18
(b)    sample +a +b +c -d:  w = P(+b|+a) P(-d|+c) = 1/6
(b)    sample +a +b -c -d:  w = P(+b|+a) P(-d|-c) = 1/40
(b)    sample -a +b -c -d:  w = P(+b|-a) P(-d|-c) = 1/24
(c)    P(-a | +b,-d) ~ 5/8 = 0.625
       exact P(-a | +b,-d) = 0.833
```

### What just happened

Each algorithm reads the same samples differently.

*Prior sampling* treats every sample as a draw from the joint, so $P(+c)$ is just the fraction with $+c$: 5 of 8.

*Rejection sampling* for $P(+c \mid +a, -d)$ crosses out every sample that disagrees with *either* piece of evidence. Three survive, two of them have $+c$, so $2/3$. Notice that with only 8 samples, the estimate rests on 3. That's the rejection-sampling disease in miniature.

*Likelihood weighting* never crosses anything out, because evidence is clamped; instead each sample carries a weight equal to the product of $P(\text{evidence} \mid \text{parents})$ over the *evidence* variables only. Here that's $P(+b \mid a) \cdot P(-d \mid c)$, using each sample's own values of $A$ and $C$. The non-evidence variables $A$ and $C$ contribute no factor of their own: they were sampled, and sampling already accounts for their probability. Then the estimate is weighted counting:

$$\hat P(-a \mid +b, -d) = \frac{5/18 + 1/24}{5/18 + 1/6 + 1/40 + 1/24} = \frac{5}{8} = 0.625.$$

The exact answer, by enumeration, is $5/6 \approx 0.833$. Four samples landed at $0.625$, which is about the size of error you should expect from four samples. The method is right; the sample is just small.

Two more problems in the same recitation test the *rules* rather than the arithmetic. Part (d): which query suits likelihood weighting better, $P(D \mid A)$ or $P(A \mid D)$? And part (e): which of four sequences could Gibbs sampling have produced, with evidence $A = +a$?

```python
import random

def lw_effective_samples(evidence, N, seed):
    """Run LW on the chain; return the effective sample size (sum w)^2 / sum w^2."""
    r = random.Random(seed)
    s1 = s2 = 0.0
    for _ in range(N):
        x, w = {}, 1.0
        for v in CH_ORDER:
            if v in evidence:
                x[v] = evidence[v]
                w *= float(ch_p(v, x[v], x))
            else:
                x[v] = r.random() < float(ch_p(v, True, x))
        s1 += w
        s2 += w * w
    return s1 * s1 / s2

print(f"(d) LW, 1000 samples:  P(D | +a) effective samples = {lw_effective_samples({'A': True}, 1000, 7):.0f}"
      f",   P(A | +d) effective samples = {lw_effective_samples({'D': True}, 1000, 7):.0f}")

def could_be_gibbs(seq, evidence):
    """Each step may change at most one variable, and never an evidence variable."""
    states = [parse(s) for s in seq]
    if not all(matches(x, evidence) for x in states):
        return False
    return all(sum(a[v] != b[v] for v in CH_ORDER) <= 1 for a, b in zip(states, states[1:]))

SEQS = {1: ["+a -b -c +d", "+a -b -c +d", "+a -b +c +d"],
        2: ["+a -b -c +d", "+a -b -c -d", "-a -b -c +d"],
        3: ["+a -b -c +d", "+a -b -c -d", "+a +b -c -d"],
        4: ["+a -b -c +d", "+a -b -c -d", "+a +b -c +d"]}
for k, seq in SEQS.items():
    print(f"(e) sequence {k}: could be Gibbs? {could_be_gibbs(seq, {'A': True})}")
```

```text
(d) LW, 1000 samples:  P(D | +a) effective samples = 1000,   P(A | +d) effective samples = 595
(e) sequence 1: could be Gibbs? True
(e) sequence 2: could be Gibbs? False
(e) sequence 3: could be Gibbs? True
(e) sequence 4: could be Gibbs? False
```

For part (d), the effective sample size tells the story. With evidence $+a$ at the *top* of the chain, every sample gets the same weight $P(+a) = 1/4$, and every downstream variable is sampled *given* the evidence: all 1000 samples count fully. With evidence $+d$ at the *bottom*, $A$, $B$, $C$ are sampled from their priors, blind to $D$, and the weights $P(+d \mid c)$ swing between $1/6$ and $7/8$, so fewer samples effectively count. The one-sentence answer: $P(D \mid A)$, because likelihood weighting only lets evidence influence variables *downstream* of it. On this tiny chain the loss is modest; on a deep net with evidence at many leaves it is severe, as we saw with the alarm.

For part (e), Gibbs has two fingerprints: the evidence never changes, and each step resamples one variable, so consecutive states differ in at most one place. Sequence 2 flips the evidence $A$; sequence 4 changes $B$ and $D$ in one step. Sequences 1 and 3 pass. Notice sequence 1's first step changes nothing at all. That's fine: resampling a variable can land on its old value.

The next problem uses a different net: $B \to A \leftarrow D$, $A \to C$, $C \to E$, $B \to E$. The questions: in which orders may a sampler visit the variables? And given six samples, what do rejection sampling and likelihood weighting do with them? The last part swaps in a net where $D \to A$, $A \to C \leftarrow B$, $B \to E \leftarrow C$, and gives $P(+a \mid +d) = 0.2$, $P(+a \mid -d) = 0.4$.

```python
P4_PARENTS = {"A": "BD", "B": "", "C": "A", "D": "", "E": "BC"}

def topological(order, parents):
    """Valid sampling order: every parent is sampled before its child."""
    return all(order.index(p) < order.index(v) for v in parents for p in parents[v])

for order in ["DBCAE", "DEABC", "BACED", "DBACE", "BDACE"]:
    print(f"(d) order {order}: valid? {topological(order, P4_PARENTS)}")

def parse5(s):
    return {t[1].upper(): t[0] == "+" for t in s.split(",")}
SIX = [parse5(s) for s in ["+a,+b,-c,+d,-e", "+a,-b,+c,+d,+e", "-a,+b,+c,+d,-e",
                           "+a,+b,+c,+d,+e", "+a,-b,-c,-d,+e", "-a,-b,+c,+d,+e"]]
pm = lambda b: "+" if b else "-"
kept = [x for x in SIX if x["E"]]
print(f"(e) rejection, P(+b | +e): kept {len(kept)}, estimate {Fr(sum(x['B'] for x in kept), len(kept))}")
print("(f) LW weights for P(+b | +e):", sorted({f"P(+e|{pm(x['B'])}b,{pm(x['C'])}c)" for x in kept}))
# (g) the new net: A's only parent is D.  Evidence +a, so weight = P(+a | d).
P_a_given_d = {True: 0.2, False: 0.4}
lw = [(x["B"], P_a_given_d[x["D"]]) for x in SIX if x["A"]]
print("(g) LW weights:", [w for _, w in lw],
      f"  P(+b | +a) ~ {sum(w for b, w in lw if b) / sum(w for _, w in lw):.1f}")
```

```text
(d) order DBCAE: valid? False
(d) order DEABC: valid? False
(d) order BACED: valid? False
(d) order DBACE: valid? True
(d) order BDACE: valid? True
(e) rejection, P(+b | +e): kept 4, estimate 1/4
(f) LW weights for P(+b | +e): ['P(+e|+b,+c)', 'P(+e|-b,+c)', 'P(+e|-b,-c)']
(g) LW weights: [0.2, 0.2, 0.2, 0.4]   P(+b | +a) ~ 0.4
```

A sampler must visit parents before children, because each variable is drawn from $P(X \mid \text{parents})$ and the parents' values have to exist already. Here $A$ needs $B$ and $D$ first, $C$ needs $A$, and $E$ needs $B$ and $C$. That rules out $D,B,C,\ldots$ ($C$ before $A$), $D,E,\ldots$ ($E$ before its parents), and $B,A,\ldots$ ($A$ before $D$).

Rejection sampling for $P(+b \mid +e)$ drops samples 1 and 3 ($-e$) and finds $+b$ in one of the remaining four: $1/4$. For likelihood weighting, a sample with $-e$ could never have been generated, since $E$ is clamped to $+e$. Each surviving sample's weight is $P(+e \mid b, c)$ for *its* parent values, and the three parent combinations that appear give the three weights in the list. Only the evidence's CPT ever appears in a weight; there's no $P(-e \mid \cdot)$, and no factor for $B$ or $C$.

In part (g) the evidence is $+a$, so samples 3 and 6 couldn't have been generated, and each of the other four gets weight $P(+a \mid d)$: $0.2, 0.2, 0.2, 0.4$. The weight on $+b$ is $0.4$ out of $1.0$, so the estimate is $0.4$. (The weights happen to sum to exactly 1 here, which is a coincidence, not a rule. Always divide by the total.)

The last problem, "Pac Pong," reuses the Chapter 10 net ($W \to M$, $W \to V \leftarrow T$, $T \to L$, $M \to C$, $V \to C$, $R \to C$) with evidence $+w, -t$, and shows you pairs of consecutive samples, in the order $R, W, T, V, M, L, C$. Which algorithms could have produced each pair? If rejection sampling gives up partway through, the rest of the sample reads "rejected."

```python
PONG_ORDER = "RWTVMLC"
PONG_EV = {"W": True, "T": False}

def parse_pong(s):
    vals = s.split()
    return {v: (None if t == "rejected" else t[0] == "+") for v, t in zip(PONG_ORDER, vals)}

def rejection_ok(x):
    """Rejection sampling stops at the FIRST evidence variable that disagrees."""
    for v in PONG_ORDER:
        if x[v] is None:
            return False                             # stopped without a reason
        if v in PONG_EV and x[v] != PONG_EV[v]:
            return all(x[u] is None for u in PONG_ORDER[PONG_ORDER.index(v) + 1:])
    return True

def who_could(s1, s2):
    a, b = parse_pong(s1), parse_pong(s2)
    full = lambda x: None not in x.values()
    agree = lambda x: full(x) and all(x[v] == val for v, val in PONG_EV.items())
    algs = []
    if full(a) and full(b): algs.append("prior")
    if rejection_ok(a) and rejection_ok(b): algs.append("rejection")
    if agree(a) and agree(b): algs.append("LW")
    if agree(a) and agree(b) and sum(a[v] != b[v] for v in PONG_ORDER) <= 1: algs.append("Gibbs")
    return algs or ["none"]

PAIRS = [("+r +w +t -v +m +l +c", "-r -w -t +v -m +l +c"),
         ("-r +w -t -v +m +l -c", "-r +w -t +v +m +l -c"),
         ("-r +w +t rejected rejected rejected rejected", "-r +w -t rejected rejected rejected rejected"),
         ("+r +w -t +v -m +l -c", "-r +w -t -v -m +l -c")]
for i, (s1, s2) in enumerate(PAIRS, 1):
    print(f"(e) pair {i}: {', '.join(who_could(s1, s2))}")
```

```text
(e) pair 1: prior
(e) pair 2: prior, rejection, LW, Gibbs
(e) pair 3: none
(e) pair 4: prior, rejection, LW
```

Pair 1 has a sample with $-w, +t$, which contradicts the evidence twice. Only prior sampling, which ignores evidence entirely, would produce it. Pair 2 agrees with the evidence and differs only in $V$, so every algorithm could produce it, Gibbs included. Pair 4 agrees with the evidence but changes both $R$ and $V$ at once, so it can't be a single Gibbs step, though the other three are fine. Pair 3 is the cute one. The first sample is a legitimate rejection: $+t$ contradicts $-t$, so the sampler stops right there. But the second sample has $-t$, which *agrees* with the evidence, so there was no reason to stop. No algorithm produces that.

Then the follow-up from Chapter 10: the evidence was really $+t$. Which *sample collections* must be redone? Prior samples never looked at the evidence, so they can be reused; only the counting changes. Rejection, likelihood weighting and Gibbs all generate samples that are *consistent with the evidence they were given*, so all three must be redrawn.

<div class="algo" markdown="1">
**Algorithm card — Grading samples by hand**

| Algorithm | Which samples can appear | How to estimate $P(q \mid e)$ |
|---|---|---|
| Prior | any complete sample | $N(q, e) / N(e)$, counting among matching samples |
| Rejection | complete samples matching $e$, or stopped at the *first* mismatching evidence variable | $N(q, e)/N(e)$ over kept samples |
| Likelihood weighting | complete, evidence always equal to $e$ | $\sum_{q} w / \sum w$, with $w = \prod_i P(e_i \mid \text{parents}(E_i))$ |
| Gibbs | evidence equal to $e$; consecutive states differ in $\le 1$ variable | fraction of states (after burn-in) with $q$ |

Sampling order: any topological order (parents first). Evidence changed: prior samples can be reused; rejection, LW, Gibbs samples must be redrawn.
</div>

<div class="trap" markdown="1">
**Watch out (exam traps)**

- A likelihood weight multiplies **only evidence CPT entries**, each evaluated at that sample's parent values. Non-evidence variables add no factor.
- "Which query suits LW?" Pick the one whose evidence is *upstream* (at the roots): $P(D \mid A)$ beats $P(A \mid D)$.
- Gibbs: no change to evidence, at most one variable changes per step (zero changes is allowed).
- Rejection sampling stops at the *first* evidence mismatch; a sample marked "rejected" after evidence that agreed is impossible.
- LW weights need not sum to 1. Divide by their total.
</div>

## The whole chapter on one napkin

- When the sum is too big, **sample and count**. Monte Carlo estimates are consistent: they converge to the truth as $N \to \infty$.
- **Prior sampling**: sample each node from its CPT in topological order; samples follow the joint $P(x_1..x_n)$.
- **Rejection sampling**: prior sampling, discard samples that contradict the evidence (early). Keeps a fraction $P(e)$, which can be tiny even when each $P(e_i)$ is large.
- **Likelihood weighting**: clamp evidence, sample the rest, weight by $\prod_i P(e_i \mid \text{parents})$. Nothing rejected, but evidence only influences downstream variables, and weights can degenerate.
- **Gibbs sampling**: clamp evidence, start anywhere, repeatedly resample one variable from $P(X_i \mid \text{Markov blanket})$. Every variable sees all evidence. Discard burn-in; beware correlated samples and near-deterministic CPTs.
- Markov blanket = parents + children + children's other parents.
- Grading samples by hand: prior samples can be anything; rejection samples match the evidence or stop at the first mismatch; LW samples always carry the evidence and a weight that is a product of evidence CPT entries only; consecutive Gibbs states keep the evidence and differ in at most one variable. Sample in topological order.
- On the alarm query $P(+b\mid+j,+m) = 0.284$: rejection keeps only about 0.2% of samples; LW's effective sample size is similarly small; Gibbs gets there with far fewer sweeps.
