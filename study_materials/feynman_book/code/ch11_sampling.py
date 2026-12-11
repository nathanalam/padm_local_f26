"""Runnable code for ch11_sampling of the PADM Feynman-style book.
All code blocks from the chapter, in order. Run: python ch11_sampling.py"""
# ---- block 1 ----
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


# ---- block 2 ----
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


# ---- block 3 ----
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


# ---- block 4 ----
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


# ---- block 5 ----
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


# ---- block 6 ----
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


# ---- block 7 ----
rng = random.Random(6)
truth = exact("B", EV)
print(f"P(+b | +j,+m) exact = {truth:.4f}")
print(f"{'N':>7} | {'reject: kept':>12} {'est':>7} | {'LW est':>7} | {'Gibbs est':>9}")
for N in [500, 5_000, 50_000]:
    r_est, kept = rejection_estimate("B", EV, N, rng)
    lw, _ = lw_estimate("B", EV, N, rng)
    gb = gibbs_estimate("B", EV, N, rng, burn_in=500)
    print(f"{N:>7} | {kept:>12} {r_est:>7.4f} | {lw:>7.4f} | {gb:>9.4f}")
