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


# ---- block 8 ----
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


# ---- block 9 ----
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


# ---- block 10 ----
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


# ---- block 11 ----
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
