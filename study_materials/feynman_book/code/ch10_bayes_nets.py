"""Runnable code for ch10_bayes_nets of the PADM Feynman-style book.
All code blocks from the chapter, in order. Run: python ch10_bayes_nets.py"""
# ---- block 1 ----
# A joint distribution is just a table: one number per complete outcome.
VARS_TW = ("T", "W")
P_TW = {("hot", "sun"): 0.4, ("hot", "rain"): 0.1,
        ("cold", "sun"): 0.2, ("cold", "rain"): 0.3}

def marginal(joint, vars_, keep):
    """Sum out every variable except `keep`: collapse rows that agree on it."""
    i = vars_.index(keep)
    out = {}
    for outcome, p in joint.items():
        out[outcome[i]] = out.get(outcome[i], 0.0) + p
    return out

def normalize(table):
    """Divide every entry by the total, so the entries sum to one."""
    Z = sum(table.values())
    return {k: v / Z for k, v in table.items()}

def condition(joint, vars_, evidence):
    """P(everything | evidence): SELECT the rows that match, then NORMALIZE."""
    selected = {o: p for o, p in joint.items()
                if all(o[vars_.index(v)] == val for v, val in evidence.items())}
    return normalize(selected)

def show(name, table):
    print(name, {k: round(v, 3) for k, v in table.items()})

show("P(T)        =", marginal(P_TW, VARS_TW, "T"))
show("P(W)        =", marginal(P_TW, VARS_TW, "W"))
show("P(T,W|cold) =", condition(P_TW, VARS_TW, {"T": "cold"}))
hot_or_sun = sum(p for (t, w), p in P_TW.items() if t == "hot" or w == "sun")
print("P(hot OR sun) =", round(hot_or_sun, 3))


# ---- block 2 ----
VARS_STW = ("S", "T", "W")
P_STW = {("summer", "hot", "sun"): 0.30, ("summer", "hot", "rain"): 0.05,
         ("summer", "cold", "sun"): 0.10, ("summer", "cold", "rain"): 0.05,
         ("winter", "hot", "sun"): 0.10, ("winter", "hot", "rain"): 0.05,
         ("winter", "cold", "sun"): 0.15, ("winter", "cold", "rain"): 0.20}

def enumerate_query(joint, vars_, query, evidence):
    """P(query | evidence) straight from a full joint table."""
    qi = vars_.index(query)
    table = {}
    for outcome, p in joint.items():
        # Step 1: keep only the rows consistent with the evidence.
        if all(outcome[vars_.index(v)] == val for v, val in evidence.items()):
            # Step 2: sum out hidden variables by piling up rows on the query value.
            table[outcome[qi]] = table.get(outcome[qi], 0.0) + p
    return normalize(table)                      # Step 3: normalize.

show("P(W)              =", enumerate_query(P_STW, VARS_STW, "W", {}))
show("P(W | winter)     =", enumerate_query(P_STW, VARS_STW, "W", {"S": "winter"}))
show("P(W | winter,hot) =", enumerate_query(P_STW, VARS_STW, "W", {"S": "winter", "T": "hot"}))


# ---- block 3 ----
# Bayes' rule: flip a causal model P(test | disease) into a diagnosis P(disease | test).
p_d = 0.01                                    # prior: 1% of people have it
p_pos_given = {"d": 0.90, "not d": 0.05}      # test sensitivity and false-positive rate
unnormalized = {"d": p_pos_given["d"] * p_d,
                "not d": p_pos_given["not d"] * (1 - p_d)}
show("P(+test, D)  =", unnormalized)
show("P(D | +test) =", normalize(unnormalized))

# Independence check on the weather table: is P(t, w) = P(t) P(w) everywhere?
PT, PW = marginal(P_TW, VARS_TW, "T"), marginal(P_TW, VARS_TW, "W")
for (t, w), p in P_TW.items():
    print(f"P({t},{w}) = {p:.2f}   P({t})P({w}) = {PT[t] * PW[w]:.2f}")

# Conditional independence: build P(Cavity, Toothache, Catch) from local pieces.
P_cav = {"+cav": 0.2, "-cav": 0.8}
P_tooth = {"+cav": 0.6, "-cav": 0.1}          # P(+toothache | Cavity)
P_catch = {"+cav": 0.9, "-cav": 0.2}          # P(+catch | Cavity)
def bern(p_true, val):                        # probability of a +/- value
    return p_true if val.startswith("+") else 1 - p_true
VARS_DTC = ("Cav", "Tooth", "Catch")
P_DTC = {(c, t, k): P_cav[c] * bern(P_tooth[c], t) * bern(P_catch[c], k)
         for c in P_cav for t in ("+t", "-t") for k in ("+k", "-k")}
print("P(+t | +cav)     =", round(enumerate_query(P_DTC, VARS_DTC, "Tooth", {"Cav": "+cav"})["+t"], 3))
print("P(+t | +cav, +k) =", round(enumerate_query(P_DTC, VARS_DTC, "Tooth", {"Cav": "+cav", "Catch": "+k"})["+t"], 3))
print("P(+t)            =", round(enumerate_query(P_DTC, VARS_DTC, "Tooth", {})["+t"], 3))
print("P(+t | +k)       =", round(enumerate_query(P_DTC, VARS_DTC, "Tooth", {"Catch": "+k"})["+t"], 3))


# ---- block 4 ----
from itertools import product

class Factor:
    """A table over `vars` mapping each assignment tuple to a nonnegative number."""
    mults = 0                                   # global count of multiplications done

    def __init__(self, vars_, table):
        self.vars, self.table = tuple(vars_), dict(table)

    def join(self, other):
        """Pointwise product over the union of variables (a database-style join)."""
        new_vars = self.vars + tuple(v for v in other.vars if v not in self.vars)
        table = {}
        for a, pa in self.table.items():
            da = dict(zip(self.vars, a))
            for b, pb in other.table.items():
                db = dict(zip(other.vars, b))
                if all(da[v] == db[v] for v in db if v in da):   # rows must agree
                    row = {**da, **db}
                    table[tuple(row[v] for v in new_vars)] = pa * pb
                    Factor.mults += 1
        return Factor(new_vars, table)

    def sum_out(self, var):
        """Marginalize `var` away: add up rows that differ only in `var`."""
        i = self.vars.index(var)
        table = {}
        for a, p in self.table.items():
            key = a[:i] + a[i + 1:]
            table[key] = table.get(key, 0.0) + p
        return Factor(self.vars[:i] + self.vars[i + 1:], table)

    def condition(self, evidence):
        """Keep rows matching the evidence, then drop the evidence columns."""
        keep = [i for i, v in enumerate(self.vars) if v not in evidence]
        table = {}
        for a, p in self.table.items():
            if all(a[i] == evidence[v] for i, v in enumerate(self.vars) if v in evidence):
                table[tuple(a[i] for i in keep)] = p
        return Factor([self.vars[i] for i in keep], table)

    def normalize(self):
        Z = sum(self.table.values())
        return Factor(self.vars, {a: p / Z for a, p in self.table.items()})

    def show(self, digits=4):
        for a, p in self.table.items():
            print("  ", " ".join(f"{x:>3}" for x in a), f"{p:.{digits}f}")

def cpt(child, parents, p_true):
    """Boolean CPT P(child | parents). p_true maps parent values -> P(+child | parents)."""
    c = child.lower()
    table = {}
    for pv in product(*[("+" + q.lower(), "-" + q.lower()) for q in parents]):
        pt = p_true[pv]
        table[pv + ("+" + c,)] = pt
        table[pv + ("-" + c,)] = 1 - pt
    return Factor(tuple(parents) + (child,), table)

# The traffic net from lecture: R -> T -> L.
P_R = cpt("R", [], {(): 0.1})
P_T_R = cpt("T", ["R"], {("+r",): 0.8, ("-r",): 0.1})
P_L_T = cpt("L", ["T"], {("+t",): 0.3, ("-t",): 0.1})
print("Join on R:  P(R) x P(T|R) = P(R,T)")
P_R.join(P_T_R).show()
print("Sum out R:  P(T)")
P_R.join(P_T_R).sum_out("R").show()


# ---- block 5 ----
P_B = cpt("B", [], {(): 0.001})
P_E = cpt("E", [], {(): 0.002})
P_A = cpt("A", ["B", "E"], {("+b", "+e"): 0.95, ("+b", "-e"): 0.94,
                            ("-b", "+e"): 0.29, ("-b", "-e"): 0.001})
P_J = cpt("J", ["A"], {("+a",): 0.90, ("-a",): 0.05})
P_M = cpt("M", ["A"], {("+a",): 0.70, ("-a",): 0.01})
ALARM = [P_B, P_E, P_A, P_J, P_M]

# Probability of one full assignment = product of the relevant CPT entries.
x = {"B": "+b", "E": "-e", "A": "+a", "J": "+j", "M": "+m"}
p = 1.0
for f in ALARM:
    p *= f.table[tuple(x[v] for v in f.vars)]
print(f"P(+b,-e,+a,+j,+m) = {p:.6f}")

full = ALARM[0]
for f in ALARM[1:]:
    full = full.join(f)
print("rows in full joint:", len(full.table), "  sum =", round(sum(full.table.values()), 10))
print("numbers stored in the CPTs:", sum(len(f.table) for f in ALARM))
for N, k in [(5, 2), (30, 3), (100, 3)]:
    print(f"N={N:3d}, k={k}: joint 2^N = {2**N:.3g}   Bayes net N*2^(k+1) = {N * 2**(k + 1)}")


# ---- block 6 ----
def enumeration_inference(factors, query, evidence):
    """Join EVERYTHING, then sum out hidden variables, then normalize."""
    fs = [f.condition(evidence) for f in factors]
    joint = fs[0]
    for f in fs[1:]:
        joint = joint.join(f)
    for v in joint.vars:
        if v != query:
            joint = joint.sum_out(v)
    return joint.normalize()

def variable_elimination(factors, query, evidence, order, verbose=False):
    """For each hidden variable: join the factors that mention it, sum it out."""
    fs = [f.condition(evidence) for f in factors]
    largest = 0
    for h in order:
        related = [f for f in fs if h in f.vars]
        joined = related[0]
        for f in related[1:]:
            joined = joined.join(f)
        new = joined.sum_out(h)
        largest = max(largest, len(new.vars))
        fs = [f for f in fs if h not in f.vars] + [new]
        if verbose:
            print(f"  eliminate {h}: joined {len(related)} factors over {joined.vars}"
                  f" -> new factor over {new.vars}")
    result = fs[0]
    for f in fs[1:]:
        result = result.join(f)
    return result.normalize(), largest

ev = {"J": "+j", "M": "+m"}
Factor.mults = 0
enum = enumeration_inference(ALARM, "B", ev)
print("Enumeration P(B | +j,+m):", {k[0]: round(p, 6) for k, p in enum.table.items()},
      " multiplications:", Factor.mults)
Factor.mults = 0
ve, _ = variable_elimination(ALARM, "B", ev, order=["A", "E"], verbose=True)
print("VE          P(B | +j,+m):", {k[0]: round(p, 6) for k, p in ve.table.items()},
      " multiplications:", Factor.mults)


# ---- block 7 ----
def chain_net(n):
    fs = [cpt("X1", [], {(): 0.5})]
    for i in range(2, n + 1):
        fs.append(cpt(f"X{i}", [f"X{i-1}"], {(f"+x{i-1}",): 0.9, (f"-x{i-1}",): 0.2}))
    return fs

for n in [4, 8, 12]:
    net = chain_net(n)
    Factor.mults = 0
    e = enumeration_inference(net, f"X{n}", {})
    m_enum = Factor.mults
    Factor.mults = 0
    v, _ = variable_elimination(net, f"X{n}", {}, order=[f"X{i}" for i in range(1, n)])
    print(f"n={n:2d}  P(+x{n}) enum={e.table[(f'+x{n}',)]:.4f} ({m_enum:5d} mults)"
          f"   VE={v.table[(f'+x{n}',)]:.4f} ({Factor.mults:3d} mults)")


# ---- block 8 ----
star = [cpt("Z", [], {(): 0.3})] + [
    cpt(c, ["Z"], {("+z",): 0.8, ("-z",): 0.1}) for c in ["A", "B", "C", "D"]]
for order in (["A", "B", "C", "Z"], ["Z", "A", "B", "C"]):
    print("order", order)
    res, largest = variable_elimination(star, "D", {}, order, verbose=True)
    print(f"  P(+d) = {res.table[('+d',)]:.4f}   largest new factor: {largest} variables")


# ---- block 9 ----
def make_graph(edges):
    children, parents = {}, {}
    for u, v in edges:
        children.setdefault(u, set()).add(v); parents.setdefault(v, set()).add(u)
        children.setdefault(v, set()); parents.setdefault(u, set())
    return children, parents

def descendants(children, node):
    out, stack = set(), [node]
    while stack:
        for c in children[stack.pop()]:
            if c not in out:
                out.add(c); stack.append(c)
    return out

def triple_active(g, a, b, c, evidence):
    children, parents = g
    if b in children[a] and b in children[c]:           # a -> b <- c : common effect
        return b in evidence or bool(descendants(children, b) & evidence)
    return b not in evidence                             # chain or common cause

def undirected_paths(g, x, y, path=None):
    children, parents = g
    path = path or [x]
    if path[-1] == y:
        yield path; return
    for n in sorted(children[path[-1]] | parents[path[-1]]):
        if n not in path:
            yield from undirected_paths(g, x, y, path + [n])

def d_separated(g, x, y, evidence=()):
    ev = set(evidence)
    for p in undirected_paths(g, x, y):
        if all(triple_active(g, p[i], p[i + 1], p[i + 2], ev) for i in range(len(p) - 2)):
            return False, p                  # found an active path
    return True, None

def check(g, x, y, ev=()):
    sep, p = d_separated(g, x, y, ev)
    given = ("| " + ",".join(ev)) if ev else ""
    verdict = "independent" if sep else "NOT guaranteed, active path " + "-".join(p)
    print(f"  {x} _|_ {y} {given:<6} : {verdict}")

print("Causal chain X->Y->Z"); g = make_graph([("X", "Y"), ("Y", "Z")])
check(g, "X", "Z"); check(g, "X", "Z", ["Y"])
print("Common cause X<-Y->Z"); g = make_graph([("Y", "X"), ("Y", "Z")])
check(g, "X", "Z"); check(g, "X", "Z", ["Y"])
print("Common effect X->Y<-Z, Y->W"); g = make_graph([("X", "Y"), ("Z", "Y"), ("Y", "W")])
check(g, "X", "Z"); check(g, "X", "Z", ["Y"]); check(g, "X", "Z", ["W"])
print("Traffic: L->R->T<-B, T->T'")
g = make_graph([("L", "R"), ("R", "T"), ("B", "T"), ("T", "T'")])
check(g, "L", "T'", ["T"]); check(g, "L", "B"); check(g, "L", "B", ["T"])
check(g, "L", "B", ["T'"]); check(g, "L", "B", ["T", "R"])


# ---- block 10 ----
alarm_g = make_graph([("B", "A"), ("E", "A"), ("A", "J"), ("A", "M")])
print("Alarm net d-separation:")
check(alarm_g, "B", "E"); check(alarm_g, "B", "E", ["A"]); check(alarm_g, "B", "E", ["J"])
check(alarm_g, "J", "M"); check(alarm_g, "J", "M", ["A"])

def p_plus_b(evidence):
    res, _ = variable_elimination(ALARM, "B", evidence,
                                  [v for v in "EAJM" if v not in evidence])
    return res.table[("+b",)]

print("Explaining away, in numbers:")
print(f"  P(+b)          = {p_plus_b({}):.4f}")
print(f"  P(+b | +e)     = {p_plus_b({'E': '+e'}):.4f}   (B, E independent: no change)")
print(f"  P(+b | +a)     = {p_plus_b({'A': '+a'}):.4f}")
print(f"  P(+b | +a, +e) = {p_plus_b({'A': '+a', 'E': '+e'}):.4f}   (earthquake explains the alarm)")


# ---- block 11 ----
# Recitation 8, problem 4: one joint table over three binary variables.
VARS_ABC = ("A", "B", "C")
P_ABC = {("a1", "b1", "c1"): 0.18, ("a1", "b1", "c0"): 0.02,
         ("a1", "b0", "c1"): 0.12, ("a1", "b0", "c0"): 0.08,
         ("a0", "b1", "c1"): 0.09, ("a0", "b1", "c0"): 0.21,
         ("a0", "b0", "c1"): 0.03, ("a0", "b0", "c0"): 0.27}

def prob(joint, vars_, **fixed):
    """P(fixed values): add up every row that agrees with them (sums out the rest)."""
    return sum(p for o, p in joint.items()
               if all(o[vars_.index(v)] == val for v, val in fixed.items()))

P = lambda **kw: prob(P_ABC, VARS_ABC, **kw)
# (a) normalization trick: select the b0 rows, normalize, read off (a1, b0, c1).
print("(a) select+normalize :", round(condition(P_ABC, VARS_ABC, {"B": "b0"})[("a1", "b0", "c1")], 4))
# (b) product rule: P(a1, c1 | b0) = P(a1, b0, c1) / P(b0).
print("(b) product rule     :", round(P(A="a1", B="b0", C="c1") / P(B="b0"), 4))
# (c) the marginal P(A, C): sum B out.
print("(c) P(A,C)           :", {(a, c): round(P(A=a, C=c), 2) for a in ("a1", "a0") for c in ("c1", "c0")})
# (d) Bayes' rule with P(b0 | a1, c1) (the recitation gives it as 0.4; we check that too).
p_b0_given_a1c1 = P(A="a1", B="b0", C="c1") / P(A="a1", C="c1")
print("(d) Bayes' rule      :", round(p_b0_given_a1c1 * P(A="a1", C="c1") / P(B="b0"), 4),
      f"  using P(b0|a1,c1) = {p_b0_given_a1c1:.2f}")
# (e) chain rule P(A)P(B|A)P(C|A,B), simplified by an ASSUMED independence.
p_c1_a1b1 = P(A="a1", B="b1", C="c1") / P(A="a1", B="b1")          # 0.9
print("(e-i)  assume A _|_ B     : P(a1)P(b1)P(c1|a1,b1) =",
      round(P(A="a1") * P(B="b1") * p_c1_a1b1, 4), "  table says", P(A="a1", B="b1", C="c1"))
p_b1_a1, p_c1_a1 = P(A="a1", B="b1") / P(A="a1"), P(A="a1", C="c1") / P(A="a1")
print("(e-ii) assume B _|_ C | A : P(a1)P(b1|a1)P(c1|a1) =",
      round(P(A="a1") * p_b1_a1 * p_c1_a1, 4), "  table says", P(A="a1", B="b1", C="c1"))
# (f) A _|_ B ?  Need P(a,b) = P(a)P(b) for ALL four pairs.
ok_f = all(abs(P(A=a, B=b) - P(A=a) * P(B=b)) < 1e-12 for a in ("a1", "a0") for b in ("b1", "b0"))
print("(f) A _|_ B      :", ok_f)
# (g) B _|_ C | A ?  Need P(b,c|a) = P(b|a)P(c|a) for ALL eight triples.
bad = [(a, b, c) for a in ("a1", "a0") for b in ("b1", "b0") for c in ("c1", "c0")
       if abs(P(A=a, B=b, C=c) / P(A=a) - P(A=a, B=b) / P(A=a) * P(A=a, C=c) / P(A=a)) > 1e-12]
print("(g) B _|_ C | A  :", not bad, "  first counterexample:", bad[0])


# ---- block 12 ----
# Recitation 8, problem 7.  P(A), P(G | A) with one missing entry x.
P_act = {"sleep": 0.3, "study": 0.4, "party": 0.3}
P_pass_given_act = {"sleep": 0.3, "study": 0.9, "party": 0.2}
x_fail = 1 - P_pass_given_act["study"]                     # (a) each conditional row sums to 1
print(f"(a) x = P(fail | study) = {x_fail:.1f}")
print(f"(c) P(pass, study) = P(study) P(pass|study) = {P_act['study'] * 0.9:.2f}")

def is_chain_rule(terms, all_vars):
    """terms: list of (variable, conditioning set). A valid chain-rule expansion
    introduces each variable exactly once, conditioned on exactly those introduced before."""
    seen = []
    for var, given in terms:
        if var in seen or set(given) != set(seen):
            return False
        seen.append(var)
    return sorted(seen) == sorted(all_vars)

options = {"P(A)P(V|A)P(G|A,V)": [("A", ""), ("V", "A"), ("G", "AV")],
           "P(V)P(A|V)P(G|V,A)": [("V", ""), ("A", "V"), ("G", "VA")],
           "P(G)P(G|A)P(G|A,V)": [("G", ""), ("G", "A"), ("G", "AV")],
           "P(G)P(A|V)P(G|A,V)": [("G", ""), ("A", "V"), ("G", "AV")],
           "P(G)P(A|G)P(V|G,A)": [("G", ""), ("A", "G"), ("V", "GA")]}
for name, terms in options.items():
    print(f"(e) {name:<20} valid chain rule? {is_chain_rule(terms, 'AVG')}")

# (g) Bayes' rule with the GIVEN P(fail) = 0.35 ... and with the P(fail) the tables imply.
p_fail_implied = sum(P_act[a] * (1 - P_pass_given_act[a]) for a in P_act)
print(f"(g) P(sleep | fail) = 0.3*0.7/0.35 = {0.3 * 0.7 / 0.35:.2f}"
      f"   (tables imply P(fail) = {p_fail_implied:.2f}, giving {0.3 * 0.7 / p_fail_implied:.3f})")


# ---- block 13 ----
# Recitation 8, problem 6: G -> A -> S <- B, with the recitation's CPTs.
DISEASE = [cpt("G", [], {(): 0.1}),
           cpt("A", ["G"], {("+g",): 1.0, ("-g",): 0.1}),
           cpt("B", [], {(): 0.4}),
           cpt("S", ["A", "B"], {("+a", "+b"): 1.0, ("+a", "-b"): 0.9,
                                 ("-a", "+b"): 0.8, ("-a", "-b"): 0.1})]

def ask(net, query, evidence):
    """P(+query | evidence) by variable elimination over all the other variables."""
    names = [f.vars[-1] for f in net]              # cpt() puts the child last
    hidden = [v for v in names if v != query and v not in evidence]
    res, _ = variable_elimination(net, query, evidence, hidden)
    return res.table[("+" + query.lower(),)]

world = {"G": "+g", "A": "+a", "B": "+b", "S": "+s"}
p_world = 1.0
for f in DISEASE:
    p_world *= f.table[tuple(world[v] for v in f.vars)]
print(f"(a) P(+g,+a,+b,+s) = {p_world:.4f}")
print(f"(b) P(+a)          = {ask(DISEASE, 'A', {}):.4f}")
print(f"(c) P(+a | +b)     = {ask(DISEASE, 'A', {'B': '+b'}):.4f}")
print(f"(d) P(+a | +s, +b) = {ask(DISEASE, 'A', {'S': '+s', 'B': '+b'}):.4f}")
print(f"(e) P(+g | +a)     = {ask(DISEASE, 'G', {'A': '+a'}):.4f}")
print(f"(f) P(+g | +b)     = {ask(DISEASE, 'G', {'B': '+b'}):.4f}")
print(f"    P(+g | +b, +s) = {ask(DISEASE, 'G', {'B': '+b', 'S': '+s'}):.4f}   (S observed: the v-structure opens)")


# ---- block 14 ----
R9_EDGES = [("A", "B"), ("A", "C"), ("B", "D"), ("D", "F"), ("E", "F"), ("D", "G")]
g9 = make_graph(R9_EDGES)
par9 = g9[1]
print("(a) joint =", " ".join(f"P({v}|{','.join(sorted(par9[v]))})" if par9[v] else f"P({v})"
                            for v in "ABCDEFG"))
for v in "ADF":                        # (b) each variable has 4 values
    k = len(par9[v])
    print(f"(b) CPT at {v}: {k} parent(s) -> 4^{k + 1} = {4 ** (k + 1)} entries")
print("(c) guaranteed?")
for a, b, ev in [("B", "C", []), ("A", "F", []), ("D", "E", ["F"]), ("E", "A", ["D"]),
                 ("F", "G", ["D"]), ("B", "F", ["D"]), ("C", "G", []), ("D", "E", [])]:
    check(g9, a, b, ev)


# ---- block 15 ----
from itertools import combinations

CHAIN9 = [cpt("A", [], {(): 0.8}), cpt("B", ["A"], {("+a",): 0.9, ("-a",): 0.6}),
          cpt("C", ["B"], {("+b",): 0.8, ("-b",): 0.8}),
          cpt("D", ["C"], {("+c",): 0.25, ("-c",): 0.5})]
joint9 = CHAIN9[0]
for f in CHAIN9[1:]:
    joint9 = joint9.join(f)

def independent_in_numbers(joint, u, v):
    """Does P(u, v) = P(u) P(v) hold in every cell of this specific joint?"""
    puv = joint
    for w in joint.vars:
        if w not in (u, v):
            puv = puv.sum_out(w)
    pu, pv = puv.sum_out(v), puv.sum_out(u)
    iu, iv = puv.vars.index(u), puv.vars.index(v)
    return all(abs(p - pu.table[(a[iu],)] * pv.table[(a[iv],)]) < 1e-12
               for a, p in puv.table.items())

chain_g = make_graph([("A", "B"), ("B", "C"), ("C", "D")])
for u, v in combinations("ABCD", 2):
    print(f"{u},{v}: graph guarantees independence? {d_separated(chain_g, u, v)[0]!s:<5}"
          f"   numbers independent? {independent_in_numbers(joint9, u, v)}")


# ---- block 16 ----
from math import prod

def is_dag(nodes, edges):
    """Kahn's algorithm: repeatedly peel off nodes with no incoming edges."""
    indeg = {n: 0 for n in nodes}
    for u, v in edges:
        indeg[v] += 1
    ready, peeled = [n for n in nodes if indeg[n] == 0], 0
    while ready:
        n = ready.pop()
        peeled += 1
        for u, v in edges:
            if u == n:
                indeg[v] -= 1
                if indeg[v] == 0:
                    ready.append(v)
    return peeled == len(nodes)              # leftovers means a cycle

NEEDED = {("A", "I"), ("W", "I"), ("I", "D")}
CANDIDATES = {"(i)":   [("A", "I"), ("W", "I"), ("I", "D")],
              "(ii)":  [("W", "A"), ("A", "I"), ("W", "I"), ("I", "D")],
              "(iii)": [("D", "A"), ("A", "I"), ("W", "I"), ("I", "D")],
              "(iv)":  [("W", "I"), ("I", "D")]}
for name, edges in CANDIDATES.items():
    print(f"(a) net {name:<5} acyclic={is_dag('AWID', edges)!s:<5} "
          f"has every stated influence={NEEDED <= set(edges)}")

def cpt_size(dom, child, parents):
    return dom[child] * prod(dom[p] for p in parents)

dom = dict.fromkeys("AWIECD", 3)
PLANE = {"A": [], "W": [], "I": ["A", "W"], "E": ["I"], "C": ["I"], "D": ["C", "E"]}
print("(b) entries in P(I | A, W):", cpt_size(dom, "I", PLANE["I"]))
before = sum(cpt_size(dom, v, PLANE[v]) for v in "ECD")
dom["EC"] = dom["E"] * dom["C"]                      # merged variable: 9 values
after = cpt_size(dom, "EC", ["I"]) + cpt_size(dom, "D", ["EC"])
print(f"(d) P(E|I)+P(C|I)+P(D|C,E) = {before};  P(EC|I)+P(D|EC) = {after};  change {after - before:+d}")
g_plane = make_graph([(u, c) for c, ps in PLANE.items() for u in ps])
for a, b, ev in [("E", "C", []), ("W", "D", ["I"]), ("A", "W", ["D"]), ("A", "C", ["E"])]:
    check(g_plane, a, b, ev)


# ---- block 17 ----
g_pac = make_graph([("C", "B"), ("C", "D"), ("B", "A"), ("D", "E"),
                    ("A", "G"), ("E", "G"), ("G", "F")])
print("Pac Net:")
check(g_pac, "C", "F", ["A", "E"]); check(g_pac, "B", "D", ["F"]); check(g_pac, "B", "D", [])
pac_par = g_pac[1]
print("  CPT entries (sum of entries):",
      ", ".join(f"{v} {2 ** (len(pac_par[v]) + 1)} ({2 ** len(pac_par[v])})" for v in "ABCDEFG"))
print("X -> A -> B <- C <- Y,  B -> D,  A -> E:")
g_xy = make_graph([("X", "A"), ("A", "B"), ("C", "B"), ("Y", "C"), ("B", "D"), ("A", "E")])
for ev in [[], ["A"], ["B"], ["C"], ["D"], ["E"], ["B", "A"], ["D", "C"]]:
    check(g_xy, "X", "Y", ev)


# ---- block 18 ----
from itertools import permutations

R10 = [cpt("A", [], {(): 0.25}),
       cpt("B", ["A"], {("+a",): 0.5, ("-a",): 0.25}),
       cpt("C", ["A"], {("+a",): 0.2, ("-a",): 0.6}),
       cpt("D", ["B"], {("+b",): 0.6, ("-b",): 0.8}),
       cpt("E", ["B"], {("+b",): 0.25, ("-b",): 0.1})]
print(f"(a) P(+b|+a) = 0.5,  P(+a,+b) = {0.25 * 0.5}, "
      f" P(+a|+b) = {ask(R10, 'A', {'B': '+b'}):.4f}")
print("(b) P(E | +c), eliminating B first:")
res, _ = variable_elimination(R10, "E", {"C": "+c"}, ["B", "D", "A"], verbose=True)
print("    P(+e | +c) =", round(res.table[("+e",)], 4))
print("(b-v) P(A | -c): largest new factor for every elimination order")
for order in permutations("BDE"):
    _, largest = variable_elimination(R10, "A", {"C": "-c"}, list(order))
    print(f"    order {''.join(order)}: {largest} variable(s) -> {2 ** largest} entries")


# ---- block 19 ----
def ve_scopes(factors, order, show=True):
    """Simulate VE on scopes. factors: list of (free vars, evidence vars absorbed).
    Returns the largest number of entries in any factor created (binary variables)."""
    fs = [(frozenset(f), frozenset(e)) for f, e in factors]
    largest = 0
    for h in order:
        used = [f for f in fs if h in f[0]]
        new = (frozenset().union(*(f[0] for f in used)) - {h},
               frozenset().union(*(f[1] for f in used)))
        fs = [f for f in fs if h not in f[0]] + [new]
        largest = max(largest, 2 ** len(new[0]))
        if show:
            name = lambda f: ("f(" + ",".join(sorted(f[0])) + ")"
                              + (" [uses evidence " + ",".join(sorted(f[1])) + "]" if f[1] else ""))
            print(f"  eliminate {h}: join {', '.join(name(f) for f in used)}  ->  {name(new)}")
    return largest

# Recitation 10, problem 4: B -> A <- D, A -> C, C -> E, B -> E.  Query P(B | +e).
P4 = [("ABD", ""), ("B", ""), ("CA", ""), ("D", ""), ("BC", "E")]
print("Pacman's order A, D, C:")
base = ve_scopes(P4, "ADC")
for order in ["ACD", "CAD", "CDA", "DAC", "DCA"]:
    size = ve_scopes(P4, order, show=False)
    print(f"  order {order}: largest factor {size} entries" + ("  (better)" if size < base else ""))
g_p4 = make_graph([("B", "A"), ("D", "A"), ("A", "C"), ("C", "E"), ("B", "E")])
check(g_p4, "D", "E", ["C"])


# ---- block 20 ----
PONG = [("", "W"), ("", "T"), ("M", "W"), ("V", "WT"), ("L", "T"), ("R", ""), ("CRMV", "")]
print("P(C | +w, -t), order L, M, R, V:")
ve_scopes(PONG, "LMRV")
g_pong = make_graph([("W", "M"), ("W", "V"), ("T", "V"), ("T", "L"),
                     ("M", "C"), ("V", "C"), ("R", "C")])
check(g_pong, "L", "C", ["W", "T"])
