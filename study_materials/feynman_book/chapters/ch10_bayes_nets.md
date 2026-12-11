# Chapter 10 — Reasoning With Maybe: Probability and Bayes' Nets

You are on vacation, a thousand miles from home, and your phone buzzes. It is your neighbor John: "Your burglar alarm is going off." Should you panic? Well, John sometimes confuses the phone ringing with the alarm. And the alarm itself goes off sometimes for earthquakes, which are rare but not unheard of where you live. Ten minutes later Mary, your other neighbor, calls too. Now what do you believe?

Notice what kind of question this is. Nothing here is certain. Every link in the chain is a *maybe*: maybe there was a burglar, maybe it was an earthquake, maybe the alarm went off, maybe John heard it. And yet you are not helpless. You have a feeling that two calls are more alarming than one, and that hearing about an earthquake on the radio would make you relax. This chapter is about turning those feelings into arithmetic. By the end you will compute, exactly, that after both John and Mary call, the chance of a burglary is about 28 percent. And you will see why the obvious way of computing that number blows up, and how a little bookkeeping trick saves you.

The whole business rests on a handful of rules about probability tables. Let me show you the tables first.

## The probability toolkit: joint, marginal, conditional

### The puzzle

Suppose I tell you everything there is to know about tomorrow's weather in the form of one table. Two variables: temperature $T \in \{\text{hot}, \text{cold}\}$ and weather $W \in \{\text{sun}, \text{rain}\}$. Each of the four combinations gets a number, and the numbers add to 1. That table is called the *joint distribution* $P(T, W)$, and here is the remarkable thing: it is *all* you ever need. Any question you can ask about $T$ and $W$ ("how likely is hot?", "if it's cold, how likely is rain?") can be answered by adding and dividing entries of this one table.

Each variable here is a *random variable*: some aspect of the world we're unsure about, with a *domain* of values it can take, just like a variable in a CSP. The difference from a CSP is that instead of saying which combinations are *allowed*, we say how *likely* each combination is.

### The code

```python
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
```

```text
P(T)        = {'hot': 0.5, 'cold': 0.5}
P(W)        = {'sun': 0.6, 'rain': 0.4}
P(T,W|cold) = {('cold', 'sun'): 0.4, ('cold', 'rain'): 0.6}
P(hot OR sun) = 0.7
```

### What just happened

Three operations, and you will use them for the rest of the course.

*Marginalizing* (summing out) answers "what about $T$ alone?" We walk through the table and pile up every row with the same value of $T$, ignoring $W$. Hot rows: $0.4 + 0.1 = 0.5$. That is $P(\text{hot})$. The word *marginal* is old accounting language: people wrote the row sums in the margin of the ledger.

*Conditioning* answers "now that I know it's cold, what do I believe?" The trick is beautiful. Throw away every row that contradicts what you know. The rows that are left, $0.2$ and $0.3$, have the right *shape* (rain is 1.5 times as likely as sun) but the wrong *size*: they add to $0.5$, not 1. So divide by $0.5$. You get $P(\text{sun}\mid\text{cold}) = 0.4$ and $P(\text{rain} \mid \text{cold}) = 0.6$. Why is dividing by the sum the right thing? Because the sum of the selected rows *is* $P(\text{cold})$, and the definition of conditional probability is exactly

$$P(a \mid b) = \frac{P(a, b)}{P(b)}.$$

The professionals call this the *normalization trick*: select, then normalize, and you never need to compute $P(b)$ separately. Remember it; we'll use it a dozen times.

An *event* is just a set of outcomes, so "hot or sun" is three rows of the table and its probability is their sum, $0.7$.

### Inference by enumeration

Now let me make the table bigger, so that some variables are neither the thing we ask about nor the thing we know. Add season $S$. We ask about a *query* variable $Q$, we know some *evidence* $e$, and everything else is *hidden*, $H$. The recipe is the same three moves: select rows matching the evidence, sum out the hidden variables, normalize.

```python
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
```

```text
P(W)              = {'sun': 0.65, 'rain': 0.35}
P(W | winter)     = {'sun': 0.5, 'rain': 0.5}
P(W | winter,hot) = {'sun': 0.667, 'rain': 0.333}
```

Every time we learn something, our belief about $W$ shifts. Learning "winter" makes rain more likely (from $0.35$ up to $0.5$); then learning "hot" swings it back toward sun. This is the entire theory of inference, done. Any question, any evidence: select, sum, normalize.

So why isn't this the end of the chapter? Count the rows. With $n$ variables each having $d$ values, the joint table has $d^n$ entries. Thirty yes/no variables is a billion numbers. You can't store it, you can't learn it from data, and you certainly can't sum over it every time your phone rings. Hold that thought.

<div class="algo" markdown="1">
**Algorithm card — Inference by enumeration (from a joint table)**

1. **Select** the entries consistent with the evidence $e$.
2. **Sum out** the hidden variables $H$ to get $P(Q, e)$.
3. **Normalize**: divide by $Z = \sum_q P(q, e) = P(e)$.

$$P(Q \mid e) = \frac{1}{Z}\sum_{h} P(Q, h, e), \qquad P(a\mid b) = \frac{P(a,b)}{P(b)}, \qquad P(x_1) = \sum_{x_2} P(x_1, x_2)$$

*Exact:* yes. *Time and space:* $O(d^n)$ for $n$ variables with domain size $d$. Hopeless beyond a handful of variables.
</div>

<div class="world" markdown="1">
**Out in the world**

- **Contingency tables in epidemiology** — a 2x2 table of exposure versus disease is a joint distribution; risk ratios are conditionals read off it by exactly this select-and-normalize move.
- **Database query engines** — "select rows where..., group by..., sum" is the same three steps; probabilistic databases literally run inference as SQL.
- **Ghostbusters-style sensor fusion** — in the CS188 demo, a noisy color reading is turned into a belief over grid cells by conditioning, the same operation a robot uses to interpret a range sensor.
</div>

## Product rule, chain rule, Bayes' rule, and independence

### The puzzle

The joint table is too big to write down. So let's find a way to *build* it out of smaller pieces. Here is the key identity, which is nothing more than the definition of conditional probability turned around:

$$P(x, y) = P(x \mid y)\, P(y).$$

That's the *product rule*. Apply it again and again and you get the *chain rule*, which says any joint can be written as a product of conditionals, one variable at a time:

$$P(x_1, x_2, \ldots, x_n) = \prod_{i=1}^{n} P(x_i \mid x_1, \ldots, x_{i-1}).$$

This is always true, for any distribution, in any order. It doesn't save anything yet, because the last factor conditions on everything. The saving comes from *independence*: when some of those conditioning variables turn out not to matter.

And if you write the product rule both ways, $P(x \mid y)P(y) = P(y \mid x)P(x)$, you get *Bayes' rule*, which lets you flip a conditional around. That matters because the world usually hands us probabilities in the *causal* direction ("how often does a cavity make the probe catch?") while we need the *diagnostic* direction ("the probe caught; how likely is a cavity?").

### The code

```python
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
```

```text
P(+test, D)  = {'d': 0.009, 'not d': 0.05}
P(D | +test) = {'d': 0.154, 'not d': 0.846}
P(hot,sun) = 0.40   P(hot)P(sun) = 0.30
P(hot,rain) = 0.10   P(hot)P(rain) = 0.20
P(cold,sun) = 0.20   P(cold)P(sun) = 0.30
P(cold,rain) = 0.30   P(cold)P(rain) = 0.20
P(+t | +cav)     = 0.6
P(+t | +cav, +k) = 0.6
P(+t)            = 0.2
P(+t | +k)       = 0.365
```

### What just happened

First, the medical test, the most famous surprise in probability. The test catches 90% of cases and only rarely raises a false alarm, yet a positive result means only about a 15% chance you're sick. Why? Look at the unnormalized line. Out of every 10,000 people, 90 are true positives and about 495 are false positives from the enormous healthy population. The prior wins. Notice we never computed $P(+\text{test})$ directly; the normalization trick did it for us. That is how Bayes' rule is always used in practice:

$$P(d \mid e) = \frac{P(e \mid d)\,P(d)}{P(e)} \;\propto\; P(e \mid d)\,P(d).$$

Second, independence. Two variables are *independent*, $X \perp Y$, when $P(x, y) = P(x)P(y)$ for *every* pair of values. Our weather table fails: $0.4 \neq 0.3$. Hot and sunny go together. One failing row is enough to kill independence.

Third, and this is the idea the whole rest of the chapter hangs on: *conditional* independence. I built the dentist's joint by multiplying three small tables, $P(\text{Cav})\,P(\text{Tooth}\mid\text{Cav})\,P(\text{Catch}\mid\text{Cav})$. Look at what comes out. Once you know there's a cavity, learning that the probe caught tells you nothing more about the toothache: $0.6$ either way. But if you *don't* know about the cavity, the catch is evidence about the toothache ($0.2$ jumps to about $0.37$), because both are symptoms of the same hidden cause. Toothache and Catch are not independent, but they are independent *given* Cavity:

$$P(t \mid k, c) = P(t \mid c) \quad\Longleftrightarrow\quad P(t, k \mid c) = P(t \mid c)\,P(k \mid c), \qquad T \perp K \mid C.$$

Look at how I specified that model: $1 + 2 + 2 = 5$ numbers instead of the $2^3 - 1 = 7$ of a full joint. Small saving here; enormous saving with many variables. That's a Bayes' net.

<div class="algo" markdown="1">
**Algorithm card — The rules of the game**

1. Product rule: $P(x, y) = P(x \mid y)P(y)$.
2. Chain rule: $P(x_1,\ldots,x_n) = \prod_i P(x_i \mid x_1,\ldots,x_{i-1})$ (true for any order).
3. Bayes' rule: $P(x \mid y) = \dfrac{P(y \mid x)P(x)}{P(y)}$, with $P(y) = \sum_x P(y\mid x)P(x)$.
4. Independence: $X \perp Y \iff P(x,y) = P(x)P(y)\ \forall x,y$.
5. Conditional independence: $X \perp Y \mid Z \iff P(x,y\mid z) = P(x\mid z)P(y\mid z)\ \forall x,y,z \iff P(x \mid y, z) = P(x \mid z)$.

*Proving* independence needs every entry. *Disproving* it needs one counterexample.
</div>

<div class="world" markdown="1">
**Out in the world**

- **Medical screening** — the base-rate effect above is why mammography and prostate cancer screening guidelines weigh false positives so heavily, and why positive screens are followed by a more specific test.
- **Spam filters** — naive Bayes classifiers assume words are conditionally independent given "spam/not spam," exactly the Cavity structure with thousands of symptoms; it was the basis of early filters like the one Paul Graham described in "A Plan for Spam."
- **Forensic statistics** — the "prosecutor's fallacy" is confusing $P(\text{evidence}\mid\text{innocent})$ with $P(\text{innocent}\mid\text{evidence})$, i.e. forgetting Bayes' rule.
</div>

<div class="trap" markdown="1">
**Watch out (exam traps)**

- $P(A=1) \ge P(A=1, B=1)$ is always true (a marginal sums nonnegative joint entries). $P(A=1 \mid B=1) \ge P(A=1)$ is *not* always true.
- $P(A=1 \mid B=1) \ge P(A=1, B=1)$ *is* always true, since $P(a,b) = P(a\mid b)P(b)$ and $P(b) \le 1$.
- Independence does not imply conditional independence, and conditional independence does not imply independence. You'll see both directions fail below.
- A conditional *family* $P(X \mid Y)$ as a table sums to $|Y|$, not 1.
</div>

## Bayes' nets: a joint distribution built from local pieces

### The puzzle

Back to the burglar. Five variables: Burglary $B$, Earthquake $E$, Alarm $A$, JohnCalls $J$, MaryCalls $M$. A full joint is $2^5 = 32$ numbers. But you don't *think* about this problem as 32 numbers. You think: burglaries and earthquakes happen on their own; either can set off the alarm; John and Mary each respond to the alarm, and they don't talk to each other. That story is a picture:

$$B \rightarrow A \leftarrow E, \qquad A \rightarrow J, \qquad A \rightarrow M.$$

A *Bayes' net* is exactly that picture made precise: a directed acyclic graph (one node per variable) plus, for each node, a *conditional probability table* (CPT) $P(X \mid \text{Parents}(X))$. The claim is that this specifies the entire joint:

$$P(x_1, \ldots, x_n) = \prod_{i=1}^n P(x_i \mid \text{parents}(X_i)).$$

Why should that be true? Write the chain rule in a topological order (parents before children). Each factor $P(x_i \mid x_1,\ldots,x_{i-1})$ conditions on everything before. The Bayes' net *assumes* that each variable, given its parents, is independent of its other predecessors, so each factor shrinks to $P(x_i \mid \text{parents}(X_i))$. The graph is a list of conditional independence assumptions in disguise.

To compute with these tables we need one data structure, which the course calls a *factor*: a table over some variables with a number for each assignment. A CPT is a factor. A joint is a factor. A conditional with the evidence plugged in is a factor. Two operations on factors do almost all the work: *join* (pointwise product, like a database join, not a matrix multiply) and *sum out* (marginalize).

### The code

```python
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
```

```text
Join on R:  P(R) x P(T|R) = P(R,T)
    +r  +t 0.0800
    +r  -t 0.0200
    -r  +t 0.0900
    -r  -t 0.8100
Sum out R:  P(T)
    +t 0.1700
    -t 0.8300
```

### What just happened

The `Factor` class is about 50 lines and it's the engine for the rest of the chapter. A factor is a dictionary from assignments to numbers. That's all.

`join` takes two tables and, for every pair of rows that *agree* on shared variables, multiplies the numbers. Joining $P(R)$ with $P(T \mid R)$ gives the four entries of $P(R, T)$: for instance $P(+r, +t) = 0.1 \times 0.8 = 0.08$. Those are the numbers on the lecture slide. Then `sum_out("R")` collapses the $R$ column: $P(+t) = 0.08 + 0.09 = 0.17$. (The slides warn that join and sum-out don't always produce a proper conditional table; they produce *some* factor, and only at the end do we normalize. That's fine.)

`condition` plugs in evidence. If we know $J = +j$, the CPT $P(J \mid A)$ becomes a two-row factor $P(+j \mid A)$ over $A$ alone. That's what the slides call a "specified family": its entries don't sum to 1 and they don't need to.

Now let's build the alarm network.

```python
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
```

```text
P(+b,-e,+a,+j,+m) = 0.000591
rows in full joint: 32   sum = 1.0
numbers stored in the CPTs: 20
N=  5, k=2: joint 2^N = 32   Bayes net N*2^(k+1) = 40
N= 30, k=3: joint 2^N = 1.07e+09   Bayes net N*2^(k+1) = 480
N=100, k=3: joint 2^N = 1.27e+30   Bayes net N*2^(k+1) = 1600
```

The probability of a whole story ("burglar, no earthquake, alarm, both call") is just five lookups multiplied together: $P(+b)P(-e)P(+a \mid +b,-e)P(+j \mid +a)P(+m \mid +a)$. Joining all five CPTs rebuilds the 32-row joint, and it sums to exactly 1. That's not luck: it's the chain rule guaranteeing the product of CPTs is a proper distribution.

And look at the size line. A node with $k$ Boolean parents needs a CPT with $2^{k+1}$ entries (half of which are redundant, since each row sums to 1). So $N$ nodes cost $O(N \cdot 2^{k+1})$ instead of $2^N$. For 30 variables with at most three parents each, that's 480 numbers instead of a billion. That's why Bayes' nets exist: a giant joint described by small local stories that a human expert can actually write down.

One more honest remark. The arrows *look* like causation, and when you draw them causally the net tends to be small and easy to elicit. But formally, arrows mean only conditional independence. You could draw the traffic net backwards, $T \rightarrow R$, and represent the same joint; you'd just need different numbers. (Sometimes the reversed net needs extra arrows to represent the same distribution, which is one reason causal nets are nicer.)

<div class="algo" markdown="1">
**Algorithm card — Bayes' net semantics**

1. A DAG with one node per variable, plus a CPT $P(X \mid \text{Parents}(X))$ at each node.
2. Joint = product of local CPTs:
$$P(x_1,\ldots,x_n) = \prod_{i=1}^n P(x_i \mid \text{parents}(X_i))$$
3. Local semantics: each node is conditionally independent of its non-descendants given its parents (equivalent to the global product formula).
4. Factor operations: **join** (pointwise product over union of variables), **sum out** (marginalize), **condition** (select evidence rows), **normalize**.

*Size:* $O(N \cdot 2^{k+1})$ for $N$ Boolean nodes with at most $k$ parents, versus $2^N$ for the joint. A net with no arcs can only represent fully independent variables; a fully connected net can represent any joint.
</div>

<div class="world" markdown="1">
**Out in the world**

- **Medical diagnosis** — Pathfinder (lymph-node pathology, 1980s) and later QMR-DT (a large two-layer disease/finding network) were classic Bayes' net diagnostic systems.
- **Microsoft Office's troubleshooters** — Windows troubleshooting wizards used Bayes' nets, and the Office Assistant drew on the Bayesian user models of Microsoft Research's Lumière project.
- **Spacecraft and aircraft health monitoring** — PS8's satellite net (component failures causing observable symptoms) is a small version of the fault-diagnosis models used for vehicle health management.
</div>

## Exact inference: enumeration, then variable elimination

### The puzzle

We want $P(B \mid +j, +m)$. The obvious way: build the whole joint (32 rows), select the rows with $+j, +m$, sum out $E$ and $A$, normalize. That's inference by enumeration, and it's always correct. But it is wasteful in a very specific way. Write it out:

$$P(B \mid j, m) = \alpha \sum_e \sum_a P(B)\,P(e)\,P(a \mid B, e)\,P(j \mid a)\,P(m\mid a).$$

$P(B)$ doesn't depend on $e$ or $a$, so why multiply it in four times? $P(e)$ doesn't depend on $a$. Pull them out:

$$P(B \mid j, m) = \alpha\, P(B) \sum_e P(e) \sum_a P(a \mid B, e)\,P(j \mid a)\,P(m\mid a).$$

It's the same move as $uwy + uwz + uxy + uxz + vwy + vwz + vxy + vxz = (u+v)(w+x)(y+z)$: sixteen multiplications become two. Now do the inner sum *first*. Its result depends on $B$ and $e$, so it is a little table, a factor $f_1(B, E)$. Then sum $e$ out of $P(e) f_1(B,e)$ to get $f_2(B)$. The idea is *interleave joining and summing*: sum out a variable as soon as you've gathered everything that mentions it. That's *variable elimination*.

### The code

```python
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
```

```text
Enumeration P(B | +j,+m): {'+b': 0.284172, '-b': 0.715828}  multiplications: 28
  eliminate A: joined 3 factors over ('B', 'E', 'A') -> new factor over ('B', 'E')
  eliminate E: joined 2 factors over ('E', 'B') -> new factor over ('B',)
VE          P(B | +j,+m): {'+b': 0.284172, '-b': 0.715828}  multiplications: 22
```

### What just happened

Both methods say the same thing: given that John and Mary both called, the probability of a burglary is about $0.284$. Two independent-ish witnesses took a one-in-a-thousand prior up to better than one-in-four. (Still, about 72% of the time it's a false alarm, mostly because the alarm's own 0.1% false-trigger rate gets applied to the 999 days in 1000 with no burglar.)

Watch the elimination trace. To eliminate $A$, VE gathered the three factors that mention $A$: $P(A\mid B,E)$, the conditioned $P(+j\mid A)$, and $P(+m\mid A)$. It joined them into a factor over $(B, E, A)$, summed out $A$, and was left with a factor over $(B, E)$. That's the $f_1(B,E)$ from the equation. Then $E$: join $P(E)$ with $f_1$, sum out, get $f_2(B)$. Finally join with $P(B)$ and normalize.

On five variables the savings are modest (22 versus 28 multiplications). The point shows up when the network grows. Here's a chain $X_1 \to X_2 \to \cdots \to X_n$ and the query $P(X_n)$.

```python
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
```

```text
n= 4  P(+x4) enum=0.6095 (   28 mults)   VE=0.6095 ( 12 mults)
n= 8  P(+x8) enum=0.6529 (  508 mults)   VE=0.6529 ( 28 mults)
n=12  P(+x12) enum=0.6634 ( 8188 mults)   VE=0.6634 ( 44 mults)
```

Enumeration doubles its work with every node. VE grows by a constant amount per node, because it marches down the chain carrying a two-entry message $P(X_i)$ and never building anything bigger. A chain is a special case of a *polytree*, a directed graph with no undirected cycles, and for polytrees VE eliminating from the leaves toward the roots runs in time linear in the size of the network.

### Ordering matters

VE's cost is set by the *largest factor it creates*. And which factors it creates depends on the elimination order. The lecture's example: a hidden cause $Z$ with four children $A, B, C, D$, and we want $P(D)$.

```python
star = [cpt("Z", [], {(): 0.3})] + [
    cpt(c, ["Z"], {("+z",): 0.8, ("-z",): 0.1}) for c in ["A", "B", "C", "D"]]
for order in (["A", "B", "C", "Z"], ["Z", "A", "B", "C"]):
    print("order", order)
    res, largest = variable_elimination(star, "D", {}, order, verbose=True)
    print(f"  P(+d) = {res.table[('+d',)]:.4f}   largest new factor: {largest} variables")
```

```text
order ['A', 'B', 'C', 'Z']
  eliminate A: joined 1 factors over ('Z', 'A') -> new factor over ('Z',)
  eliminate B: joined 1 factors over ('Z', 'B') -> new factor over ('Z',)
  eliminate C: joined 1 factors over ('Z', 'C') -> new factor over ('Z',)
  eliminate Z: joined 5 factors over ('Z', 'D') -> new factor over ('D',)
  P(+d) = 0.3100   largest new factor: 1 variables
order ['Z', 'A', 'B', 'C']
  eliminate Z: joined 5 factors over ('Z', 'A', 'B', 'C', 'D') -> new factor over ('A', 'B', 'C', 'D')
  eliminate A: joined 1 factors over ('A', 'B', 'C', 'D') -> new factor over ('B', 'C', 'D')
  eliminate B: joined 1 factors over ('B', 'C', 'D') -> new factor over ('C', 'D')
  eliminate C: joined 1 factors over ('C', 'D') -> new factor over ('D',)
  P(+d) = 0.3100   largest new factor: 4 variables
```

Same answer, very different work. Eliminate the leaves first and each step produces a factor over just $Z$ (summing $A$ out of $P(A\mid Z)$ gives all ones, in fact, which is the network telling you $A$ is irrelevant to $P(D)$). Eliminate $Z$ first and you must join *all five* CPTs, creating $f(A,B,C,D)$: everything becomes coupled to everything. With $n$ children instead of four, it's $2^n$ entries versus 2.

Is there always a good order? No. Finding the best order is itself NP-hard, and some networks have no order with small factors. Exact inference in Bayes' nets is NP-hard in general (you can encode 3-SAT in one). That's the opening for the next chapter, where we give up exactness and sample. But on real networks, VE is often dramatically better: the lecture's car insurance network needs about 227 million operations by enumeration versus 221 thousand by elimination.

<div class="algo" markdown="1">
**Algorithm card — Variable elimination**

1. Start with the CPTs as factors; **condition** each on the evidence.
2. While a hidden variable $H$ remains (choose by an ordering):
   join all factors mentioning $H$, **sum out** $H$, put the new factor back.
3. Join the remaining factors (all over the query $Q$) and **normalize**.

$$P(B\mid j,m) = \alpha\,P(B)\sum_e P(e)\underbrace{\sum_a P(a\mid B,e)P(j\mid a)P(m\mid a)}_{f_1(B,e)}$$

*Exact:* yes, same answer as enumeration. *Cost:* dominated by the largest factor created, exponential in its number of variables; depends heavily on the order. *Polytrees:* linear time (eliminate leaves toward roots). *General nets:* NP-hard. Enumeration: always exponential.
</div>

<div class="world" markdown="1">
**Out in the world**

- **Genetic linkage analysis** — programs like Superlink compute pedigree likelihoods by variable elimination on huge Bayes' nets, with much of the engineering effort spent on finding good elimination orders.
- **Probabilistic programming and inference libraries** — pgmpy (Python) implements exactly this `VariableElimination` routine; junction-tree engines (e.g. in HUGIN) are VE with the intermediate factors cached for reuse.
- **Error-correcting codes** — decoding turbo and LDPC codes (in Wi-Fi, 4G/5G) is belief propagation, the message-passing cousin of VE that is exact on polytrees and used approximately on graphs with cycles.
</div>

<div class="trap" markdown="1">
**Watch out (exam traps)**

- VE is *not* polynomial in general. "Exact inference in Bayes' nets is NP-hard" is true. "VE is linear for polytrees" is true.
- Size of a factor = number of entries (exponential in its number of unassigned variables). A selected (evidence) variable is *not* a dimension.
- Factors produced mid-VE need not sum to one. Only normalize at the very end.
- Eliminating a barren leaf (a hidden node with no evidence below it) produces an all-ones factor: you could have deleted it up front.
</div>

## Reading independence off the graph: d-separation

### The puzzle

We know the graph encodes "each node is independent of its non-descendants given its parents." But that's just the guarantee you build in. Are there *other* independences implied by the picture? Can I tell, just from the arrows, whether $B$ and $E$ are independent given that John called? Yes, and the method is called *d-separation*. It's based on a beautiful observation: any question about a path can be broken into overlapping triples of nodes, and there are only three kinds of triple.

**Causal chain** $X \to Y \to Z$ (low pressure causes rain causes traffic). $X$ and $Z$ are generally dependent; information flows along the chain. But *given* $Y$, they're independent: once you know it's raining, the pressure tells you nothing more about traffic. Observing the middle *blocks* the flow.

**Common cause** $X \leftarrow Y \rightarrow Z$ (a project deadline makes the forums busy *and* the lab full). Busy forums suggest a deadline, which suggests a full lab, so $X$ and $Z$ are dependent. Given $Y$, independent. Same as the chain: observing the middle blocks. That's our Toothache/Catch example.

**Common effect** $X \rightarrow Y \leftarrow Z$, the *v-structure* (rain and a ballgame both cause traffic). Here everything flips! Rain and ballgames are independent; one doesn't cause the other. But *given traffic*, they become dependent. If there's traffic and I learn there's no ballgame, rain becomes more likely. The two causes compete to explain the effect. This is *explaining away*, and it is the subtle case. Observing the middle (or any *descendant* of it, because seeing a descendant is indirect evidence about the middle) *activates* the path.

A path is *active* if every consecutive triple along it is active. One inactive triple blocks the whole path. $X$ and $Y$ are *d-separated* by evidence $Z$ if *no* path between them is active, and then $X \perp Y \mid Z$ is guaranteed for every set of CPTs.

### The code

```python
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
```

```text
Causal chain X->Y->Z
  X _|_ Z        : NOT guaranteed, active path X-Y-Z
  X _|_ Z | Y    : independent
Common cause X<-Y->Z
  X _|_ Z        : NOT guaranteed, active path X-Y-Z
  X _|_ Z | Y    : independent
Common effect X->Y<-Z, Y->W
  X _|_ Z        : independent
  X _|_ Z | Y    : NOT guaranteed, active path X-Y-Z
  X _|_ Z | W    : NOT guaranteed, active path X-Y-Z
Traffic: L->R->T<-B, T->T'
  L _|_ T' | T    : independent
  L _|_ B        : independent
  L _|_ B | T    : NOT guaranteed, active path L-R-T-B
  L _|_ B | T'   : NOT guaranteed, active path L-R-T-B
  L _|_ B | T,R  : independent
```

### What just happened

The checker does literally what the definition says. It lists every undirected path between the two nodes (ignoring arrow direction while walking), and for each path it slides a window of three nodes along it. For each window it asks one question: is the middle a *collider* (both arrows point into it)? If yes, the triple is active only when the middle or one of its descendants is observed. If no (chain or common cause, in either direction), the triple is active only when the middle is *not* observed. A single active path is enough to say "independence not guaranteed."

The canonical triples come out exactly as the story said. Now look at the traffic net, which is the lecture's example. $L$ and $B$ (low pressure and ballgame) are independent: the only path goes through the collider $T$. Observe $T$, or even just $T'$ (a descendant of $T$, say a traffic report), and the path opens. But observe $R$ as well and it closes again, because $R$ is the middle of the chain $L \to R \to T$. One blocked triple blocks the path.

Now let's check that the numbers agree with the graph, using the alarm network.

```python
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
```

```text
Alarm net d-separation:
  B _|_ E        : independent
  B _|_ E | A    : NOT guaranteed, active path B-A-E
  B _|_ E | J    : NOT guaranteed, active path B-A-E
  J _|_ M        : NOT guaranteed, active path J-A-M
  J _|_ M | A    : independent
Explaining away, in numbers:
  P(+b)          = 0.0010
  P(+b | +e)     = 0.0010   (B, E independent: no change)
  P(+b | +a)     = 0.3736
  P(+b | +a, +e) = 0.0033   (earthquake explains the alarm)
```

The graph says $B \perp E$, and indeed learning about an earthquake leaves $P(+b)$ at exactly $0.001$. The graph says $B$ and $E$ are *not* independent given $A$, and the numbers show it dramatically: an alarm alone raises burglary to about 37%, but alarm *plus* a known earthquake drops it back to about 0.3%. The earthquake explains the alarm away. That's the whole intuition behind relaxing when you hear about the quake on the radio, computed exactly.

A last subtlety, which the course emphasizes. d-separation gives *guaranteed* independences: those that hold for every choice of CPTs. A specific net might have extra independences hiding in its numbers (for example, if $P(T\mid R)$ happened to be the same for $+r$ and $-r$). The graph can't see those. "d-separated implies independent" is true; "d-connected implies dependent" is not guaranteed.

<div class="algo" markdown="1">
**Algorithm card — d-separation**

Query: is $X \perp Y \mid \{Z\}$ guaranteed?

1. Shade the evidence nodes.
2. Consider every undirected path from $X$ to $Y$.
3. A path is **active** iff every consecutive triple is active:
   - chain $A \to B \to C$ (either direction): active iff $B$ unobserved;
   - common cause $A \leftarrow B \rightarrow C$: active iff $B$ unobserved;
   - common effect $A \to B \leftarrow C$: active iff $B$ **or one of its descendants** is observed.
4. If no path is active, $X$ and $Y$ are d-separated: independence guaranteed. Otherwise not guaranteed.

Every node is independent of its non-descendants given its parents, and independent of *everything* given its **Markov blanket** (parents, children, children's other parents).
</div>

<div class="world" markdown="1">
**Out in the world**

- **Causal inference in medicine and economics** — Judea Pearl's backdoor criterion, used to decide which confounders to adjust for in observational studies, is stated in terms of d-separation.
- **Selection bias ("Berkson's paradox")** — conditioning on a common effect creates spurious correlation: among hospitalized patients, two unrelated diseases can look negatively correlated because either one gets you admitted. That's a v-structure with the middle observed.
- **Structure learning** — algorithms like PC (Spirtes, Glymour, Scheines) recover Bayes' net graphs from data by running conditional independence tests and matching them to d-separation patterns; PS8's "recover a minimal Bayes net" problem is a small version.
</div>

<div class="trap" markdown="1">
**Watch out (exam traps)**

- Observing a **descendant** of a v-structure's middle node activates it. Students forget this constantly.
- In a v-structure the ends are independent when *nothing* is observed. Observation *creates* dependence there, the opposite of chains and forks.
- "Are $X$ and $Z$ guaranteed independent?" A single counterexample CPT proves "no." For a chain, $P(+y\mid+x)=1, P(-y\mid-x)=1$ and similarly for $Z$ makes $X=Z$, clearly dependent.
- d-separation finds *guaranteed* independences only. Specific CPTs can add more.
- Markov blanket of $X$ = parents + children + children's other parents (not grandparents, not grandchildren).
</div>

## The whole chapter on one napkin

- A joint distribution answers everything; **select, sum out, normalize** is all of inference. But it has $d^n$ entries.
- $P(a \mid b) = P(a,b)/P(b)$. The **normalization trick** gets $P(b)$ for free: select matching rows, divide by their sum.
- **Bayes' rule** flips causal to diagnostic, $P(d\mid e) \propto P(e\mid d)P(d)$. Beware base rates: a 90%-sensitive test can still mean only 15%.
- **Conditional independence** is what makes models small. Independence and conditional independence do not imply each other.
- A **Bayes' net** = DAG + CPTs, with $P(x_1..x_n) = \prod_i P(x_i\mid \text{parents}(X_i))$. Size $O(N 2^{k+1})$ versus $2^N$. Arrows encode independence, not necessarily causation.
- **Factors** + **join** + **sum out** are the machinery. Enumeration joins everything first (always exponential). **Variable elimination** sums out each hidden variable as soon as possible.
- VE cost = size of the **largest factor**, which depends on the **elimination order**. Linear for polytrees, NP-hard in general.
- **d-separation**: chains and forks are blocked by observing the middle; **v-structures are opened** by observing the middle or any descendant. One blocked triple blocks a path; no active paths means guaranteed independence.
- Alarm net: $P(+b \mid +j,+m) \approx 0.284$; explaining away drops $P(+b\mid+a)\approx 0.37$ to $P(+b\mid +a,+e) \approx 0.003$.
