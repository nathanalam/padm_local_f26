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

## Recitation workout: one joint table, every rule

### The puzzle

Recitation 8 has a problem with a lovely name, "two kids in a trenchcoat." You get one joint table over three binary variables $A, B, C$, and you're asked to compute the *same* number, $P(a_1, c_1 \mid b_0)$, four different ways: by the normalization trick, by the product rule, through the marginal $P(A, C)$, and by Bayes' rule. Then you're asked whether $A \perp B$ and whether $B \perp C \mid A$. The point is that all the rules are one rule wearing different coats. If you ever get two different answers, you made an arithmetic slip, and that is a fine way to check your work on an exam.

Here's the table: $P(a_1) = 0.4$, $P(b_1) = 0.5$, and the eight joint entries are $0.18, 0.02, 0.12, 0.08$ for $a_1$ with $(b_1c_1, b_1c_0, b_0c_1, b_0c_0)$, and $0.09, 0.21, 0.03, 0.27$ for $a_0$ in the same order.

### The code

```python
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
```

```text
(a) select+normalize : 0.24
(b) product rule     : 0.24
(c) P(A,C)           : {('a1', 'c1'): 0.3, ('a1', 'c0'): 0.1, ('a0', 'c1'): 0.12, ('a0', 'c0'): 0.48}
(d) Bayes' rule      : 0.24   using P(b0|a1,c1) = 0.40
(e-i)  assume A _|_ B     : P(a1)P(b1)P(c1|a1,b1) = 0.18   table says 0.18
(e-ii) assume B _|_ C | A : P(a1)P(b1|a1)P(c1|a1) = 0.15   table says 0.18
(f) A _|_ B      : True
(g) B _|_ C | A  : False   first counterexample: ('a1', 'b1', 'c1')
```

### What just happened

Parts (a) through (d) all print $0.24$, as they must. Look at how each one gets there. The normalization trick never computes $P(b_0)$: it grabs the four $b_0$ rows ($0.12, 0.08, 0.03, 0.27$), which add to $0.5$, and divides. The product rule divides by $P(b_0) = 0.5$ explicitly. Bayes' rule goes the long way around through $P(b_0 \mid a_1, c_1) = 0.12/0.30 = 0.4$ and the marginal $P(a_1, c_1) = 0.3$ from part (c). (A small slip in the official solution to (b): it labels the $0.24$ as "$P(C = c_1 \mid A = a_1, B = b_0)$." The number is right, but it is $P(a_1, c_1 \mid b_0)$. The other conditional, $P(c_1 \mid a_1, b_0) = 0.12/0.20 = 0.6$, is a different thing.)

Part (e) is the one to understand deeply. The chain rule $P(A)P(B\mid A)P(C\mid A,B)$ is always true. An independence *assumption* lets you shorten a factor. Assume $A \perp B$ and the middle factor becomes $P(B)$: you get $0.4 \times 0.5 \times 0.9 = 0.18$, which matches the table, a hint that the assumption is right. Assume $B \perp C \mid A$ and the last factor becomes $P(C \mid A)$: you get $0.15$, which does *not* match $0.18$, so that assumption is false for this table. A wrong independence assumption doesn't crash anything. It just quietly gives you a different distribution.

Parts (f) and (g) settle it. $A \perp B$ holds in all four cells ($0.2 = 0.4 \times 0.5$, $0.3 = 0.6 \times 0.5$, and so on). $B \perp C \mid A$ fails, and one cell is enough: $P(b_1, c_1 \mid a_1) = 0.45$, but $P(b_1 \mid a_1) P(c_1 \mid a_1) = 0.5 \times 0.75 = 0.375$. The recitation's shortcut is the same fact in another form: $P(b_0 \mid a_1, c_1) = 0.4 \neq 0.5 = P(b_0 \mid a_1)$. Here is a table where variables are independent but *not* conditionally independent: the "neither implies the other" trap, live.

The same recitation has a second probability problem ("Chances are good") with an activity $A$, a visitor $V$ and a grade $G$. It's mostly reading tables, but two parts hide real ideas: which products are legal chain-rule expansions, and a Bayes' rule step that uses a *given* $P(G = \text{fail})$.

```python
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
```

```text
(a) x = P(fail | study) = 0.1
(c) P(pass, study) = P(study) P(pass|study) = 0.36
(e) P(A)P(V|A)P(G|A,V)   valid chain rule? True
(e) P(V)P(A|V)P(G|V,A)   valid chain rule? True
(e) P(G)P(G|A)P(G|A,V)   valid chain rule? False
(e) P(G)P(A|V)P(G|A,V)   valid chain rule? False
(e) P(G)P(A|G)P(V|G,A)   valid chain rule? True
(g) P(sleep | fail) = 0.3*0.7/0.35 = 0.60   (tables imply P(fail) = 0.49, giving 0.429)
```

Parts (a) and (c) are the two most basic moves in the book: a conditional row sums to one, and the product rule turns a conditional into a joint. Part (e) is worth a careful look, because the chain rule can be written in *any* order, but only in a specific shape: each variable appears once on the left of a bar, conditioned on exactly the variables that came before it. $P(G)P(A\mid G)P(V\mid G,A)$ looks odd (grade "before" activity, against the causal story), but it's a perfectly valid expansion. The two wrong options either use $G$ twice or forget to condition on what came before.

Part (h) of the problem asks which statements about normalizing are true. Normalizing divides every entry by the total so the entries sum to 1. It does *not* remove rows that disagree with evidence (that's *selecting*, a separate step), and it does not sum out hidden variables (that's *marginalizing*). Select, sum out, normalize: three distinct moves.

Part (f) is a nice reading exercise: in the $P(G \mid A, V)$ table, the two rows for $A = \text{party}$ are identical whether or not the visitor came ($0.2$ pass either way), so $P(G \mid \text{party}, V) = P(G \mid \text{party})$. That's conditional independence of $G$ and $V$ *for one value* of $A$, and only for that one: for sleep and study, the visitor matters.

And part (g) has a wrinkle you should know about. The official answer, $0.6$, follows Bayes' rule correctly *with the number the problem hands you*, $P(G = \text{fail}) = 0.35$. But that number isn't consistent with the problem's own tables: $\sum_a P(a)P(\text{fail} \mid a) = 0.21 + 0.04 + 0.24 = 0.49$. Using the tables throughout, $P(\text{sleep} \mid \text{fail}) = 0.21 / 0.49 \approx 0.43$. On an exam, use the number they give you; just know that the numbers in a made-up problem don't always agree with each other. Here's the honest lesson: Bayes' rule needs a denominator, and the denominator *is* a sum over the numerators you could have written for every value of $A$. If you compute it that way (the normalization trick), you can't get an inconsistent answer.

<div class="algo" markdown="1">
**Algorithm card — One number, four routes**

1. **Normalization trick:** select rows matching the evidence, divide by their sum.
2. **Product rule:** $P(x \mid y) = P(x, y) / P(y)$.
3. **Marginal first:** $P(x, z) = \sum_y P(x, y, z)$, then condition.
4. **Bayes' rule:** $P(x \mid y) = P(y \mid x) P(x) / P(y)$, with $P(y) = \sum_x P(y\mid x)P(x)$.

Chain rule in any order: each variable once, conditioned on exactly its predecessors. An independence assumption shortens a factor: $A \perp B \Rightarrow P(B\mid A) = P(B)$; $B \perp C \mid A \Rightarrow P(C\mid A, B) = P(C \mid A)$.

*Checking independence:* every cell must match; one mismatched cell disproves it.
</div>

<div class="trap" markdown="1">
**Watch out (exam traps)**

- Normalizing does not select evidence rows and does not sum out variables. It only rescales so the entries sum to 1.
- A wrong independence assumption still produces numbers. The only way to catch it is to compare against the true joint, cell by cell.
- $A \perp B$ held here while $B \perp C \mid A$ failed. Neither kind of independence implies the other.
- If a problem *gives* you $P(e)$, use it; if it doesn't, get it as the sum of the unnormalized numerators.
</div>

## Recitation workout: reading a Bayes' net

### The puzzle

Recitation 9 is a drill in *reading* a network. Given only the picture, you should be able to write the joint as a product, count the entries in any CPT, say which independences are guaranteed, and spot a graph that isn't a legal Bayes' net at all. And given the picture *plus* numbers, you should be able to answer any query. None of this needs new ideas; it needs the machinery we built, run carefully. So let's let the machine do the drill, and then I'll tell you the hand method it's following.

We'll warm up with a small numeric net from Recitation 8: a gene variant $G$ makes disease $A$ more likely, and diseases $A$ and $B$ (independent of each other) both cause symptom $S$. So $G \to A \to S \leftarrow B$.

### The code

```python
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
```

```text
(a) P(+g,+a,+b,+s) = 0.0400
(b) P(+a)          = 0.1900
(c) P(+a | +b)     = 0.1900
(d) P(+a | +s, +b) = 0.2267
(e) P(+g | +a)     = 0.5263
(f) P(+g | +b)     = 0.1000
    P(+g | +b, +s) = 0.1193   (S observed: the v-structure opens)
```

### What just happened

Part (a) is one lookup per node: $0.1 \times 1.0 \times 0.4 \times 1.0 = 0.04$. Part (b) sums out $G$: $P(+a) = 1.0(0.1) + 0.1(0.9) = 0.19$. Parts (c) and (f) are the d-separation payoff: $A$ and $B$ meet only at the collider $S$, and $G$ reaches $B$ only through that same collider, so with $S$ unobserved, learning $+b$ changes nothing. You could answer them without any arithmetic.

Part (d) is explaining away again. Given the symptom *and* disease $B$, disease $A$ is only a bit more likely than its prior ($0.227$ versus $0.19$), because $B$ already explains the symptom ($P(+s \mid -a, +b) = 0.8$). The hand computation is the normalization trick on two numbers: $P(+a)P(+b)P(+s\mid+a,+b) = 0.076$ against $P(-a)P(+b)P(+s\mid-a,+b) = 0.2592$. Part (e) is Bayes' rule up the arrow: $0.1/(0.1 + 0.09) \approx 0.526$. The last line is my addition, to show the other side of (f): once you observe $S$, the path $G \to A \to S \leftarrow B$ is open, and $B$ *does* change your belief about the gene.

Now the main drill. Recitation 9's first net has edges $A\to B$, $A \to C$, $B \to D$, $D \to F$, $E \to F$, $D \to G$.

```python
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
```

```text
(a) joint = P(A) P(B|A) P(C|A) P(D|B) P(E) P(F|D,E) P(G|D)
(b) CPT at A: 0 parent(s) -> 4^1 = 4 entries
(b) CPT at D: 1 parent(s) -> 4^2 = 16 entries
(b) CPT at F: 2 parent(s) -> 4^3 = 64 entries
(c) guaranteed?
  B _|_ C        : NOT guaranteed, active path B-A-C
  A _|_ F        : NOT guaranteed, active path A-B-D-F
  D _|_ E | F    : NOT guaranteed, active path D-F-E
  E _|_ A | D    : independent
  F _|_ G | D    : independent
  B _|_ F | D    : independent
  C _|_ G        : NOT guaranteed, active path C-A-B-D-G
  D _|_ E        : independent
```

Every answer matches the official key. The hand method is exactly what `check` does: list the undirected paths, cut them into triples, and ask of each triple "chain/fork with the middle observed, or collider with nothing at or below it observed?" Either one kills the path.

One honest correction. For $E \perp A \mid D$ and $D \perp E$, the official solution argues through a collider "$E \to G \leftarrow D$." Look at the figure again: $G$'s only parent is $D$ (the solution's own factorization says $P(G \mid D)$). The arrows from $D$ and $E$ cross, so the collider is actually $D \to F \leftarrow E$. The conclusions are still right (that collider is unobserved, with no observed descendants, so it blocks), but the reason is $F$, not $G$. Notice that the very same collider is what makes $D \perp E \mid F$ *false*.

Part (d) of that problem asks a different kind of question: given actual CPTs for the chain $A \to B \to C \to D$, which *unconditional* independences do the *numbers* imply? The tables are $P(+a) = 0.8$; $P(+b\mid+a) = 0.9$, $P(+b\mid -a) = 0.6$; $P(+c \mid +b) = P(+c\mid -b) = 0.8$; $P(+d\mid+c) = 0.25$, $P(+d \mid -c) = 0.5$.

```python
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
```

```text
A,B: graph guarantees independence? False   numbers independent? False
A,C: graph guarantees independence? False   numbers independent? True
A,D: graph guarantees independence? False   numbers independent? True
B,C: graph guarantees independence? False   numbers independent? True
B,D: graph guarantees independence? False   numbers independent? True
C,D: graph guarantees independence? False   numbers independent? False
```

The graph guarantees nothing here: every pair is connected by an active chain. But the numbers have a hidden independence. $P(+c \mid b)$ is $0.8$ no matter what $B$ is, so the arrow $B \to C$ carries no information. The official answer lists $A \not\perp B$, $C \not\perp D$, $B \perp C$. That's right as far as it goes, but the code shows three more independences that follow: once the $B \to C$ link is dead, *nothing* upstream of it ($A$ or $B$) can tell you anything about anything downstream ($C$ or $D$). So $A \perp C$, $A \perp D$, $B \perp D$ also hold. This is the "d-connected does not imply dependent" point from earlier, with real numbers.

Now problem 2, the airplane net. The story says air traffic $A$ and weather $W$ affect inbound arrivals $I$, and $I$ affects departures $D$. Which graphs could represent that? And then, on an extended net with $I \to E$, $I \to C$, $C \to D$, $E \to D$ and every variable ternary, how big are the CPTs, and what happens if we merge $E$ and $C$ into one 9-valued variable?

```python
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
```

```text
(a) net (i)   acyclic=True  has every stated influence=True
(a) net (ii)  acyclic=True  has every stated influence=True
(a) net (iii) acyclic=False has every stated influence=True
(a) net (iv)  acyclic=True  has every stated influence=False
(b) entries in P(I | A, W): 27
(d) P(E|I)+P(C|I)+P(D|C,E) = 45;  P(EC|I)+P(D|EC) = 54;  change +9
  E _|_ C        : NOT guaranteed, active path E-I-C
  W _|_ D | I    : independent
  A _|_ W | D    : NOT guaranteed, active path A-I-W
  A _|_ C | E    : NOT guaranteed, active path A-I-C
```

Net (iii) has a cycle ($A \to I \to D \to A$), and a Bayes' net must be a DAG, because the product of CPTs is only guaranteed to be a distribution when you can order the nodes parents-first. Net (iv) is missing the arrow $A \to I$, so it *asserts* that air traffic doesn't affect arrivals, contradicting the story. Net (ii) has an extra arrow $W \to A$. Extra arrows never make a net wrong; they only make it bigger (an arrow says "these *may* be dependent," not "they are"). That's the asymmetry to remember: a *missing* arrow is a claim; an *extra* arrow is just caution.

The CPT size rule is "child's domain times the product of the parents' domains": $P(I \mid A, W)$ has $3^3 = 27$ entries. Merging $E$ and $C$ trades $P(E\mid I)$ (9), $P(C\mid I)$ (9) and $P(D\mid C, E)$ (27), total 45, for $P(EC \mid I)$ ($9 \times 3 = 27$) and $P(D \mid EC)$ ($3 \times 9 = 27$), total 54. Up by 9. (The official solution writes the old total as "$3^2 + 3^2 + 3^2 = 45$"; the last term should be $3^3$, which is the only way it adds to 45.) Merging variables hides the conditional independence $E \perp C \mid I$, and hidden independence always costs entries.

The four d-separation answers match the key. The one to understand is $A \perp W \mid D$: $A \to I \leftarrow W$ is a collider, and $D$ is a descendant of $I$, so observing departures opens it. If departures are late and you know the weather was clear, air traffic becomes the likely culprit.

The last two problems are pure d-separation on new graphs. "Pac Net" has $C \to B \to A \to G \to F$ and $C \to D \to E \to G$. The practice problem has $X \to A \to B \leftarrow C \leftarrow Y$, with $B \to D$ and $A \to E$ hanging off.

```python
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
```

```text
Pac Net:
  C _|_ F | A,E  : independent
  B _|_ D | F    : NOT guaranteed, active path B-A-G-E-D
  B _|_ D        : NOT guaranteed, active path B-C-D
  CPT entries (sum of entries): A 4 (2), B 4 (2), C 2 (1), D 4 (2), E 4 (2), F 4 (2), G 8 (4)
X -> A -> B <- C <- Y,  B -> D,  A -> E:
  X _|_ Y        : independent
  X _|_ Y | A    : independent
  X _|_ Y | B    : NOT guaranteed, active path X-A-B-C-Y
  X _|_ Y | C    : independent
  X _|_ Y | D    : NOT guaranteed, active path X-A-B-C-Y
  X _|_ Y | E    : independent
  X _|_ Y | B,A  : independent
  X _|_ Y | D,C  : independent
```

For Pac Net, $C \perp F \mid A, E$: both paths from $C$ to $F$ run through $A$ or $E$ as the middle of a chain, and observing them blocks both. $B \perp D \mid F$ is false, as the key says, but look at *why*, because the official reason ("both $B$ and $D$ influence $F$") is only half the story. The first active path the code finds is $B \to A \to G \leftarrow E \leftarrow D$: $G$ is a collider, and observing its descendant $F$ opens it. That's the key's reason. But the third line shows something simpler: the fork $B \leftarrow C \rightarrow D$ through their unobserved common parent is active even with *no* evidence at all. $B$ and $D$ were never guaranteed independent; observing $F$ just adds a second open path.

The CPT sizes answer three quick questions at once. $C$ has no parents, so its CPT has 2 entries, the fewest. And the *sum* of all the entries in a CPT is the number of parent configurations, because each configuration's row is a full distribution summing to 1: $D$ has one binary parent, sum 2; $G$ has two, sum 4.

The $X$–$Y$ problem is the cleanest picture of the rules. With nothing observed, the collider at $B$ blocks the only path, so $X \perp Y$ already (the empty set is the minimal blocking set). Observing $A$ or $C$ keeps it blocked (they're middles of chains). Observing $B$ or its descendant $D$ opens the collider, and since nothing else on the path is observed, the whole path becomes active. Observing $E$ does nothing: it hangs off $A$, it's not a descendant of $B$. And notice the last two lines: observe $B$ *and* $A$ and the path is blocked again by the chain at $A$; observe $D$ *and* $C$, same thing at $C$.

<div class="algo" markdown="1">
**Algorithm card — Reading a Bayes' net by hand**

1. **Joint:** one factor per node, $P(X \mid \text{parents}(X))$; root nodes get $P(X)$.
2. **CPT size:** $|\text{dom}(X)| \cdot \prod_{P \in \text{parents}} |\text{dom}(P)|$. **Sum of a CPT's entries** = number of parent configurations.
3. **Legal net:** must be acyclic. A missing arrow asserts independence; an extra arrow only costs size.
4. **d-separation:** for each undirected path, check each triple; chain/fork blocked by an observed middle; collider blocked unless the middle or a descendant is observed. Any active path: independence not guaranteed.
5. **Numbers can add independences** the graph can't see (e.g. a CPT whose rows are identical cuts the arrow).

Merging variables $E, C \to EC$: domain $|E||C|$, never smaller in total than keeping them separate when $E \perp C \mid$ parents.
</div>

<div class="trap" markdown="1">
**Watch out (exam traps)**

- When a problem asks "why is this path active," check *every* path. In Pac Net, $B$ and $D$ are dependent through the fork at $C$ even before $F$ is observed.
- A descendant of a collider opens it (airplanes: $D$ opens $A \to I \leftarrow W$). A node hanging off the *chain* part (like $E$ off $A$) does not.
- "Which graphs could represent this story?" Extra arrows: still OK. Missing arrows or cycles: not OK.
- A CPT $P(X\mid \text{parents})$ sums to the number of parent configurations, not 1.
</div>

## Recitation workout: variable elimination bookkeeping

### The puzzle

Recitation 10 asks variable-elimination questions in a style that's easy to get wrong under time pressure: "What factors do you start with? Which factors do you join to eliminate $B$? What probability does the new factor represent? How big is it? Which order is cheapest? If the evidence changes, which steps must be redone?" These are bookkeeping questions. The trick is to track, for every factor, two things: its *free* variables (which set its size) and which *evidence* went into it (which tells you what to redo).

### The code

First the numeric problem. The net is $A \to B$, $A \to C$, $B \to D$, $B \to E$, with $P(+a) = 0.25$; $P(+b \mid +a) = 0.5$, $P(+b\mid -a) = 0.25$; $P(+c \mid +a) = 0.2$, $P(+c \mid -a) = 0.6$; $P(+d\mid +b) = 0.6$, $P(+d \mid -b) = 0.8$; $P(+e \mid +b) = 0.25$, $P(+e\mid -b) = 0.1$.

```python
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
```

```text
(a) P(+b|+a) = 0.5,  P(+a,+b) = 0.125,  P(+a|+b) = 0.4000
(b) P(E | +c), eliminating B first:
  eliminate B: joined 3 factors over ('A', 'B', 'D', 'E') -> new factor over ('A', 'D', 'E')
  eliminate D: joined 1 factors over ('A', 'D', 'E') -> new factor over ('A', 'E')
  eliminate A: joined 3 factors over ('A', 'E') -> new factor over ('E',)
    P(+e | +c) = 0.1412
(b-v) P(A | -c): largest new factor for every elimination order
    order BDE: 3 variable(s) -> 8 entries
    order BED: 3 variable(s) -> 8 entries
    order DBE: 2 variable(s) -> 4 entries
    order DEB: 1 variable(s) -> 2 entries
    order EBD: 2 variable(s) -> 4 entries
    order EDB: 1 variable(s) -> 2 entries
```

Part (a) is the warm-up: read $P(+b \mid +a)$ off the table, multiply by $P(+a)$ for the joint, and normalize over $a$ for $P(+a \mid +b) = 0.125 / (0.125 + 0.1875) = 0.4$.

Part (b) is the bookkeeping. With evidence $+c$, the starting factors are $P(A)$, $P(B\mid A)$, $P(+c \mid A)$, $P(D \mid B)$, $P(E \mid B)$; the evidence just turns $P(C\mid A)$ into a two-entry factor over $A$. To eliminate $B$, gather *every* factor that mentions $B$, and the trace shows three of them: $P(B\mid A)$, $P(D\mid B)$, $P(E \mid B)$. Their product summed over $B$,

$$f(A, D, E) = \sum_b P(b \mid A)\,P(D \mid b)\,P(E \mid b),$$

is a factor over three variables, $2^3 = 8$ entries, and it means $P(D, E \mid A)$. That's the answer to "what probability does the new factor correspond to." (Not every intermediate factor has such a clean meaning, but this one does: it's the chain rule plus a sum.)

For $P(A \mid -c)$ the code tries all six orders. Eliminating $D$ or $E$ first is nearly free: each is a leaf with no evidence, so summing it out of its own CPT gives a factor of all ones over $B$. Then eliminating $B$ produces a factor over $A$ alone. Any order that eliminates $B$ before both leaves are gone drags the remaining leaves into the new factor: $f(A, E)$ or $f(A, D)$ if one leaf is left, $f(A, D, E)$ if both are. So the best orders are $D, E, B$ and $E, D, B$, as the key says. And the very last step, "once you have $f(A, -c)$, how do you get $P(+a \mid -c)$?", is always the same: normalize, $f(+a,-c)/(f(+a,-c) + f(-a,-c))$.

The other two VE problems in Recitation 10 have no numbers, only a graph. So let's write a VE that tracks only *scopes*: each factor is a set of free variables plus a set of evidence variables it has absorbed. That's all you need for sizes and for "what must be redone."

```python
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
```

```text
Pacman's order A, D, C:
  eliminate A: join f(A,B,D), f(A,C)  ->  f(B,C,D)
  eliminate D: join f(D), f(B,C,D)  ->  f(B,C)
  eliminate C: join f(B,C) [uses evidence E], f(B,C)  ->  f(B) [uses evidence E]
  order ACD: largest factor 8 entries
  order CAD: largest factor 4 entries  (better)
  order CDA: largest factor 4 entries  (better)
  order DAC: largest factor 4 entries  (better)
  order DCA: largest factor 4 entries  (better)
  D _|_ E | C    : NOT guaranteed, active path D-A-B-E
```

Eliminating $A$ first is the expensive move: $A$ appears in both $P(A \mid B, D)$ and $P(C\mid A)$, so it glues $B$, $C$, $D$ into one 8-entry factor. Any order that eliminates $C$ or $D$ first keeps every factor at 4 entries or fewer. So all four orders starting with $C$ or $D$ beat Pacman's, and $A, C, D$ doesn't. The rule of thumb: eliminate first the variable whose factors mention the fewest *other* variables.

The d-separation line answers part (a). $D \perp E \mid C$ is false, and the active path is $D \to A \leftarrow B \to E$. Here's another correction to the official reasoning: it says "$C$ is an observed common effect of $D$ and $B$." It isn't. The common effect of $D$ and $B$ is $A$. What opens that collider is that $C$ is a *descendant* of $A$ ($A \to C$) and $C$ is observed. The conclusion is right; the reason is the descendant rule. (The other path, $D \to A \to C \to E$, is blocked at $C$, as the key says.)

Part (b) of that problem asks for the inference-by-enumeration formula for $P(+b \mid +e)$. Plug the evidence into the joint and sum out everything else: the numerator fixes $+b$ and $+e$ and sums over $a, c, d$; the denominator fixes only $+e$ and sums over $a, b, c, d$:

$$P(+b \mid +e) = \frac{\sum_{a,c,d} P(a\mid +b, d)\,P(+b)\,P(c\mid a)\,P(d)\,P(+e\mid +b, c)}{\sum_{a,b,c,d} P(a\mid b, d)\,P(b)\,P(c\mid a)\,P(d)\,P(+e\mid b, c)}.$$

Every CPT appears in every term. The distractor options drop $P(d)$, replace $P(+e\mid b,c)$ with $P(+e)$, or use $-e$. Any summand that isn't a full product of all five CPTs is wrong.

Finally, "Pac Pong": $W \to M$, $W \to V$, $T \to V$, $T \to L$, $M \to C$, $V \to C$, $R \to C$. Query $P(C \mid +w, -t)$, elimination order $L, M, R, V$.

```python
PONG = [("", "W"), ("", "T"), ("M", "W"), ("V", "WT"), ("L", "T"), ("R", ""), ("CRMV", "")]
print("P(C | +w, -t), order L, M, R, V:")
ve_scopes(PONG, "LMRV")
g_pong = make_graph([("W", "M"), ("W", "V"), ("T", "V"), ("T", "L"),
                     ("M", "C"), ("V", "C"), ("R", "C")])
check(g_pong, "L", "C", ["W", "T"])
```

```text
P(C | +w, -t), order L, M, R, V:
  eliminate L: join f(L) [uses evidence T]  ->  f() [uses evidence T]
  eliminate M: join f(M) [uses evidence W], f(C,M,R,V)  ->  f(C,R,V) [uses evidence W]
  eliminate R: join f(R), f(C,R,V) [uses evidence W]  ->  f(C,V) [uses evidence W]
  eliminate V: join f(V) [uses evidence T,W], f(C,V) [uses evidence W]  ->  f(C) [uses evidence T,W]
  L _|_ C | W,T  : independent
```

Read the trace like a ledger. Eliminating $L$ uses only $P(L \mid -t)$, and summing a conditional over its own child gives 1 for every parent value: a constant, so you can drop it. Eliminating $M$ joins $P(M \mid +w)$ and $P(C \mid R, M, V)$ and leaves $f(C, R, V)$, which the recitation writes as $f(R, +w, V, C)$ because the $+w$ went into it. What's left alongside it are the factors never touched: $P(+w)$, $P(-t)$, $P(V \mid +w, -t)$, and $P(R)$. That answers parts (a) and (b).

Part (d) asks why Pacman could have skipped $L$ entirely. The d-separation line says it: $L \perp C \mid W, T$, because $L$'s only link to the rest of the graph is through the observed $T$. A hidden variable that's independent of the query given the evidence is irrelevant, and its factor always sums to one. (A sharper version of the same rule: a hidden leaf with no evidence at or below it can always be pruned before you start.)

Part (c) asks why VE beats enumeration. Enumeration's single factor is the full joint, the largest factor possible. VE's factors are never bigger than that, and usually much smaller. But "never bigger" isn't "always strictly smaller": with a bad order on a bad graph, VE can build the whole joint too.

And part (f): the evidence was really $+t$, not $-t$. Which elimination steps must be redone? Look at the "[uses evidence]" tags. The $M$ and $R$ steps never touched $T$, so they stand. The $V$ step absorbed $P(V \mid +w, -t)$, so it must be redone. The $L$ step technically used $P(L\mid -t)$ too, but its result is the constant 1 either way, which is why the recitation's answer list doesn't include it. Sampling has its own version of this question; see the next chapter.

<div class="algo" markdown="1">
**Algorithm card — VE bookkeeping**

1. **Initial factors:** every CPT, with evidence values plugged in (an evidence variable is not a dimension).
2. **Eliminate $H$:** join *all* factors whose free variables include $H$; sum out $H$. New factor's free variables = union minus $H$.
3. **Size:** $\prod$ of domain sizes of the free variables. Cost of an order = largest factor it creates.
4. **Good orders:** eliminate first the variable whose factors touch the fewest other variables (leaves before hubs).
5. **Finish:** join what's left (all over the query) and normalize: $P(q \mid e) = f(q, e)/\sum_{q'} f(q', e)$.
6. **Evidence changes:** redo only the steps whose joined factors contained a CPT mentioning the changed variable.

Hidden leaves with no evidence below them sum to all-ones factors: prune them up front.
</div>

<div class="trap" markdown="1">
**Watch out (exam traps)**

- When eliminating $H$, gather *every* factor that mentions $H$, not just its own CPT.
- The size of $P(+c \mid A)$ is 2, not 4: evidence variables don't count.
- The query and evidence variables never go in the elimination order.
- VE's factors are at most as large as enumeration's joint; in the worst case they're equal. "VE is always strictly better" is false.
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
- Exam bookkeeping: CPT size = $|X|\prod|\text{parents}|$, and its entries sum to the number of parent configurations. A missing arrow is a claim; an extra arrow is just caution; a cycle is illegal. To eliminate $H$, join *every* factor mentioning $H$; if the evidence changes, redo only the steps whose factors touched it.
