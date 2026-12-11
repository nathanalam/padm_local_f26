# Chapter 4 — Machines That Reason: Propositional Logic

Here is a little detective story. You come home and the floor by the door is wet. You know two things: if it rained, the floor gets wet, and if somebody mopped, the floor gets wet. Did it rain? You can't say. Now suppose a friend tells you, "It rained." Is the floor wet? Of course it is. You didn't need to look. You *reasoned* your way there.

That second kind of conclusion is special. It isn't a guess, and it isn't a probability. It is something that *has to be true* given what you know. A search algorithm explores states. A logical agent does something different. It keeps a pile of sentences it believes, called a **knowledge base** (KB), and asks: what else must be true, given all this? This chapter is about building a machine that can answer that question. We'll teach a computer the meaning of "and", "or", "not", and "if", then build a whole ladder of reasoning engines on top: brute-force truth tables, resolution, DPLL, WalkSAT, forward chaining. At the end we'll use a SAT solver to *plan*, which should surprise you a little.

## 4.1 Sentences and what they mean

### The puzzle

A sentence like "Rain and not Umbrella implies Wet" is just a string of symbols. It doesn't mean anything until you say which basic facts are true. A complete assignment of true/false to every symbol is called a **model**, a "possible world". The sentence is true in some worlds and false in others. That's all semantics is: a rule for deciding, world by world, whether a sentence holds.

So the first thing our machine needs is two pieces. **Syntax**: a way to write sentences down. **Semantics**: a function that takes a sentence and a model and says True or False. Let's write both.

### The code

```python
import itertools, random

# A sentence is either a symbol (a string like 'Rain') or a tuple (op, arg1, arg2, ...).
def Not(a):        return ('not', a)
def And(*args):    return ('and',) + args
def Or(*args):     return ('or',) + args
def Implies(a, b): return ('=>', a, b)
def Iff(a, b):     return ('<=>', a, b)

def pl_true(s, model):
    """Semantics: is sentence s true in model (a dict symbol -> bool)?"""
    if isinstance(s, str):
        return model[s]
    op, args = s[0], s[1:]
    if op == 'not': return not pl_true(args[0], model)
    if op == 'and': return all(pl_true(a, model) for a in args)
    if op == 'or':  return any(pl_true(a, model) for a in args)
    if op == '=>':  return (not pl_true(args[0], model)) or pl_true(args[1], model)
    if op == '<=>': return pl_true(args[0], model) == pl_true(args[1], model)
    raise ValueError(op)

def symbols(s):
    """All proposition symbols that appear in s."""
    if isinstance(s, str):
        return {s}
    return set().union(*(symbols(a) for a in s[1:]))

SIGN = {'and': ' & ', 'or': ' | ', '=>': ' => ', '<=>': ' <=> '}   # ASCII for ∧ ∨ ⇒ ⇔
def show(s):
    """Pretty-print a sentence with logic symbols."""
    if isinstance(s, str):
        return s
    if s[0] == 'not':
        return '~' + show(s[1])                                 # ~ means ¬
    return '(' + SIGN[s[0]].join(show(a) for a in s[1:]) + ')'

s = Implies(And('Rain', Not('Umbrella')), 'Wet')
print(show(s))
for m in [dict(Rain=True, Umbrella=False, Wet=False),
          dict(Rain=True, Umbrella=True,  Wet=False),
          dict(Rain=False, Umbrella=False, Wet=False)]:
    print(m, '->', pl_true(s, m))
```

```text
((Rain & ~Umbrella) => Wet)
{'Rain': True, 'Umbrella': False, 'Wet': False} -> False
{'Rain': True, 'Umbrella': True, 'Wet': False} -> True
{'Rain': False, 'Umbrella': False, 'Wet': False} -> True
```

### What just happened

(A note on notation: so the output prints cleanly on any terminal, the code writes `~` for ¬, `&` for ∧, `|` for ∨, `=>` for ⇒ and `<=>` for ⇔. The prose uses the real symbols.)

A sentence is a little tree. Leaves are symbols, internal nodes are connectives. `pl_true` walks the tree bottom-up and computes a truth value, exactly the truth tables you learned: `and` needs everything true, `or` needs something true, and `A ⇒ B` is false only in the single case A true, B false.

Look at the second and third worlds. In the second it rained but you had an umbrella, so the "if" part is false, and the implication is *true*. In the third, nothing happened at all, and the implication is again true. This is the thing that trips up everyone at first: **an implication with a false premise is true**. "If pigs fly, I'm the Queen of England" is, logically, a true sentence. $A \Rightarrow B$ is just shorthand for $\neg A \vee B$. It promises nothing when $A$ is false.

<div class="algo" markdown="1">
**Algorithm card — Propositional syntax and semantics**

1. Atoms: symbols $P, Q, \ldots$ and the constants True/False.
2. If $\alpha,\beta$ are sentences, so are $\neg\alpha$, $\alpha\wedge\beta$, $\alpha\vee\beta$, $\alpha\Rightarrow\beta$, $\alpha\Leftrightarrow\beta$.
3. A model $m$ assigns True/False to every symbol; evaluate recursively.

$$\alpha\Rightarrow\beta \equiv \neg\alpha\vee\beta \equiv \neg\beta\Rightarrow\neg\alpha \qquad \alpha\Leftrightarrow\beta \equiv (\alpha\Rightarrow\beta)\wedge(\beta\Rightarrow\alpha)$$

*Cost:* evaluating a sentence in one model is linear in its size. With $n$ symbols there are $2^n$ models.
</div>

## 4.2 Entailment: what has to be true

### The puzzle

Back to the wet floor. Your KB is "Rain ⇒ Wet" and "Rain". You claim the KB *entails* Wet, written $KB \models \text{Wet}$. What does that really mean? It means: in every world where everything in the KB is true, Wet is true too. There is no possible world that agrees with the KB but has a dry floor.

Here's the picture I want you to keep in your head. Each sentence carves out a set of models where it's true: $M(\alpha)$. Entailment is just set inclusion:

$$\alpha \models \beta \iff M(\alpha) \subseteq M(\beta).$$

A KB with more facts is *more restrictive*, so it has *fewer* models. Fewer models means a smaller set, which fits inside more things, so it entails more. The more you know, the more you can conclude. That sounds obvious when said that way, but the subset picture makes it precise.

The simplest possible inference engine just checks every world. That's called **model checking**, and the textbook version is TT-ENTAILS.

### The code

```python
def all_models(syms):
    """Every way to assign True/False to the symbols: 2^n dicts."""
    syms = sorted(syms)
    for values in itertools.product([True, False], repeat=len(syms)):
        yield dict(zip(syms, values))

def models_of(s, syms):
    """M(s): the set of models (written as the set of true symbols) where s holds."""
    return {frozenset(k for k, v in m.items() if v)
            for m in all_models(syms) if pl_true(s, m)}

def tt_entails(kb, q):
    """KB |= q iff q is true in every model of KB. Look for a counterexample."""
    syms = symbols(kb) | symbols(q)
    for m in all_models(syms):
        if pl_true(kb, m) and not pl_true(q, m):
            return False          # a world where KB holds but q fails
    return True

def satisfiable(s): return any(pl_true(s, m) for m in all_models(symbols(s)))
def valid(s):       return all(pl_true(s, m) for m in all_models(symbols(s)))

kb, q = And(Implies('Rain', 'Wet'), 'Rain'), 'Wet'
syms = symbols(kb) | symbols(q)
print('M(KB) =', [sorted(m) for m in models_of(kb, syms)])
print('|M(KB)| =', len(models_of(kb, syms)), ' |M(q)| =', len(models_of(q, syms)))
print('M(KB) subset of M(q):', models_of(kb, syms) <= models_of(q, syms))
print('KB |= Wet:', tt_entails(kb, q), '  KB & ~q satisfiable:', satisfiable(And(kb, Not(q))))
print('KB |= Rain => ~Wet:', tt_entails(kb, Implies('Rain', Not('Wet'))))

specific, general = And(Not('Q'), 'R', 'S', 'W'), Not('Q')
print('specific |= general:', tt_entails(specific, general),
      ' general |= specific:', tt_entails(general, specific))
print('P | ~P valid:', valid(Or('P', Not('P'))), '  ~(P | ~P) satisfiable:',
      satisfiable(Not(Or('P', Not('P')))))
```

```text
M(KB) = [['Rain', 'Wet']]
|M(KB)| = 1  |M(q)| = 2
M(KB) subset of M(q): True
KB |= Wet: True   KB & ~q satisfiable: False
KB |= Rain => ~Wet: False
specific |= general: True  general |= specific: False
P | ~P valid: True   ~(P | ~P) satisfiable: False
```

### What just happened

There are two symbols, so four worlds. Only one world, {Rain, Wet}, makes the KB true. Wet holds in two worlds. One set sits inside the other, so the KB entails Wet. TT-ENTAILS checks the same thing by hunting for a counterexample: a world where the KB is true and the query is false. It never found one.

Now notice the second-to-last line. A very specific sentence, $\neg Q \wedge R \wedge S \wedge W$, entails the general $\neg Q$, but not the other way round. The specific sentence has only one model, which sits happily inside the eight models of $\neg Q$.

And look at what TT-ENTAILS actually computes: "is there a world where KB is true and $q$ is false?" That is the same as asking whether $KB \wedge \neg q$ is satisfiable. So:

$$KB \models q \iff KB \wedge \neg q \text{ is unsatisfiable.}$$

This is **proof by contradiction**, and it is the most useful sentence in the chapter. It turns any question about entailment into a question about satisfiability. Build a fast SAT solver and you've built a fast reasoner. Everything below follows from this.

Two other words. A sentence is **valid** if it's true in *every* model ($P\vee\neg P$). It is **satisfiable** if it's true in *some* model. They're linked: $\alpha$ is valid iff $\neg\alpha$ is unsatisfiable.

<div class="algo" markdown="1">
**Algorithm card — TT-ENTAILS (model checking)**

1. Collect all symbols in $KB$ and $q$; enumerate all $2^n$ models.
2. For each model $m$: if $KB$ is true in $m$ and $q$ is false, return False.
3. Return True.

$$\alpha\models\beta \iff M(\alpha)\subseteq M(\beta) \iff \alpha\Rightarrow\beta \text{ valid} \iff \alpha\wedge\neg\beta \text{ unsatisfiable}$$

*Sound:* yes. *Complete:* yes (for propositional logic, the model space is finite). *Time:* $O(2^n)$. *Space:* $O(n)$ if you enumerate depth-first.
</div>

<div class="trap" markdown="1">
**Watch out (exam traps)**

- To test $KB \models q$ with a SAT solver, *add $\neg q$* and check that $KB \wedge \neg q$ is UNSAT. If the question is "does $a$ entail $b$?", the right answer is "$a \wedge \neg b$ is unsatisfiable", not "$a\wedge b$ is unsatisfiable" and not "$a \Rightarrow \neg b$ is valid".
- False entails everything (it has no models, and the empty set is a subset of everything). Everything entails True.
- The specific sentence entails the general one, never the reverse.
- An implication with a false premise is true.
</div>

## 4.3 Getting sentences into a standard shape: CNF

### The puzzle

TT-ENTAILS is honest but hopeless: 100 symbols means $2^{100}$ worlds. The smarter algorithms all want their input in one uniform shape, the way a factory wants its raw material cut into standard sheets. That shape is **conjunctive normal form**: a big AND of **clauses**, where each clause is an OR of **literals**, and a literal is a symbol or its negation. For example $(\neg A \vee B) \wedge (A \vee \neg B \vee C)$.

Why this shape? A CNF formula is a list of demands. Every clause must be satisfied, and a clause is satisfied as soon as *one* of its literals is true. That makes it easy to see when you've made a mistake: a clause with all its literals false. Every sentence can be rewritten into CNF with four mechanical steps. Let's just do it.

### The code

```python
def eliminate_iff_implies(s):
    """Steps 1 and 2: A<=>B -> (A=>B)∧(B=>A), and A=>B -> ¬A ∨ B."""
    if isinstance(s, str):
        return s
    op, args = s[0], [eliminate_iff_implies(a) for a in s[1:]]
    if op == '<=>':
        a, b = args
        return And(Or(Not(a), b), Or(Not(b), a))
    if op == '=>':
        a, b = args
        return Or(Not(a), b)
    return (op,) + tuple(args)

def push_not(s):
    """Step 3: move ¬ inward with De Morgan, and cancel double negations."""
    if isinstance(s, str):
        return s
    if s[0] == 'not':
        a = s[1]
        if isinstance(a, str): return s                          # ¬P is a literal: done
        if a[0] == 'not': return push_not(a[1])                  # ¬¬α = α
        if a[0] == 'and': return Or(*(push_not(Not(x)) for x in a[1:]))   # ¬(α∧β) = ¬α∨¬β
        if a[0] == 'or':  return And(*(push_not(Not(x)) for x in a[1:]))  # ¬(α∨β) = ¬α∧¬β
    return (s[0],) + tuple(push_not(a) for a in s[1:])

def lit(s):
    """A literal as a string: 'A' or '-A' (meaning ¬A)."""
    return s if isinstance(s, str) else '-' + s[1]

def cnf_clauses(s):
    """Step 4: distribute ∨ over ∧. Returns a list of clauses (frozensets of literals)."""
    if isinstance(s, str) or s[0] == 'not':
        return [frozenset([lit(s)])]
    if s[0] == 'and':
        return [c for a in s[1:] for c in cnf_clauses(a)]
    result = [frozenset()]                       # s[0] == 'or'
    for a in s[1:]:                              # (x∧y) ∨ (z∧w) -> every pairing x∨z, x∨w, ...
        result = [c1 | c2 for c1 in result for c2 in cnf_clauses(a)]
    return result

def to_cnf(s):
    out = []
    for c in cnf_clauses(push_not(eliminate_iff_implies(s))):
        if any('-' + l in c for l in c):         # contains A ∨ ¬A: always true, drop it
            continue
        if c not in out:
            out.append(c)
    return out

def show_clause(c):
    return '(' + ' | '.join(('~' + l[1:]) if l[0] == '-' else l
                            for l in sorted(c, key=lambda l: (l.lstrip('-'), l))) + ')'

def show_cnf(cs):
    return ' '.join(show_clause(c) for c in cs)

def Xor(a, b): return Not(Iff(a, b))
for s in [Iff('A', 'B'), Xor('A', 'B'), Implies('A', And('B', 'C')),
          Implies(And('A', 'B'), 'C'), Implies(Or('A', 'B'), 'C'),
          Iff(Or('A', 'B'), 'C'), Implies('A', Xor('B', 'C'))]:
    cnf = And(*(Or(*[Not(l[1:]) if l[0] == '-' else l for l in sorted(c)]) for c in to_cnf(s)))
    print(f'{show(s):22s} -> {show_cnf(to_cnf(s)):38s} same models: '
          f'{tt_entails(s, cnf) and tt_entails(cnf, s)}')
```

```text
(A <=> B)              -> (~A | B) (A | ~B)                      same models: True
~(A <=> B)             -> (A | B) (~A | ~B)                      same models: True
(A => (B & C))         -> (~A | B) (~A | C)                      same models: True
((A & B) => C)         -> (~A | ~B | C)                          same models: True
((A | B) => C)         -> (~A | C) (~B | C)                      same models: True
((A | B) <=> C)        -> (~A | C) (~B | C) (A | B | ~C)         same models: True
(A => ~(B <=> C))      -> (~A | B | C) (~A | ~B | ~C)            same models: True
```

### What just happened

Each line is one row of the CNF table you'd want on a cheat sheet, computed instead of memorized. Take $A \Rightarrow (B\wedge C)$. Step 2 makes it $\neg A \vee (B \wedge C)$. Step 4 distributes: $(\neg A\vee B)\wedge(\neg A\vee C)$. In words: "if A, then B; and if A, then C". Take $(A\vee B)\Rightarrow C$: it becomes $\neg(A\vee B)\vee C$, De Morgan gives $(\neg A\wedge\neg B)\vee C$, distribute, and you get two clauses, "A forces C" and "B forces C". That one makes good sense.

The last column is the code checking its own work: the CNF has exactly the same models as the original, tested both ways with TT-ENTAILS. Rewriting changes the shape, never the meaning.

One honest warning. Step 4 can blow up. Distributing $(x_1\wedge y_1)\vee(x_2\wedge y_2)\vee\cdots\vee(x_n\wedge y_n)$ gives $2^n$ clauses. Real solvers avoid this with the *Tseitin* trick (introduce a new symbol for each subformula), which keeps CNF linear-size but only *equisatisfiable*, not equivalent. For this course, the four steps are what you need.

<div class="algo" markdown="1">
**Algorithm card — Conversion to CNF**

1. Replace $\alpha\Leftrightarrow\beta$ with $(\alpha\Rightarrow\beta)\wedge(\beta\Rightarrow\alpha)$.
2. Replace $\alpha\Rightarrow\beta$ with $\neg\alpha\vee\beta$.
3. Push $\neg$ inward: $\neg(\alpha\wedge\beta)\equiv\neg\alpha\vee\neg\beta$, $\neg(\alpha\vee\beta)\equiv\neg\alpha\wedge\neg\beta$, $\neg\neg\alpha\equiv\alpha$.
4. Distribute $\vee$ over $\wedge$: $\alpha\vee(\beta\wedge\gamma)\equiv(\alpha\vee\beta)\wedge(\alpha\vee\gamma)$.

Useful rows: "exactly one of $X_1..X_n$" $= (X_1\vee\cdots\vee X_n)\wedge\bigwedge_{i<j}(\neg X_i\vee\neg X_j)$. $A\oplus B = (A\vee B)(\neg A\vee\neg B)$.

*Size:* step 4 can be exponential in the worst case.
</div>

## 4.4 Resolution: one rule to prove them all

### The puzzle

Here's a tiny argument. "Either the pit is in square A or in square B." "The pit is not in A." So... it's in B. Now a slightly fancier one: "A or B" and "not-B or C". If B is true, then C must be true (second clause). If B is false, A must be true (first clause). Either way, A or C. That's it. That's **resolution**: from $(\ell_1 \vee \cdots \vee P)$ and $(m_1\vee\cdots\vee\neg P)$, conclude $(\ell_1\vee\cdots\vee m_1\vee\cdots)$. The $P$ and $\neg P$ cancel, and you keep everything else.

What's amazing is that this one rule is enough. To show $KB\models q$, put $KB\wedge\neg q$ into CNF and keep resolving pairs of clauses. If you ever produce the **empty clause** (a clause with no literals, which no world can satisfy), you've found a contradiction, and $q$ is proved.

### The code

```python
def neg(l):
    return l[1:] if l.startswith('-') else '-' + l

def resolve(c1, c2):
    """All resolvents of two clauses, cancelling ONE complementary pair at a time."""
    out = []
    for l in sorted(c1):
        if neg(l) in c2:
            r = (c1 - {l}) | (c2 - {neg(l)})
            if not any(neg(x) in r for x in r):      # skip useless tautologies
                out.append(frozenset(r))
    return out

def pl_resolution(kb, q, verbose=True):
    """Prove KB |= q by deriving the empty clause from CNF(KB ∧ ¬q)."""
    clauses = to_cnf(And(kb, Not(q)))
    parents = {}
    if verbose: print('start:', show_cnf(clauses))
    while True:
        new = []
        for c1, c2 in itertools.combinations(clauses, 2):
            for r in resolve(c1, c2):
                if r not in clauses and r not in new:
                    new.append(r)
                    parents[r] = (c1, c2)
                if not r:                            # the empty clause: contradiction!
                    if verbose: print_proof(r, parents)
                    return True
        if not new:                                  # nothing new can ever be derived
            return False
        clauses = clauses + new

def print_proof(c, parents, depth=0):
    if c in parents:
        a, b = parents[c]
        print_proof(a, parents, depth + 1)
        print_proof(b, parents, depth + 1)
        print('   ' * depth + 'resolve', show_clause(a), '+', show_clause(b),
              '=>', show_clause(c) if c else '[] (the empty clause)')

# AIMA's wumpus example: breeze in [1,1] iff a pit in [1,2] or [2,1]; no breeze in [1,1].
kb = And(Iff('B11', Or('P12', 'P21')), Not('B11'))
print('KB |= ~P12 ?', pl_resolution(kb, Not('P12')))
print('KB |=  P12 ?', pl_resolution(kb, 'P12', verbose=False))
```

```text
start: (~B11 | P12 | P21) (B11 | ~P12) (B11 | ~P21) (~B11) (P12)
   resolve (B11 | ~P12) + (P12) => (B11)
resolve (~B11) + (B11) => [] (the empty clause)
KB |= ~P12 ? True
KB |=  P12 ? False
```

### What just happened

The KB says "there's a breeze in square (1,1) exactly when there's a pit next door", and "no breeze". We asked whether there is no pit at (1,2). The algorithm added the *opposite*, $P_{12}$, and started grinding. The proof is two steps long (the indented line happens first). The clause $(B_{11}\vee\neg P_{12})$ says "a pit at (1,2) causes a breeze". Resolve it against our assumed $P_{12}$, cancelling $P_{12}$, and you get $B_{11}$: "so there is a breeze". Then smash $B_{11}$ against the KB's $\neg B_{11}$. Nothing is left: □. The assumption led to a contradiction, so $\neg P_{12}$ is entailed.

For the query $P_{12}$ (which is *not* entailed), the algorithm keeps resolving until no new clauses appear, then gives up and says False. That always happens eventually, because there are only finitely many clauses you can build from finitely many symbols.

Note the rule says to resolve on **one** complementary pair at a time. From $(A\vee B)$ and $(\neg A\vee\neg B)$ you may *not* cancel both pairs to get the empty clause. Those two clauses are perfectly satisfiable (A true, B false).

<div class="algo" markdown="1">
**Algorithm card — Resolution refutation**

1. Convert $KB\wedge\neg q$ to CNF; call the clause set $S$.
2. Repeat: for every pair of clauses with complementary literals, add their resolvent.
3. If the empty clause □ appears, return True ($KB\models q$).
4. If no new clause can be added, return False.

$$\frac{\ell_1\vee\cdots\vee\ell_k\vee P \qquad m_1\vee\cdots\vee m_n\vee\neg P}{\ell_1\vee\cdots\vee\ell_k\vee m_1\vee\cdots\vee m_n}$$

*Sound:* yes. *Complete:* refutation-complete for propositional logic. *Time:* exponential in the worst case.
</div>

## 4.5 DPLL: a smart backtracking SAT solver

### The puzzle

Since every entailment question is a satisfiability question, let's build a really good SAT solver. The obvious one is "try all $2^n$ assignments". The smart one, DPLL (Davis, Putnam, Logemann, Loveland, 1962), is depth-first search over partial assignments with three tricks:

1. **Early termination.** A clause is true as soon as *one* literal is true, even if the rest are unassigned. A clause is false only when *all* its literals are false. So you can often see that the whole formula is satisfied, or already doomed, long before every symbol has a value.
2. **Pure symbols.** If a symbol appears only positively (or only negatively) in the clauses that aren't satisfied yet, set it to make those literals true. It can't hurt.
3. **Unit clauses.** If a clause has every literal false except one unassigned literal, that last literal is *forced*.

Now a story from the F24 exam. A fan wants to know if he saw Taylor Swift. His clauses are (1) $\neg BN\vee STS$, (2) $\neg SP\vee BN\vee BA$, (3) $\neg BA$, (4) $SP$, and the query "STS" is tested by adding (5) $\neg STS$. Let's watch DPLL work it out.

### The code

```python
def clause_value(c, model):
    """True if some literal is true; False if every literal is false; None if unknown."""
    unknown = False
    for l in c:
        s = l.lstrip('-')
        if s in model:
            if model[s] != l.startswith('-'):    # literal is true in this model
                return True
        else:
            unknown = True
    return None if unknown else False

def find_pure_symbol(symbols, clauses, model):
    for s in symbols:                            # only unassigned symbols are passed in
        signs = set()
        for c in clauses:
            if clause_value(c, model) is True:   # ignore clauses already satisfied
                continue
            if s in c:       signs.add(True)
            if '-' + s in c: signs.add(False)
        if len(signs) == 1:
            return s, signs.pop()
    return None, None

def find_unit_clause(clauses, model):
    for i, c in enumerate(clauses):
        if clause_value(c, model) is None:
            free = [l for l in c if l.lstrip('-') not in model]
            if len(free) == 1:                   # all others are false: this one is forced
                return free[0].lstrip('-'), not free[0].startswith('-'), i
    return None, None, None

def dpll(clauses, symbols, model, log=None, depth=0):
    pad = '  ' * depth
    values = [clause_value(c, model) for c in clauses]
    if all(v is True for v in values):
        if log is not None: log.append(pad + 'all clauses true -> SAT')
        return model
    if False in values:
        if log is not None: log.append(pad + f'clause ({values.index(False) + 1}) is false -> backtrack')
        return None
    s, val = find_pure_symbol(symbols, clauses, model)
    if s is not None:
        if log is not None: log.append(pad + f'pure symbol: {s}={"T" if val else "F"}')
        return dpll(clauses, [x for x in symbols if x != s], {**model, s: val}, log, depth)
    s, val, i = find_unit_clause(clauses, model)
    if s is not None:
        if log is not None: log.append(pad + f'unit clause ({i + 1}): {s}={"T" if val else "F"}')
        return dpll(clauses, [x for x in symbols if x != s], {**model, s: val}, log, depth)
    s, rest = symbols[0], symbols[1:]
    for val in (True, False):                    # branch: P=T first, then P=F
        if log is not None: log.append(pad + f'branch: {s}={"T" if val else "F"}')
        result = dpll(clauses, rest, {**model, s: val}, log, depth + 1)
        if result is not None:
            return result
    return None

def dpll_satisfiable(clauses, log=None):
    clauses = [frozenset(c) for c in clauses]
    syms = sorted({l.lstrip('-') for c in clauses for l in c})
    return dpll(clauses, syms, {}, log)

swift = [['-BN', 'STS'], ['-SP', 'BN', 'BA'], ['-BA'], ['SP'], ['-STS']]
log = []
print('KB & ~STS satisfiable?', dpll_satisfiable(swift, log))
print('\n'.join(log))
print('KB alone:', dpll_satisfiable(swift[:4]))
```

```text
KB & ~STS satisfiable? None
unit clause (3): BA=F
unit clause (4): SP=T
unit clause (2): BN=T
unit clause (1): STS=T
clause (5) is false -> backtrack
KB alone: {'STS': True, 'BN': True, 'BA': False, 'SP': True}
```

### What just happened

No symbol was pure at the start: every one of them appears with both signs somewhere. But clause (3), $\neg BA$, is a one-literal clause, so BA is forced False. That makes clause (2) shrink to $\neg SP \vee BN$. Clause (4) forces SP = T, so (2) becomes a unit and forces BN = T, which turns (1) into a unit and forces STS = T. And now clause (5), $\neg STS$, is false. There's nowhere to backtrack to, because we never made a choice. Everything was forced. So $KB \wedge \neg STS$ is unsatisfiable, and $KB\models STS$: he saw Taylor Swift.

That's the cheat sheet's line, rebuilt: "BA = F, BN = T, SP = T, STS = T makes 1–4 true and (5) false." Notice we never branched. On real problems, unit propagation does an astonishing amount of the work. When we drop clause (5), DPLL finds the model straight away.

<div class="algo" markdown="1">
**Algorithm card — DPLL(clauses, symbols, model)**

1. If every clause is true in the (partial) model: return SAT.
2. If some clause is false (all its literals false): return failure (backtrack).
3. Pure symbol $P$ (one sign among unsatisfied clauses): set it so its literal is true, recurse.
4. Unit clause (all literals false but one unassigned): set that literal true, recurse.
5. Otherwise branch on the next symbol: DPLL with $P$=T, or else with $P$=F.

*Sound and complete:* yes (it is systematic backtracking). *Time:* $O(2^n)$ worst case, usually far less. Modern descendants (CDCL: clause learning, watched literals, restarts) handle millions of variables.
</div>

<div class="trap" markdown="1">
**Watch out (exam traps)**

- A clause is TRUE as soon as one literal is true, even with others unassigned. It is FALSE only when all literals are false. Otherwise unknown.
- Pure symbols are judged among the clauses *not yet satisfied*. If only $\neg P$ appears there, set $P$ = F.
- In the F24 trace, setting BA = T would make (2) true but (3) false. Unit propagation sets BA = F first.
</div>

## 4.6 WalkSAT: just start flipping

### The puzzle

DPLL is careful and systematic. Here's a lazier idea, the same one you'd use to solve a Rubik's cube by fiddling. Start with a random complete assignment. Some clauses are broken. Pick one broken clause. Flip one of its variables so it becomes satisfied. Repeat. To keep from getting stuck going in circles, mix greed and randomness: with probability $p$ flip a *random* variable from the clause, otherwise flip the one that leaves the *most* clauses satisfied.

### The code

```python
def walksat(clauses, p=0.5, max_flips=10_000, seed=0):
    rng = random.Random(seed)
    clauses = [frozenset(c) for c in clauses]
    syms = sorted({l.lstrip('-') for c in clauses for l in c})
    model = {s: rng.choice([True, False]) for s in syms}          # random complete assignment

    def n_satisfied_if_flipped(s):
        model[s] = not model[s]
        n = sum(clause_value(c, model) is True for c in clauses)
        model[s] = not model[s]
        return n

    for flip in range(max_flips):
        broken = [c for c in clauses if clause_value(c, model) is not True]
        if not broken:
            return model, flip
        c = rng.choice(broken)
        vars_in_c = sorted(l.lstrip('-') for l in c)
        if rng.random() < p:
            s = rng.choice(vars_in_c)                             # random walk step
        else:
            s = max(vars_in_c, key=n_satisfied_if_flipped)        # greedy step
        model[s] = not model[s]
    return None, max_flips                                        # gave up (NOT a proof of UNSAT)

def random_3sat(n, m, seed):
    rng = random.Random(seed)
    return [[rng.choice(['', '-']) + f'x{v}' for v in rng.sample(range(n), 3)] for _ in range(m)]

calls = 0
def count_calls(fn):
    def wrapped(*args, **kw):
        global calls
        calls += 1
        return fn(*args, **kw)
    return wrapped
dpll = count_calls(dpll)                  # wrap so recursive calls are counted too

problem = random_3sat(n=40, m=150, seed=1)
model = dpll_satisfiable(problem)
print('random 3-SAT, 40 vars, 150 clauses')
print('  DPLL   :', 'SAT' if model else 'UNSAT', f'after {calls} recursive calls')
model, flips = walksat(problem)
print('  WalkSAT:', 'SAT' if model else 'gave up', f'after {flips} flips')
model, flips = walksat(swift, max_flips=2000)
print('WalkSAT on the Taylor Swift clauses:', model, f'after {flips} flips')
```

```text
random 3-SAT, 40 vars, 150 clauses
  DPLL   : SAT after 40 recursive calls
  WalkSAT: SAT after 26 flips
WalkSAT on the Taylor Swift clauses: None after 2000 flips
```

### What just happened

Both solvers found a satisfying assignment to the random problem. WalkSAT got there by sloshing around, fixing one broken clause at a time. On big satisfiable problems this is often startlingly fast.

But look at the last line. On the Taylor Swift clauses, which are unsatisfiable, WalkSAT just... ran out of patience. It can't tell "there is no solution" apart from "I haven't found it yet". That's the deep difference between local search and systematic search: **WalkSAT can find models, but it can never prove unsatisfiability**, and proving unsatisfiability is exactly what entailment needs. So for $KB\models q$ you want DPLL or resolution.

<div class="algo" markdown="1">
**Algorithm card — WalkSAT**

1. Start with a random complete assignment.
2. Repeat up to max_flips: if all clauses are satisfied, return the model.
3. Pick a random unsatisfied clause $c$.
4. With probability $p$ flip a random variable in $c$; otherwise flip the variable in $c$ that maximizes the number of satisfied clauses.
5. Return failure.

*Sound:* any model it returns is a real model. *Complete:* no. It cannot prove UNSAT.
</div>

## 4.7 Forward chaining: when the knowledge is simple

### The puzzle

Lots of knowledge comes in a friendly form: "if these things are all true, then that thing is true". Like "if A and P, then L". These are **definite clauses**, which in CNF have exactly one positive literal ($\neg A\vee\neg P\vee L$). A KB of such clauses (allowing at most one positive literal per clause) is called **Horn**. For Horn KBs, there's a beautiful linear-time method. Start with the known facts. Whenever all premises of a rule are known, add its conclusion. Repeat. It's like dominoes: facts knock over rules, rules produce facts, which knock over more rules.

### The code

```python
def fc_entails(rules, facts, q):
    """Forward chaining. rules: list of (premise list, conclusion). Returns (entailed?, order)."""
    count = [len(prem) for prem, _ in rules]   # premises not yet known, per rule
    inferred, order = set(), []
    agenda = list(facts)
    while agenda:
        p = agenda.pop(0)
        if p in inferred:
            continue
        inferred.add(p)
        order.append(p)
        if p == q:
            return True, order
        for i, (prem, concl) in enumerate(rules):
            if p in prem:
                count[i] -= 1
                if count[i] == 0:              # every premise known: fire the rule
                    agenda.append(concl)
    return False, order

rules = [(['P'], 'Q'), (['L', 'M'], 'P'), (['B', 'L'], 'M'),
         (['A', 'P'], 'L'), (['A', 'B'], 'L')]
print('KB |= Q ?', fc_entails(rules, ['A', 'B'], 'Q'))
print('KB |= Z ?', fc_entails(rules, ['A', 'B'], 'Z'))
```

```text
KB |= Q ? (True, ['A', 'B', 'L', 'M', 'P', 'Q'])
KB |= Z ? (False, ['A', 'B', 'L', 'M', 'P', 'Q'])
```

### What just happened

This is the classic AIMA example. From the facts A and B, the rule $A\wedge B\Rightarrow L$ fires. With B and L we get M. With L and M we get P, and P gives Q. For Z, the agenda simply runs dry: nothing more can be inferred, and Z isn't among the inferred facts, so it's not entailed.

Why is it so fast? Each rule keeps a counter of how many premises are still unknown, and each symbol is processed once. Total work is linear in the size of the KB. And for Horn KBs it is complete. The price is expressiveness: you can't say "A or B" with a definite clause. **Backward chaining** runs the same idea from the goal: to prove Q, find a rule concluding Q and try to prove its premises. It's goal-directed, so it often touches far fewer facts.

<div class="algo" markdown="1">
**Algorithm card — Forward chaining (Horn KB)**

1. count[r] = number of premises of rule r; agenda = known facts.
2. Pop $p$; if already inferred, skip; mark inferred; if $p = q$ return True.
3. For each rule with $p$ in its premises: decrement its count; if it hits 0, push its conclusion.
4. If the agenda empties, return False.

Modus ponens: $\dfrac{X_1,\ldots,X_n,\quad X_1\wedge\cdots\wedge X_n\Rightarrow Y}{Y}$

*Sound:* yes. *Complete:* for Horn (definite-clause) KBs. *Time:* linear in KB size.
</div>

## 4.8 Sound, complete, and which tool to use

Now that we have a toolbox, let's name the two properties that matter. An inference procedure is **sound** if everything it derives is actually entailed: it never lies. It is **complete** if it can derive everything that is entailed: it never misses. A procedure that says "yes" to everything is complete but unsound. A procedure that never says anything is sound but useless.

| Method | Sound | Complete | Cost |
|---|---|---|---|
| Truth table (TT-ENTAILS) | yes | yes | $O(2^n)$ |
| Resolution | yes | refutation-complete | exponential worst case |
| DPLL on $KB\wedge\neg q$ | yes | yes | exponential worst case, fast in practice |
| WalkSAT | yes (models it finds are real) | no (cannot prove UNSAT) | fast on many SAT instances |
| Forward / backward chaining | yes | yes, for Horn KBs only | linear |

<div class="world" markdown="1">
**Out in the world**

- **Hardware verification** — chip designers use SAT solvers to check that an optimized circuit computes the same function as its specification ("equivalence checking"). Asking "is there an input where they differ?" is a satisfiability question.
- **Software verification and bug finding** — bounded model checkers such as CBMC unroll a program's loops and hand the question "can this assertion fail?" to a SAT/SMT solver.
- **Package managers** — resolving which versions of which packages can be installed together is a SAT problem; openSUSE's libsolv and the Conda ecosystem use SAT-based dependency solvers.
- **Rule engines** — business rule systems and expert systems (in the tradition of production systems like CLIPS) are built on forward chaining over if-then rules.
</div>

## 4.9 Planning as satisfiability

### The puzzle

Here's the surprise I promised. Can a SAT solver make plans? A plan is a sequence of actions, and SAT solvers only know about true and false. The trick is to make a copy of every fact for every moment in time. "The robot is in cell 2 at time 3" becomes a single symbol, `At2_3`. "The robot moves right at time 3" becomes `R_3`. Then write down the laws of physics as sentences linking time $t$ to time $t+1$, assert the start state at time 0 and the goal at time $T$, and ask: is this satisfiable? If yes, the solver has handed you a world history in which the goal is reached. Read off which action symbols are true, and that's your plan.

The hard part of the physics is a famous headache called the **frame problem**: you have to say not only what actions *change*, but that everything else *stays the same*. The clean fix is the **successor-state axiom**, one per fluent:

$$F^{t+1} \Leftrightarrow \text{ActionCausesF}^t \vee \left(F^t \wedge \neg\text{ActionCausesNotF}^t\right).$$

"F is true next step iff something made it true, or it was already true and nothing made it false."

Our world: a corridor of 3 cells. A robot starts in cell 0. A light switch is in cell 2. Actions: L (left), R (right), P (press switch, only in cell 2). Goal: the light is on.

### The code

```python
def corridor_kb(T, n=3, start=0, switch=2):
    at = lambda x, t: f'At{x}_{t}'
    A = lambda a, t: f'{a}_{t}'
    parts = [at(start, 0), Not('Light_0')] + [Not(at(x, 0)) for x in range(n) if x != start]
    for t in range(T):
        L, R, P = A('L', t), A('R', t), A('P', t)
        # action exclusion: at most one action per time step (doing nothing is allowed)
        parts += [Or(Not(L), Not(R)), Or(Not(L), Not(P)), Or(Not(R), Not(P))]
        # precondition axioms: A_t => Pre_t
        parts += [Implies(L, Not(at(0, t))), Implies(R, Not(at(n - 1, t))),
                  Implies(P, at(switch, t))]
        # successor-state axioms for position: arrive by moving, or stay because you didn't move
        for x in range(n):
            causes = [And(at(x, t), Not(L), Not(R))]
            if x > 0:     causes.append(And(at(x - 1, t), R))
            if x < n - 1: causes.append(And(at(x + 1, t), L))
            parts.append(Iff(at(x, t + 1), Or(*causes)))
        # successor-state axiom for the light: pressing turns it on, nothing turns it off
        parts.append(Iff(f'Light_{t + 1}', Or(P, f'Light_{t}')))
    parts.append(f'Light_{T}')                                    # goal at time T
    return And(*parts)

for T in range(6):
    clauses = to_cnf(corridor_kb(T))
    model = dpll_satisfiable(clauses)
    n_syms = len({l.lstrip('-') for c in clauses for l in c})
    print(f'T={T}: {len(clauses):3d} clauses, {n_syms:2d} symbols ->', 'SAT' if model else 'UNSAT')
    if model:
        plan = [a for t in range(T) for a in 'LRP' if model.get(f'{a}_{t}')]
        print('plan:', plan)
        break
```

```text
T=0:   5 clauses,  4 symbols -> UNSAT
T=1:  39 clauses, 11 symbols -> UNSAT
T=2:  73 clauses, 18 symbols -> UNSAT
T=3: 107 clauses, 25 symbols -> SAT
plan: ['R', 'R', 'P']
```

### What just happened

We tried $T = 0, 1, 2, \ldots$ in order. With fewer than 3 steps the formula is unsatisfiable: no world history obeys the physics, starts in cell 0, and ends with the light on. That UNSAT is a *proof* that no shorter plan exists. At $T=3$ DPLL found a model, and the true action symbols read R, R, P.

Look at what each kind of axiom did. The **successor-state axioms** made the robot's position at $t+1$ a function of position and action at $t$, including "stay put if you didn't move", which is the frame problem solved. The **precondition axioms** stopped the robot from pressing the switch from across the room. The **action exclusion** axioms stopped it from moving left and right at the same instant (without them, the solver will cheerfully find a "plan" that does everything at once). Leave out any of those and the solver finds physically silly plans, which is a good exercise to try.

The catch is size. Every fluent and action is copied $T+1$ times. Real SAT planners (like SATPLAN) use exactly this encoding with much more careful clause generation.

<div class="algo" markdown="1">
**Algorithm card — Planning as SAT**

1. For $T = 0, 1, 2, \ldots$: build the KB below and run a SAT solver.
2. KB = initial state at $t=0$ (all fluents, closed world) $\wedge$ goal at $t=T$ $\wedge$ for each $t<T$:
   - successor-state axioms: $F^{t+1}\Leftrightarrow \text{ActionCausesF}^t\vee(F^t\wedge\neg\text{ActionCausesNotF}^t)$
   - precondition axioms: $A^t\Rightarrow \text{Pre}^t$
   - action exclusion: $\neg A^t\vee\neg B^t$ for each pair of actions
3. The first SAT $T$ gives a shortest plan: read off the action symbols that are true.

*Complete:* for finite deterministic, fully observable problems, if a plan exists. Formula size grows linearly in $T$.
</div>

## 4.10 A peek at first-order logic

### The puzzle

Propositional logic has no notion of *objects*. To say "every student is smart", you'd need a separate symbol for every student. First-order logic (FOL) adds objects, predicates like $Student(x)$, and quantifiers $\forall$ ("for all") and $\exists$ ("there exists"). Over a finite set of objects, you can always **ground** FOL back down to propositions: $\forall x$ becomes a big AND over objects, $\exists x$ becomes a big OR. That makes it easy to test the two most common mistakes.

### The code

```python
def forall(objs, f): return And(*(f(o) for o in objs))
def exists(objs, f): return Or(*(f(o) for o in objs))

objs = ['alice', 'bob', 'rex']            # rex is a dog
St = lambda x: f'Student({x})'
Sm = lambda x: f'Smart({x})'
world = {St('alice'): True, St('bob'): True, St('rex'): False,
         Sm('alice'): True, Sm('bob'): True, Sm('rex'): False}
sentences = {
    'forall x Student(x) => Smart(x)': forall(objs, lambda x: Implies(St(x), Sm(x))),
    'forall x Student(x) &  Smart(x)': forall(objs, lambda x: And(St(x), Sm(x))),
    'exists x Student(x) &  Smart(x)': exists(objs, lambda x: And(St(x), Sm(x))),
    'exists x Student(x) => Smart(x)': exists(objs, lambda x: Implies(St(x), Sm(x))),
}
dull = {**world, Sm('alice'): False, Sm('bob'): False}          # now no student is smart
for name, s in sentences.items():
    print(f'{name}:  world1={pl_true(s, world)!s:5}  no-smart-students={pl_true(s, dull)}')
for n, k in [(3, 1), (3, 2), (10, 3)]:
    print(f'a predicate of arity {k} over {n} objects grounds to {n ** k} atoms')
```

```text
forall x Student(x) => Smart(x):  world1=True   no-smart-students=False
forall x Student(x) &  Smart(x):  world1=False  no-smart-students=False
exists x Student(x) &  Smart(x):  world1=True   no-smart-students=False
exists x Student(x) => Smart(x):  world1=True   no-smart-students=True
a predicate of arity 1 over 3 objects grounds to 3 atoms
a predicate of arity 2 over 3 objects grounds to 9 atoms
a predicate of arity 3 over 10 objects grounds to 1000 atoms
```

### What just happened

In the first world, everything is as intended. "All students are smart" with ⇒ is true. But "∀x Student(x) ∧ Smart(x)" is *false*, because it claims every object, including the dog, is a smart student. That's the first trap: **∀ goes with ⇒**.

Now the second world, where no student is smart. "There is a smart student" with ∧ correctly goes false. But "∃x Student(x) ⇒ Smart(x)" stays *true*! Why? Because rex isn't a student, and an implication with a false premise is true. The sentence is satisfied by any non-student at all. That's the second trap: **∃ goes with ∧**.

And grounding has a price: a $k$-ary predicate over $n$ objects becomes $n^k$ propositional symbols. That's why FOL inference uses smarter methods (unification and lifted resolution) instead of grounding everything.

<div class="algo" markdown="1">
**Algorithm card — Quantifiers**

$$\forall x\; P(x)\Rightarrow Q(x) \qquad \exists x\; P(x)\wedge Q(x) \qquad \neg\forall x\, P \equiv \exists x\,\neg P \qquad \neg\exists x\, P\equiv\forall x\,\neg P$$

Grounding over a finite domain: $\forall \to \bigwedge$, $\exists\to\bigvee$. A predicate of arity $k$ over $n$ objects gives $n^k$ ground atoms.
</div>

<div class="world" markdown="1">
**Out in the world**

- **Automated planning** — Kautz and Selman's SATPLAN showed in the 1990s that encoding plans as SAT, as we just did, could compete with dedicated planners.
- **Bounded model checking** — the same "unroll time $T$ steps, ask SAT" trick is how engineers check that a hardware or software system can't reach a bad state within $T$ steps.
- **Databases and the semantic web** — query languages like SQL and Datalog are fragments of first-order logic; Datalog evaluation is essentially forward chaining over Horn rules.
</div>

## The whole chapter on one napkin

- A **model** is a possible world. $M(\alpha)$ is the set of worlds where $\alpha$ is true. $\alpha\models\beta$ iff $M(\alpha)\subseteq M(\beta)$.
- **$KB\models q$ iff $KB\wedge\neg q$ is unsatisfiable.** Every entailment question becomes a SAT question. $\alpha$ is valid iff $\neg\alpha$ is UNSAT.
- An implication with a false premise is true. False entails everything. The specific entails the general.
- **CNF** in four steps: kill ⇔, kill ⇒, push ¬ in, distribute ∨ over ∧.
- **Resolution** cancels one complementary pair at a time; deriving □ proves UNSAT. Sound and refutation-complete.
- **DPLL** = backtracking + early termination + pure symbols + unit clauses. Sound and complete. Unit propagation does most of the work.
- **WalkSAT** is fast at finding models but can never prove UNSAT.
- **Forward chaining** is linear time and complete for Horn KBs.
- **Planning as SAT**: copy fluents per time step, write successor-state axioms (frame problem), preconditions, action exclusion, init, goal; try $T=0,1,2,\ldots$
- In FOL, $\forall$ pairs with ⇒ and $\exists$ pairs with ∧. Grounding costs $n^k$.
