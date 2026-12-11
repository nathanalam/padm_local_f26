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

## 4.11 Recitation workout: entailment and CNF by hand

### The puzzle

Recitation 4 drills the two skills this chapter built: deciding entailment, and grinding a sentence into CNF. Here are its problems. Try each on paper first.

1. Hypothesis $H_1: Y \Leftrightarrow (X_1 \vee X_2)$. Sentences $S_1: (X_1\wedge X_2)\Rightarrow Y$ and $S_2: (\neg X_1 \vee X_2) \Rightarrow Y$. Does $H_1 \models S_1$? Does $H_1 \models S_2$?
2. You own a solver $\mathrm{SAT}(s)$. Which expression is true exactly when $H_2 \models S_1$ and $H_2 \models S_2$: $\mathrm{SAT}(H_2\wedge\neg(S_1\wedge S_2))$, $\mathrm{SAT}(\neg H_2\vee(S_1\wedge S_2))$, $\neg\mathrm{SAT}(H_2\wedge\neg(S_1\wedge S_2))$, or $\neg\mathrm{SAT}(\neg H_2\vee(S_1\wedge S_2))$?
3. Is $(X\vee Y)\models Y$? Is $\neg X\vee(Y\wedge Z)\models (X\Rightarrow Y)$? Is $((\mathit{Food}\Rightarrow \mathit{Party})\vee(\mathit{Drinks}\Rightarrow \mathit{Party}))\Rightarrow((\mathit{Food}\wedge \mathit{Drinks})\Rightarrow \mathit{Party})$ valid?
4. Convert to CNF: (a) $(p\Leftrightarrow q)\Rightarrow(\neg p\wedge r)$, (b) $(p\vee q)\wedge(p\wedge r)$, (c) $(p\Rightarrow q)\Rightarrow r$.

### The code

```python
# Recitation 4, problem 2: which sentences does a hypothesis entail?
S1 = Implies(And('X1', 'X2'), 'Y')
S2 = Implies(Or(Not('X1'), 'X2'), 'Y')
H1 = Iff('Y', Or('X1', 'X2'))
TF = lambda b: 'T' if b else 'F'
print('Y X1 X2 | S1 S2   (only the models of H1)')
for m in all_models({'Y', 'X1', 'X2'}):
    if pl_true(H1, m):
        print(f"{TF(m['Y'])} {TF(m['X1']):>2} {TF(m['X2']):>2} | {TF(pl_true(S1, m)):>2} {TF(pl_true(S2, m)):>2}")
print('H1 |= S1:', tt_entails(H1, S1), '  H1 |= S2:', tt_entails(H1, S2))

# Part (b): which SAT-solver expression decides "H2 |= S1 and H2 |= S2"?
options = {
    'SAT(H & ~(S1 & S2))':  lambda H: satisfiable(And(H, Not(And(S1, S2)))),
    'SAT(~H | (S1 & S2))':  lambda H: satisfiable(Or(Not(H), And(S1, S2))),
    '~SAT(H & ~(S1 & S2))': lambda H: not satisfiable(And(H, Not(And(S1, S2)))),
    '~SAT(~H | (S1 & S2))': lambda H: not satisfiable(Or(Not(H), And(S1, S2))),
}
candidates = [H1, 'Y', And('X1', Not('Y')), Iff('Y', 'X1')]
truth = [tt_entails(H, S1) and tt_entails(H, S2) for H in candidates]
print('truth for 4 candidate H2s :', truth)
for name, f in options.items():
    got = [f(H) for H in candidates]
    print(f'{name:22s}    : {got}' + ('  <- correct' if got == truth else ''))

# Additional problems 5.1
print('(X | Y) |= Y            :', tt_entails(Or('X', 'Y'), 'Y'))
print('~X | (Y & Z) |= X => Y  :', tt_entails(Or(Not('X'), And('Y', 'Z')), Implies('X', 'Y')))
party = Implies(Or(Implies('Food', 'Party'), Implies('Drinks', 'Party')),
                Implies(And('Food', 'Drinks'), 'Party'))
print('party sentence valid    :', valid(party))
```

```text
Y X1 X2 | S1 S2   (only the models of H1)
T  T  T |  T  T
T  T  F |  T  T
T  F  T |  T  T
F  F  F |  T  F
H1 |= S1: True   H1 |= S2: False
truth for 4 candidate H2s : [False, True, False, False]
SAT(H & ~(S1 & S2))       : [True, False, True, True]
SAT(~H | (S1 & S2))       : [True, True, True, True]
~SAT(H & ~(S1 & S2))      : [False, True, False, False]  <- correct
~SAT(~H | (S1 & S2))      : [False, False, False, False]
(X | Y) |= Y            : False
~X | (Y & Z) |= X => Y  : True
party sentence valid    : True
```

```python
def drop_subsumed(clauses):
    """If clause A is a subset of clause B, B is redundant: whenever A holds, B holds."""
    return [c for c in clauses if not any(d < c for d in clauses)]

p, q, r = 'p', 'q', 'r'
for name, s in [('(a)', Implies(Iff(p, q), And(Not(p), r))),
                ('(b)', And(Or(p, q), And(p, r))),
                ('(c)', Implies(Implies(p, q), r))]:
    raw = to_cnf(s)
    print(f'{name} {show(s)}')
    print(f'    CNF: {show_cnf(raw)}   simplified: {show_cnf(drop_subsumed(raw))}')
```

```text
(a) ((p <=> q) => (~p & r))
    CNF: (p | q | r) (~p | ~q) (~p | ~q | r)   simplified: (p | q | r) (~p | ~q)
(b) ((p | q) & (p & r))
    CNF: (p | q) (p) (r)   simplified: (p) (r)
(c) ((p => q) => r)
    CNF: (p | r) (~q | r)   simplified: (p | r) (~q | r)
```

### What just happened

**Problem 1.** To test $H_1 \models S$, you only need the rows where $H_1$ is true; a row where $H_1$ is false can't be a counterexample. $H_1$ has four models. $S_1$ is true in all four, so $H_1\models S_1$. $S_2$ fails in the last one, $Y$ false and $X_1, X_2$ false: there $\neg X_1\vee X_2$ is true but $Y$ is false. One counterexample is enough: $H_1 \not\models S_2$.

**Problem 2.** First, "$H\models S_1$ and $H\models S_2$" is the same as $H\models S_1\wedge S_2$: the models of $H$ sit inside both sets exactly when they sit inside the intersection. Then use the most useful sentence in the chapter: entailment holds iff $H\wedge\neg(S_1\wedge S_2)$ is *unsatisfiable*, so the answer is $\neg\mathrm{SAT}(H_2\wedge\neg(S_1\wedge S_2))$. The code tried all four expressions on four different hypotheses, and only that one agrees with the truth table every time. The second option tests whether $H\Rightarrow(S_1\wedge S_2)$ is *satisfiable*, which is almost always true and proves nothing; validity is what you'd need.

**Problem 3.** $(X\vee Y)\not\models Y$: the counterexample is $X$ true, $Y$ false. $\neg X\vee(Y\wedge Z)\models X\Rightarrow Y$: to break it you'd need $X$ true and $Y$ false, and that makes the left side false. The party sentence is valid. In CNF both sides become the same clause, $\neg \mathit{Food}\vee\neg \mathit{Drinks}\vee \mathit{Party}$, so the sentence has the form $P\Rightarrow P$.

**Problem 4.** Our `to_cnf` follows the same four steps as the recitation's solution, then `drop_subsumed` does the last cleanup a human does by eye. For (a), distributing produces $(p\vee q\vee r)$, $(\neg p\vee\neg q)$, and $(\neg p\vee\neg q\vee r)$ (the tautologies $p\vee\neg p$ and $\neg q\vee q\vee r$ were already dropped). The third clause contains the second, so it's redundant: whenever $(\neg p\vee\neg q)$ holds, so does the longer clause. Final answer $(p\vee q\vee r)\wedge(\neg p\vee\neg q)$, matching the solution. For (b), the sentence is already CNF, $(p\vee q)\wedge p\wedge r$, and $(p)$ subsumes $(p\vee q)$, leaving $p\wedge r$. For (c), $(p\vee r)\wedge(\neg q\vee r)$.

<div class="algo" markdown="1">
**Algorithm card — entailment and CNF, exam version**

1. $\alpha\models\beta$: check only the rows where $\alpha$ is true; one row with $\beta$ false is a counterexample.
2. With a SAT solver: $\alpha\models\beta \iff \neg\mathrm{SAT}(\alpha\wedge\neg\beta)$. And $\alpha\models\beta_1 \wedge \alpha\models\beta_2 \iff \alpha\models\beta_1\wedge\beta_2$.
3. Valid: $\neg\mathrm{SAT}(\neg\alpha)$, or convert to a form like $P\Rightarrow P$.
4. CNF: kill $\Leftrightarrow$, kill $\Rightarrow$, push $\neg$ in, distribute $\vee$ over $\wedge$. Then clean up:

$$(A\vee\neg A\vee\cdots)\ \text{drop (tautology)} \qquad C\subseteq C' \Rightarrow \text{drop } C' \ \text{(subsumption)}$$
</div>

## 4.12 Recitation workout: DPLL from a partial assignment

### The puzzle

Here's a DPLL question in the recitation's style. The sentence is

$$(A\vee\neg B\vee D)\wedge(\neg A\vee B\vee E)\wedge(A\vee\neg C\vee\neg F)\wedge(B\vee C\vee F)\wedge(\neg C\vee\neg D\vee\neg E)\wedge(D\vee E\vee F),$$

and DPLL has already assigned $A$ = False, $B$ = True. Which symbol is now pure? What do you set it to? Which clause is a unit clause? And is there a satisfying assignment? Plus a conceptual one: can assigning a pure symbol ever *create* a new unit clause?

The method on paper is always the same: plug in the assignment, cross out satisfied clauses, delete false literals from the others, then look at what's left. Let's make the computer show its scratch work.

### The code

```python
def dpll_status(clauses, model):
    """One line per clause: satisfied, or what's left of it. Then pure literals and unit clauses."""
    for i, c in enumerate(clauses, 1):
        v = clause_value(c, model)
        rest = [l for l in c if l.lstrip('-') not in model]
        print(f'   ({i}) {show_clause(c):18s}', 'satisfied' if v is True else
              'FALSE' if v is False else f'-> {show_clause(rest)}' + ('  UNIT' if len(rest) == 1 else ''))
    open_syms = sorted({l.lstrip('-') for c in clauses for l in c} - set(model))
    pure = [s for s in open_syms if len({l.startswith('-') for c in clauses
            if clause_value(c, model) is not True for l in c if l.lstrip('-') == s}) == 1]
    print('   pure symbols:', pure or 'none')

S = [frozenset(c) for c in (['A', '-B', 'D'], ['-A', 'B', 'E'], ['A', '-C', '-F'],
                            ['B', 'C', 'F'], ['-C', '-D', '-E'], ['D', 'E', 'F'])]
model = {'A': False, 'B': True}
for step, extra in [('start: A=F, B=T', {}), ('pure symbol C -> set C=F', {'C': False}),
                    ('unit clause (1) -> set D=T', {'D': True})]:
    model = {**model, **extra}
    print(step)
    dpll_status(S, model)

# Part (c): can assigning a pure symbol ever CREATE a unit clause?  Try 3000 random cases.
rng = random.Random(4)
created = tested = 0
for trial in range(3000):
    cl = [frozenset(c) for c in random_3sat(5, 8, rng.random())]
    partial = {f'x{v}': rng.random() < 0.5 for v in rng.sample(range(5), rng.randint(0, 2))}
    s, val = find_pure_symbol(sorted({l.lstrip('-') for c in cl for l in c} - set(partial)), cl, partial)
    if s is None:
        continue
    units = lambda m: {c for c in cl if clause_value(c, m) is None
                       and sum(l.lstrip('-') not in m for l in c) == 1}
    tested += 1
    created += bool(units({**partial, s: val}) - units(partial))
print(f'pure-symbol assignments tried: {tested}, new unit clauses created: {created}')
```

```text
start: A=F, B=T
   (1) (A | ~B | D)       -> (D)  UNIT
   (2) (~A | B | E)       satisfied
   (3) (A | ~C | ~F)      -> (~C | ~F)
   (4) (B | C | F)        satisfied
   (5) (~C | ~D | ~E)     -> (~C | ~D | ~E)
   (6) (D | E | F)        -> (D | E | F)
   pure symbols: ['C']
pure symbol C -> set C=F
   (1) (A | ~B | D)       -> (D)  UNIT
   (2) (~A | B | E)       satisfied
   (3) (A | ~C | ~F)      satisfied
   (4) (B | C | F)        satisfied
   (5) (~C | ~D | ~E)     satisfied
   (6) (D | E | F)        -> (D | E | F)
   pure symbols: ['D', 'E', 'F']
unit clause (1) -> set D=T
   (1) (A | ~B | D)       satisfied
   (2) (~A | B | E)       satisfied
   (3) (A | ~C | ~F)      satisfied
   (4) (B | C | F)        satisfied
   (5) (~C | ~D | ~E)     satisfied
   (6) (D | E | F)        satisfied
   pure symbols: none
pure-symbol assignments tried: 1875, new unit clauses created: 0
```

### What just happened

After $A$ = F, $B$ = T, clauses (2) and (4) are satisfied and crossed out. Among what's left, $C$ appears only as $\neg C$ (in (3) and (5)), so **$C$ is pure**, and we set **$C$ = False** to make those literals true. Clause (1) has lost both $A$ and $\neg B$ and has only $D$ left: it is a **unit clause** (it was one even before we touched $C$), so **$D$ = True** is forced. Then every clause is satisfied, whatever $E$ and $F$ are. So **yes, it's satisfiable** with $A$ = F, $B$ = T.

Notice the middle step: after $C$ = F, the status lists $D$, $E$, $F$ as pure too, *and* $D$ as a unit. Both rules agree here, and either one may fire first, depending on the order your DPLL checks them (ours checks pure symbols first). On an exam, follow whatever order the question specifies.

And the conceptual question: **no**, a pure-symbol assignment can never create a unit clause. Setting a pure symbol only ever makes literals *true* (that's the whole point of choosing its sign), so every clause it touches becomes satisfied and disappears. It never shortens a clause, and a clause has to get shorter to become a unit. The random test agrees: 1,875 pure-symbol assignments, zero new unit clauses. Compare unit propagation, which assigns a symbol that may appear with the *other* sign elsewhere, shortening those clauses; that's how one unit clause sets off a chain of others (remember the Taylor Swift trace).

<div class="algo" markdown="1">
**Algorithm card — DPLL by hand**

1. Apply the current assignment. Cross out every clause with a true literal. Delete false literals from the rest.
2. Empty clause left? Backtrack. No clauses left? SAT (unassigned symbols are free).
3. **Pure symbol:** appears with only one sign in the *remaining* clauses. Set it to make that sign true. (Never creates a unit clause: it only satisfies clauses.)
4. **Unit clause:** a remaining clause with one literal. Set that literal true. (Not "terminate", not "set to False": set the remaining *literal* true.)
5. Otherwise branch.
</div>

## 4.13 Recitation workout: encoding map coloring

### The puzzle

The last recitation problem is about *writing* a KB, the skill you need before any solver can help. Color three mutually adjacent regions X, Y, Z (a triangle) with Red, Green, Blue so that neighbors differ. What symbols do you need, and what sentences?

The natural choice is one symbol per (node, color) pair: $X_R$ means "X is red". That's 3 × 3 = 9 symbols, and in general $n\cdot c$ for $n$ nodes and $c$ colors. Then three kinds of constraint:

- **At least one color per node:** $(X_R\vee X_G\vee X_B)\wedge(Y_R\vee Y_G\vee Y_B)\wedge(Z_R\vee Z_G\vee Z_B)$. Note the pattern: $\vee$ inside, $\wedge$ between.
- **Neighbors differ:** for X and Y, $\neg(X_R\wedge Y_R)\wedge\neg(X_G\wedge Y_G)\wedge\neg(X_B\wedge Y_B)$. Same for X–Z and Y–Z.
- **At most one color per node:** $\neg(X_R\wedge X_G)\wedge\neg(X_R\wedge X_B)\wedge\neg(X_G\wedge X_B)$, and so on. This is the one people forget.

Finally, add "X is red" and prove "Y is not red". What exactly do you hand the SAT solver?

### The code

```python
# Recitation 4, problem 5.2: 3-color a triangle X-Y-Z with propositional symbols.
nodes, colors, edges = ['X', 'Y', 'Z'], ['R', 'G', 'B'], [('X', 'Y'), ('X', 'Z'), ('Y', 'Z')]
at_least_one = And(*(Or(*(n + c for c in colors)) for n in nodes))
differ = And(*(Not(And(a + c, b + c)) for a, b in edges for c in colors))
at_most_one = And(*(Not(And(n + c1, n + c2)) for n in nodes
                    for c1, c2 in itertools.combinations(colors, 2)))
syms = symbols(at_least_one)
print('symbols needed:', len(syms), '= nodes x colors =', len(nodes) * len(colors))
loose = models_of(And(at_least_one, differ), syms)
tight = models_of(And(at_least_one, differ, at_most_one), syms)
print('triangle, without "at most one color":', len(loose), 'models')
print('triangle, with it                   :', len(tight),
      ' true symbols per model:', sorted({len(m) for m in tight}), ' e.g.', min(sorted(m) for m in tight))
kb = And(at_least_one, differ, at_most_one)
# Prove KB & XR |= ~YR: add XR (the new fact) and YR (the negated query), expect UNSAT.
# Is "at most one color" really needed? Remove the Y-Z border and count again.
open_map = And(at_least_one, *(Not(And(a + c, b + c)) for a, b in edges[:2] for c in colors))
extra = [m for m in models_of(open_map, syms) if any(len([c for c in colors if n + c in m]) > 1 for n in nodes)]
print('map without the Y-Z border: models giving some node 2+ colors:', len(extra), ' e.g.', min(sorted(m) for m in extra))
print('DPLL on KB & XR & YR :', dpll_satisfiable(to_cnf(And(kb, 'XR', 'YR'))))
print('KB & XR |= ~YR       :', tt_entails(And(kb, 'XR'), Not('YR')))
```

```text
symbols needed: 9 = nodes x colors = 9
triangle, without "at most one color": 6 models
triangle, with it                   : 6  true symbols per model: [3]  e.g. ['XB', 'YG', 'ZR']
map without the Y-Z border: models giving some node 2+ colors: 18  e.g. ['XB', 'XG', 'YR', 'ZR']
DPLL on KB & XR & YR : None
KB & XR |= ~YR       : True
```

### What just happened

The KB uses 9 symbols, and with all three constraint families it has exactly 6 models, the $3! = 6$ ways to give a triangle three different colors. Every model has exactly **3** true symbols, one per node, and the true symbols *are* the coloring.

Here's something the recitation's answer glosses over. It says the "at most one color" constraint is still missing after the first two families, which is right: nothing in those sentences *says* a node can't be both red and green. But look at the second line: for this particular triangle, dropping the constraint doesn't add a single model! If X were red *and* green, Y and Z would both have to be blue, and they're neighbors. The triangle is so tight that "at most one" happens to be entailed. Remove the Y–Z border and the loophole opens wide: 18 models now give some node two or more colors (like X blue-and-green). So the recitation's point stands in general: you must write the constraint down, because you can't count on the map to enforce it.

For the last part: to prove $KB\wedge X_R\models\neg Y_R$, add the new fact $(X_R)$ and the **negated query**, $\neg\neg Y_R = (Y_R)$, and check that $KB\wedge X_R\wedge Y_R$ is unsatisfiable. DPLL returns None (UNSAT), so the proof goes through. The two clauses to add are $(X_R)$ and $(Y_R)$, not $(\neg Y_R)$: adding the query itself instead of its negation is the classic slip.

<div class="algo" markdown="1">
**Algorithm card — encoding a CSP in propositional logic**

1. One symbol per (variable, value) pair: $n\cdot c$ symbols.
2. At least one value: $\bigwedge_i \bigvee_c X_{i,c}$.
3. At most one value: $\bigwedge_i\bigwedge_{c<c'} (\neg X_{i,c}\vee\neg X_{i,c'})$.
4. Constraints, e.g. neighbors differ: $\bigwedge_{(i,j)\in E}\bigwedge_c(\neg X_{i,c}\vee\neg X_{j,c})$.
5. To prove $KB\wedge\text{fact}\models q$: run SAT on $KB\wedge\text{fact}\wedge\neg q$; UNSAT means proved.

A solution has exactly $n$ true symbols (one per variable).
</div>

<div class="trap" markdown="1">
**Watch out (recitation traps)**

- "$H\models S_1$ and $H\models S_2$" is $\neg\mathrm{SAT}(H\wedge\neg(S_1\wedge S_2))$. Satisfiability of $\neg H\vee(S_1\wedge S_2)$ is the wrong test (it asks for satisfiability, but you'd need validity).
- Only rows where the premise is true can be counterexamples to entailment.
- After CNF conversion, drop tautological clauses and subsumed (longer) clauses.
- A pure-symbol assignment never creates a unit clause. A unit clause means: set its one remaining literal true, then keep going.
- Map coloring: $n\cdot c$ symbols; "at least one" alone allows a node to have several colors; to prove $\neg Y_R$, add $Y_R$.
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
- Encoding a problem: one symbol per (variable, value); at-least-one, at-most-one, and constraint clauses. To prove $q$, add $\neg q$ and look for UNSAT.
- In FOL, $\forall$ pairs with ⇒ and $\exists$ pairs with ∧. Grounding costs $n^k$.
