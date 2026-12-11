"""Runnable code for ch04_logic of the PADM Feynman-style book.
All code blocks from the chapter, in order. Run: python ch04_logic.py"""
# ---- block 1 ----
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


# ---- block 2 ----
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


# ---- block 3 ----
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


# ---- block 4 ----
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


# ---- block 5 ----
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


# ---- block 6 ----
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


# ---- block 7 ----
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


# ---- block 8 ----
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


# ---- block 9 ----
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


# ---- block 10 ----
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


# ---- block 11 ----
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


# ---- block 12 ----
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


# ---- block 13 ----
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
