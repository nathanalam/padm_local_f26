"""Runnable code for ch05_csp of the PADM Feynman-style book.
All code blocks from the chapter, in order. Run: python ch05_csp.py"""
# ---- block 1 ----
import random, math
from collections import deque

class CSP:
    """Binary CSP: variables, domains, a neighbor graph, and a constraint test."""
    def __init__(self, variables, domains, neighbors, constraint):
        self.variables = list(variables)
        self.domains = {v: list(domains[v]) for v in self.variables}
        self.neighbors = neighbors                  # var -> list of vars it shares a constraint with
        self.constraint = constraint                # constraint(X, x, Y, y) -> True if allowed

def australia():
    edges = ['WA NT', 'WA SA', 'NT SA', 'NT Q', 'SA Q', 'SA NSW', 'SA V', 'Q NSW', 'NSW V']
    variables = ['WA', 'NT', 'SA', 'Q', 'NSW', 'V', 'T']
    neighbors = {v: [] for v in variables}
    for e in edges:
        a, b = e.split()
        neighbors[a].append(b)
        neighbors[b].append(a)
    return CSP(variables, {v: ['R', 'G', 'B'] for v in variables}, neighbors,
               lambda X, x, Y, y: x != y)

def consistent(csp, var, val, assignment):
    """Does var=val agree with every already-assigned neighbor?"""
    return all(csp.constraint(var, val, n, assignment[n])
               for n in csp.neighbors[var] if n in assignment)

def backtracking(csp):
    stats = {'assignments': 0, 'backtracks': 0}
    def recurse(assignment):
        if len(assignment) == len(csp.variables):
            return assignment                                      # complete and consistent
        var = next(v for v in csp.variables if v not in assignment)  # fixed order
        for val in csp.domains[var]:
            if consistent(csp, var, val, assignment):
                assignment[var] = val
                stats['assignments'] += 1
                if recurse(assignment):
                    return assignment
                del assignment[var]                                # undo, try the next value
        stats['backtracks'] += 1                                   # every value failed: dead end
        return None
    return recurse({}), stats

print(backtracking(australia()))


# ---- block 2 ----
def queens(n):
    cols = list(range(n))
    return CSP(cols, {c: list(range(n)) for c in cols},
               {c: [d for d in cols if d != c] for c in cols},
               lambda X, x, Y, y: x != y and abs(x - y) != abs(X - Y))

def forward_check(csp, var, val, assignment, domains):
    """Prune each unassigned neighbor's domain against var=val. False if any empties."""
    for n in csp.neighbors[var]:
        if n not in assignment:
            domains[n] = [y for y in domains[n] if csp.constraint(var, val, n, y)]
            if not domains[n]:
                return False
    return True

def solve(csp, mrv=False, lcv=False, inference=None):
    stats = {'assignments': 0, 'backtracks': 0}

    def legal(var, assignment, domains):
        return [x for x in domains[var] if consistent(csp, var, x, assignment)]

    def pick_var(assignment, domains):
        free = [v for v in csp.variables if v not in assignment]
        if not mrv:
            return free[0]
        # MRV, then degree (most constraints with unassigned vars), then original order
        return min(free, key=lambda v: (len(legal(v, assignment, domains)),
                                        -sum(n not in assignment for n in csp.neighbors[v])))

    def order_values(var, assignment, domains):
        vals = legal(var, assignment, domains)
        if not lcv:
            return vals
        def ruled_out(x):    # how many neighbor options would x eliminate?
            return sum(not csp.constraint(var, x, n, y)
                       for n in csp.neighbors[var] if n not in assignment for y in domains[n])
        return sorted(vals, key=ruled_out)

    def recurse(assignment, domains):
        if len(assignment) == len(csp.variables):
            return dict(assignment)
        var = pick_var(assignment, domains)
        for val in order_values(var, assignment, domains):
            assignment[var] = val
            stats['assignments'] += 1
            new_domains = {v: list(d) for v, d in domains.items()}
            new_domains[var] = [val]
            if inference is None or inference(csp, var, val, assignment, new_domains):
                result = recurse(assignment, new_domains)
                if result:
                    return result
            del assignment[var]
        stats['backtracks'] += 1
        return None

    return recurse({}, {v: list(d) for v, d in csp.domains.items()}), stats

def board(rows):
    n = len(rows)
    return '\n'.join(' '.join('Q' if rows[c] == r else '.' for c in range(n)) for r in range(n))

sol, st = solve(queens(8))
print(board([sol[c] for c in range(8)]))
print(st)


# ---- block 3 ----
def revise(csp, domains, X, Y):
    """Delete values of X that have no support in D_Y. Return True if D_X shrank."""
    removed = False
    for x in list(domains[X]):
        if not any(csp.constraint(X, x, Y, y) for y in domains[Y]):
            domains[X].remove(x)
            removed = True
    return removed

def ac3(csp, domains, queue=None, log=None):
    """Make every arc consistent. Returns False iff some domain is wiped out."""
    if queue is None:
        queue = [(X, Y) for X in csp.variables for Y in csp.neighbors[X]]   # all arcs, both directions
    queue = deque(queue)
    while queue:
        X, Y = queue.popleft()
        before = list(domains[X])
        if revise(csp, domains, X, Y):
            if log is not None:
                log.append(f'REVISE({X},{Y}): {before} -> {domains[X]}')
            if not domains[X]:
                return False
            for Z in csp.neighbors[X]:
                if Z != Y:
                    queue.append((Z, X))       # Z may have lost its support in X
    return True

def mac(csp, var, val, assignment, domains):
    """Maintaining arc consistency: after var=val, run AC-3 starting from arcs into var."""
    return ac3(csp, domains, [(n, var) for n in csp.neighbors[var] if n not in assignment])

aus = australia()
d = {v: list(aus.domains[v]) for v in aus.variables}
d['WA'], d['Q'] = ['R'], ['G']
fc = {v: list(x) for v, x in d.items()}
forward_check(aus, 'WA', 'R', {'WA': 'R'}, fc)
forward_check(aus, 'Q', 'G', {'WA': 'R', 'Q': 'G'}, fc)
print('after forward checking:', {v: ''.join(x) for v, x in fc.items()})
log = []
print('AC-3 consistent?', ac3(aus, d, log=log))
print('\n'.join(log))

tri = CSP('XYZ', {v: ['R', 'G'] for v in 'XYZ'},
          {'X': ['Y', 'Z'], 'Y': ['X', 'Z'], 'Z': ['X', 'Y']}, lambda X, x, Y, y: x != y)
dt = {v: list(tri.domains[v]) for v in tri.variables}
print('triangle, 2 colors: AC-3 consistent?', ac3(tri, dt), dt,
      ' solution:', solve(tri)[0])


# ---- block 4 ----
configs = [('plain backtracking', {}),
           ('forward checking', dict(inference=forward_check)),
           ('FC + MRV', dict(inference=forward_check, mrv=True)),
           ('FC + MRV + LCV', dict(inference=forward_check, mrv=True, lcv=True)),
           ('MAC + MRV + LCV', dict(inference=mac, mrv=True, lcv=True))]
print(f'{"":20s}' + ''.join(f'{f"{n}-queens":>22s}' for n in (8, 16, 24)))
print(f'{"":20s}' + '      assign  backtrack' * 3)
for name, kw in configs:
    row = f'{name:20s}'
    for n in (8, 16, 24):
        if n == 24 and not kw:
            row += f'{"(too slow)":>22s}'
            continue
        sol, st = solve(queens(n), **kw)
        assert sol and all(queens(n).constraint(a, sol[a], b, sol[b]) for a in sol for b in sol if a != b)
        row += f'{st["assignments"]:>12d}{st["backtracks"]:>10d}'
    print(row)


# ---- block 5 ----
def tree_solve(csp, domains=None, log=None):
    """Solve a tree-structured CSP (a forest is fine) with no backtracking."""
    domains = {v: list(d) for v, d in (domains or csp.domains).items()}
    parent, order = {}, []
    for root in csp.variables:                 # one BFS per connected component
        if root in parent:
            continue
        parent[root] = None
        order.append(root)
        i = len(order) - 1
        while i < len(order):                  # BFS gives a topological order: parents first
            for Y in csp.neighbors[order[i]]:
                if Y not in parent:
                    parent[Y] = order[i]
                    order.append(Y)
            i += 1
    checks = 0
    for X in reversed(order):                  # backward pass: leaves -> root
        if parent[X] is not None:
            checks += len(domains[parent[X]]) * len(domains[X])
            revise(csp, domains, parent[X], X)
            if not domains[parent[X]]:
                return None, checks
    assignment = {}
    for X in order:                            # forward pass: root -> leaves, never backtracks
        p = parent[X]
        assignment[X] = next(x for x in domains[X]
                             if p is None or csp.constraint(X, x, p, assignment[p]))
    return assignment, checks

def without(csp, removed):
    """The same CSP with some variables (the cutset) deleted."""
    keep = [v for v in csp.variables if v not in removed]
    return CSP(keep, csp.domains, {v: [n for n in csp.neighbors[v] if n in keep] for v in keep},
               csp.constraint)

def cutset_conditioning(csp, cutset_var):
    rest = without(csp, [cutset_var])
    for val in csp.domains[cutset_var]:                # try each value of the cutset
        doms = {v: [x for x in csp.domains[v]          # prune neighbors of the cutset
                    if v not in csp.neighbors[cutset_var] or csp.constraint(cutset_var, val, v, x)]
                for v in rest.variables}
        sol, _ = tree_solve(rest, doms)
        print(f'  {cutset_var}={val}:', 'tree solved' if sol else 'tree has no solution')
        if sol:
            return {cutset_var: val, **sol}

print('cutset conditioning on Australia, cutset = {SA}')
print(' ', cutset_conditioning(australia(), 'SA'))

rng = random.Random(0)                         # a random tree with 2000 nodes, 3 colors
n = 2000
nbrs = {i: [] for i in range(n)}
for i in range(1, n):
    p = rng.randrange(i)
    nbrs[i].append(p)
    nbrs[p].append(i)
big = CSP(range(n), {i: ['R', 'G', 'B'] for i in range(n)}, nbrs, lambda X, x, Y, y: x != y)
sol, checks = tree_solve(big)
ok = all(sol[a] != sol[b] for a in nbrs for b in nbrs[a])
print(f'random tree, n={n}: valid={ok}, constraint checks={checks} '
      f'(n*d^2 = {n * 9}); plain search space d^n = 3^{n}')


# ---- block 6 ----
def attacks(rows):
    """Number of attacking pairs of queens (rows[c] = row of the queen in column c)."""
    n = len(rows)
    return sum(rows[i] == rows[j] or abs(rows[i] - rows[j]) == j - i
               for i in range(n) for j in range(i + 1, n))

def min_conflicts_queens(n, max_steps=10_000, seed=0):
    rng = random.Random(seed)
    rows = [rng.randrange(n) for _ in range(n)]          # a complete (messy) assignment
    def conflicts(col, row):
        return sum(rows[c] == row or abs(rows[c] - row) == abs(c - col)
                   for c in range(n) if c != col)
    for step in range(max_steps):
        bad = [c for c in range(n) if conflicts(c, rows[c]) > 0]
        if not bad:
            return rows, step
        col = rng.choice(bad)                             # a random conflicted variable
        counts = [conflicts(col, r) for r in range(n)]
        best = min(counts)
        rows[col] = rng.choice([r for r in range(n) if counts[r] == best])  # least conflicts
    return None, max_steps

rows, steps = min_conflicts_queens(50)
print(f'min-conflicts, 50 queens: solved in {steps} steps, attacking pairs = {attacks(rows)}')

def hill_climb(n, rng):
    """Steepest descent on attacking pairs; stops at a local minimum."""
    rows = [rng.randrange(n) for _ in range(n)]
    while True:
        h = attacks(rows)
        best = min(((attacks(rows[:c] + [r] + rows[c + 1:]), c, r)
                    for c in range(n) for r in range(n) if r != rows[c]))
        if best[0] >= h:
            return rows, h                                 # no neighbor is strictly better: stuck
        rows[best[1]] = best[2]

def simulated_annealing(n, rng, T0=2.0, cooling=0.995, max_steps=20_000):
    rows = [rng.randrange(n) for _ in range(n)]
    T, h = T0, attacks(rows)
    for _ in range(max_steps):
        if h == 0:
            return rows, 0
        c, r = rng.randrange(n), rng.randrange(n)          # a random neighbor
        new = rows[:c] + [r] + rows[c + 1:]
        dE = h - attacks(new)                              # > 0 means the neighbor is better
        if dE > 0 or rng.random() < math.exp(dE / T):
            rows, h = new, attacks(new)
        T = max(T * cooling, 1e-3)
    return rows, h

rng = random.Random(0)
trials = 200
hc = [hill_climb(8, rng)[1] for _ in range(trials)]
print(f'hill climbing, 8 queens: solved {sum(h == 0 for h in hc)}/{trials} '
      f'from random starts; stuck runs average {sum(hc) / max(1, sum(h > 0 for h in hc)):.2f} attacks')
restarts = 0
while hill_climb(8, rng)[1] > 0:
    restarts += 1
print(f'hill climbing with random restarts: solved after {restarts} restarts')
sa = [simulated_annealing(8, rng)[1] for _ in range(20)]
print(f'simulated annealing, 8 queens: solved {sum(h == 0 for h in sa)}/20 runs')


# ---- block 7 ----
from itertools import combinations

def make_csp(variables, domain, unary, binary):
    """Build a CSP from unary tests and a list of binary rules (X, Y, test). Several rules
    on the same pair are ANDed into one constraint; each edge is stored both ways."""
    cons = {}
    for X, Y, f in binary:
        for P, Q, g in [(X, Y, f), (Y, X, lambda y, x, f=f: f(x, y))]:
            old = cons.get((P, Q))
            cons[(P, Q)] = g if old is None else (lambda x, y, a=old, b=g: a(x, y) and b(x, y))
    neighbors = {v: sorted({Y for (X, Y) in cons if X == v}) for v in variables}
    doms = {v: [x for x in domain if v not in unary or unary[v](x)] for v in variables}  # node consistency
    return CSP(variables, doms, neighbors, lambda X, x, Y, y: cons[(X, Y)](x, y))

def all_solutions(csp, domains):
    """Every complete consistent assignment inside the given domains (plain enumeration)."""
    out = []
    def rec(assignment, i):
        if i == len(csp.variables):
            out.append(tuple(assignment[v] for v in csp.variables))
            return
        v = csp.variables[i]
        for x in domains[v]:
            if consistent(csp, v, x, assignment):
                assignment[v] = x
                rec(assignment, i + 1)
                del assignment[v]
    rec({}, 0)
    return out

ITEMS = {1: 'Pho', 2: 'Apricots', 3: 'Frozen Yogurt', 4: 'Fried Rice', 5: 'Apple Pie', 6: 'Animal Crackers'}
unary = {'A': lambda x: x != 1,                  # (2)
         'B': lambda x: x in (2, 3, 6),          # (3)
         'F': lambda x: x not in (2, 4, 6),      # (4)
         'J': lambda x: x in (1, 2, 3, 4),       # (5)
         'T': lambda x: x != 6}                  # (7)
binary = [('F', 'B', lambda f, b: f != b),                         # (1)
          ('T', 'J', lambda t, j: t < j),                          # (6)
          ('F', 'J', lambda f, j: ITEMS[f][0] == ITEMS[j][0]),     # (8)
          ('B', 'A', lambda b, a: b > a)]                          # (9)
binary += [(u, o, lambda x, y: x != y) for u in 'JT' for o in 'ABFJT' if o != u]   # (10)
pot = make_csp('ABFJT', range(1, 7), unary, binary)

print('(b) rule 8 explicitly, (F,J) in', [(f, j) for f in range(1, 7) for j in range(1, 7)
                                       if ITEMS[f][0] == ITEMS[j][0]])
print('(c) edges:', len({frozenset((X, Y)) for X in pot.variables for Y in pot.neighbors[X]}))
print('(d) domains after unary rules:', pot.domains)
print('    MRV picks', min(pot.variables, key=lambda v: (len(pot.domains[v]), v)))
pre = {v: list(x) for v, x in pot.domains.items()}
ac3(pot, pre)
print('    after AC-3, before assigning F:', pre)
for val in pot.domains['F']:                           # (e) LCV for F, counted the recitation's way
    doms = {v: list(x) for v, x in pre.items()}
    doms['F'] = [val]
    ok = ac3(pot, doms)
    sols = all_solutions(pot, doms) if ok else []
    left = {v: x for v, x in doms.items() if v != 'F'} if ok else 'wiped out'
    print(f'(e) F={val}: {len(sols)} solutions, domains left {left}')


# ---- block 8 ----
runway = {'A': 'intl', 'B': 'intl', 'C': 'intl', 'D': 'dom', 'E': 'dom'}
air_unary = {'B': lambda t: t == 1, 'D': lambda t: t >= 3, 'A': lambda t: t <= 2}
air_binary = [('D', 'C', lambda d, c: d < c)]                # D lands before C leaves
air_binary += [(X, Y, lambda x, y: x != y) for X, Y in combinations('ABCDE', 2)
               if runway[X] == runway[Y]]                     # same runway: different slots
air = make_csp('ABCDE', [1, 2, 3, 4], air_unary, air_binary)
print('(b) edges:', sorted(''.join(sorted((X, Y))) for X, Y, _ in air_binary))
print('(c) after unary:', air.domains)
doms = {v: list(x) for v, x in air.domains.items()}
ac3(air, doms)
print('    after AC-3: ', doms)

def fc_mrv_trace(csp):
    """Forward checking + MRV, ties broken alphabetically, values tried low to high.
    Records every (variable, value) attempt, including the ones undone later."""
    tried = []
    def rec(assignment, domains):
        if len(assignment) == len(csp.variables):
            return dict(assignment)
        var = min((v for v in csp.variables if v not in assignment), key=lambda v: (len(domains[v]), v))
        for val in sorted(domains[var]):
            tried.append((var, val))
            assignment[var] = val
            nd = {v: list(x) for v, x in domains.items()}
            nd[var] = [val]
            if forward_check(csp, var, val, assignment, nd):
                result = rec(assignment, nd)
                if result:
                    return result
            del assignment[var]
        return None
    return rec({}, {v: list(x) for v, x in csp.domains.items()}), tried

sol, tried = fc_mrv_trace(air)
print('(d) attempts:', tried)
print('    solution:', sol)

for n in (10, 20, 40):                       # (e) a tree of n planes, n slots each: work ~ n * n^2
    chain = CSP(range(n), {i: list(range(n)) for i in range(n)},
                {i: [j for j in (i - 1, i + 1) if 0 <= j < n] for i in range(n)},
                lambda X, x, Y, y: x != y)
    print(f'(e) n={n:2d}: tree-solver constraint checks = {tree_solve(chain)[1]}')
