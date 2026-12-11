# Chapter 5 — Puzzles With Rules: Constraint Satisfaction

Take out a map of Australia and three crayons: red, green, blue. Color each of the seven states and territories so that no two neighbors share a color. Go ahead, try it in your head. You probably started with the big one in the middle, South Australia, because it touches almost everything. Then you colored around it, alternating. Tasmania you did last, or forgot, because it doesn't touch anything.

Now notice what you did *not* do. You didn't treat the map as a black box and search through "states" like a maze. You looked inside. You saw that the problem is made of *variables* (the regions), each with a set of possible *values* (the colors), tied together by *constraints* (neighbors differ). And you used that structure: you started where the constraints were tightest, and you kept track of which colors were still possible for each region.

That is the whole idea of a **constraint satisfaction problem** (CSP). In Chapter 4 we had SAT, where every variable is true or false. A CSP is the same game with bigger domains. Because the state has visible insides, we can build general-purpose tricks that work on map coloring, Sudoku, class scheduling, and N-queens alike, without knowing anything about any of them.

## 5.1 What a CSP is, and plain backtracking

### The puzzle

A CSP has three parts. **Variables** $X_1,\ldots,X_n$. **Domains** $D_i$, the values each variable may take. **Constraints**, which say which combinations are allowed. A constraint can involve one variable (**unary**: "Tasmania can't be red"), two (**binary**: "WA ≠ NT"), or more (**higher-order**: "all of these are different"). A **solution** is a complete assignment that breaks no constraint.

How would you search for one? You could generate complete colorings and test them, $3^7 = 2187$ of them. That's silly: if WA and NT are both red, every coloring that starts that way is doomed. So assign one variable at a time, check each new value against the ones already assigned, and back up as soon as something breaks. That's **backtracking search**, the depth-first search of CSPs.

### The code

```python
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
```

```text
({'WA': 'R', 'NT': 'G', 'SA': 'B', 'Q': 'R', 'NSW': 'G', 'V': 'R', 'T': 'R'}, {'assignments': 7, 'backtracks': 0})
```

### What just happened

Australia went through without a single backtrack: WA red, NT green, SA blue, Q red, NSW green, V red, T red. With three colors and this variable order, no assignment ever painted us into a corner. That's luck as much as anything. The next section shows a problem where plain backtracking gets badly lost.

Notice the two features that separate this from brute force. We assign *one variable at a time*, because assignments commute: it doesn't matter whether you color WA then NT or NT then WA, so we only consider one order. And we *check constraints as we go*, so a bad partial assignment is abandoned immediately, along with the whole subtree under it.

<div class="algo" markdown="1">
**Algorithm card — Backtracking search**

1. If the assignment is complete, return it.
2. Pick an unassigned variable $X$.
3. For each value $x\in D_X$: if $x$ is consistent with the assignment, assign it and recurse; if the recursion succeeds, return; else unassign.
4. Return failure (backtrack).

*Complete:* yes. *Time:* $O(d^n)$ in the worst case. *Space:* $O(n)$ (depth-first).
</div>

<div class="trap" markdown="1">
**Watch out (exam traps)**

- Classify constraints by *how many variables they mention*. "Only Alex can be a vampire" is **unary** (it says ≠ Vampire for everyone else, one person at a time). "Caleb and Mike have the same theme" is **binary**. "Caleb's costume is unique" is a set of binary ≠ constraints between Caleb and each other person. "Exactly two people dress as robots" or Alldiff is **higher-order**. Higher-order constraints can be turned into binary ones by adding an auxiliary variable.
- Domain size $d$ is the number of distinct values a variable can take. Read the problem carefully: if $D$ costumes are each worn by 2 people out of $N$, there are $N-D$ costumes.
</div>

## 5.2 Filtering and ordering: being clever about what to try

### The puzzle

Here is the problem that breaks naive backtracking: **N-queens**. Put $N$ queens on an $N\times N$ board so that none attacks another. Use one variable per column, $Q_c$, whose value is the row of the queen in that column. Every pair of columns has a constraint: different rows, and not on a diagonal ($|r_i - r_j| \neq |i-j|$).

Plain backtracking places a queen in column 0, then column 1, and so on, and only discovers trouble when it reaches a column where nothing fits. By then it might be many decisions past the mistake. Two kinds of cleverness help.

**Filtering** looks ahead. **Forward checking**: whenever you assign a variable, cross out the now-illegal values from each unassigned neighbor's domain. If some neighbor's domain becomes empty, back up *right now*. **MAC** (maintaining arc consistency) goes further and propagates those crossings-out to their neighbors too (Section 5.3).

**Ordering** chooses wisely. Which variable next? **MRV**, minimum remaining values: the one with the fewest legal values left, the most constrained. It's "fail first": if a variable is doomed, find out now. Break ties with the **degree** heuristic: the variable involved in the most constraints with other unassigned variables. Which value? **LCV**, least constraining value: the value that rules out the fewest choices for the neighbors. That's "fail last".

Why fail-first for variables but fail-last for values? Because every variable must get a value eventually, so you might as well hit the hard ones while the tree is small. But you only need *one* value to work, so try the one most likely to leave room for the others.

### The code

```python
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
```

```text
Q . . . . . . .
. . . . . . Q .
. . . . Q . . .
. . . . . . . Q
. Q . . . . . .
. . . Q . . . .
. . . . . Q . .
. . Q . . . . .
{'assignments': 113, 'backtracks': 105}
```

### What just happened

That's a valid 8-queens board. Plain backtracking needed 113 assignments and hit 105 dead ends to find it. Not terrible for $N=8$, but this grows exponentially. We'll race all the variants against each other in a moment; MAC needs the AC-3 function from the next section, so the race comes right after it.

<div class="algo" markdown="1">
**Algorithm card — Forward checking, MRV, degree, LCV**

- *Forward checking:* after assigning $X=x$, for every unassigned neighbor $Y$ delete each $y\in D_Y$ with $(x,y)$ disallowed (checks arcs $Y\to X$ only). Backtrack if some $D_Y=\emptyset$. Does **not** propagate further.
- *MRV:* choose $\arg\min_X |\text{legal values}(X)|$ (fail first).
- *Degree:* tie-break by the most constraints on other unassigned variables.
- *LCV:* order values by the number of neighbor values they rule out, fewest first (fail last).

*Effect:* none of these change completeness; they change how much of the tree you explore.
</div>

## 5.3 Arc consistency and AC-3

### The puzzle

Back to Australia. Say WA is red and Q is green. Forward checking crosses red off NT and SA (neighbors of WA), and green off NT, SA and NSW (neighbors of Q). Now NT is {blue} and SA is {blue}. Forward checking is happy: no domain is empty. But NT and SA are neighbors! They can't both be blue. We are already doomed, and forward checking can't see it, because it only looks at arcs pointing *into* the variable just assigned.

The fix is to make every arc consistent. An arc $X\to Y$ is **consistent** iff every value $x$ left in $D_X$ has *some* supporting value $y$ in $D_Y$ that satisfies the constraint. If $x$ has no support, it can never be part of a solution, so delete it. The procedure that does this for one arc is **REVISE**. And here's the subtle bit: deleting a value from $D_X$ might take away the only support some *other* variable $Z$ had in $X$. So after $D_X$ shrinks, every arc $Z \to X$ goes back on the queue. That's **AC-3**.

### The code

```python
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
```

```text
after forward checking: {'WA': 'R', 'NT': 'B', 'SA': 'B', 'Q': 'G', 'NSW': 'RB', 'V': 'RGB', 'T': 'RGB'}
AC-3 consistent? False
REVISE(NT,WA): ['R', 'G', 'B'] -> ['G', 'B']
REVISE(NT,Q): ['G', 'B'] -> ['B']
REVISE(SA,WA): ['R', 'G', 'B'] -> ['G', 'B']
REVISE(SA,NT): ['G', 'B'] -> ['G']
REVISE(SA,Q): ['G'] -> []
triangle, 2 colors: AC-3 consistent? True {'X': ['R', 'G'], 'Y': ['R', 'G'], 'Z': ['R', 'G']}  solution: None
```

### What just happened

Forward checking left NT = {B} and SA = {B}, with no complaint. AC-3 started with all 18 arcs (9 edges, both directions). Read the log from the top. The arcs NT → WA and NT → Q strip red and green from NT, leaving {B}. Then SA → WA removes red from SA, and SA → NT removes blue (NT's only value is blue, and neighbors must differ). SA is down to {G}, and finally SA → Q removes green, since Q is green. SA's domain is empty, and AC-3 reports failure. Contradiction found, without assigning another variable.

Now the triangle. Three mutually-different variables with only two colors: obviously impossible. But AC-3 says "consistent!" and leaves every domain untouched. Why? Each arc on its own is fine: if X is red, Y can be green. Arc consistency only looks at *pairs*. The impossibility only shows up when you look at all three at once. So remember: **arc consistency can detect failure only through an empty domain**, and an arc-consistent CSP may still have no solution.

### Now the race

```python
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
```

```text
                                  8-queens             16-queens             24-queens
                          assign  backtrack      assign  backtrack      assign  backtrack
plain backtracking           113       105       10052     10036            (too slow)
forward checking              88        45        7560      4362      286963    167406
FC + MRV                      75        44          44        21          43        15
FC + MRV + LCV                39        21         332       223         256       172
MAC + MRV + LCV               14         1         128        47          82        22
```

Look down each column. Forward checking alone cuts the work a lot, because it notices a doomed column the moment its last legal row is crossed out, instead of waiting until it reaches that column. MRV changes the game: by always working on the most cramped column, it finds trouble early, and 24-queens drops from hundreds of thousands of assignments to a few dozen. (The degree tie-break does nothing here, by the way: in N-queens every column constrains every other.)

Now an honest surprise. Adding LCV made 16- and 24-queens *worse* than FC + MRV alone. Heuristics are rules of thumb, not theorems; LCV keeps options open on average, but on a particular instance it can steer you into a longer search. Don't memorize "more heuristics = fewer nodes". MAC, compared with the same ordering (FC + MRV + LCV), cuts the dead ends substantially, because it propagates every pruning as far as it goes. Each MAC step costs more (a whole AC-3 run), but it explores fewer nodes. That's the classic trade: more thinking per node, fewer nodes.

<div class="algo" markdown="1">
**Algorithm card — AC-3**

1. Queue ← all arcs $(X,Y)$, both directions.
2. While the queue is not empty: pop $(X,Y)$.
3. If REVISE$(X,Y)$ removed something: if $D_X=\emptyset$ return failure; for each $Z\in\text{nbrs}(X)\setminus\{Y\}$ push $(Z,X)$.
4. Return success.

REVISE$(X,Y)$: delete every $x\in D_X$ with no $y\in D_Y$ such that $(x,y)$ satisfies $C(X,Y)$.

*Time:* $O(n^2 d^3)$, or $O(e d^3)$ with $e$ arcs: at most $n^2$ arcs, each re-queued at most $d$ times (once per deletion from its head), each REVISE costs $O(d^2)$. *MAC* = run AC-3 after every assignment during backtracking.
</div>

<div class="trap" markdown="1">
**Watch out (exam traps)**

- Forward checking checks only arcs from unassigned neighbors *into* the just-assigned variable. It does not propagate.
- REVISE$(X,Y)$ deletes from the **tail** $X$. After $D_X$ shrinks, re-queue arcs $(Z,X)$ that point *into* $X$.
- Arc consistency can leave a CSP that has no solution (three variables, all ≠, domains {R,G}).
- Apply unary constraints first (node consistency). In the F25 costume problem, unary pruning leaves Lila = {Ghost}; then "Caleb is unique" removes Ghost from Caleb, and the same-theme arc Mike → Caleb removes Ghost from Mike. Chains like this are what AC-3 automates.
</div>

### k-consistency, briefly

Arc consistency is the $k=2$ case of a ladder. A CSP is **k-consistent** if any consistent assignment to $k-1$ variables can be extended to any $k$-th variable. 1-consistency is node consistency (unary constraints), 2 is arc consistency, 3 is path consistency. The triangle above is 2-consistent but not 3-consistent. If a CSP is **strongly n-consistent** (k-consistent for every $k\le n$), you can solve it with no backtracking at all: just assign variables in any order, and each partial assignment is guaranteed to extend. The catch is that enforcing high $k$ costs time exponential in $k$, so in practice people stop at arcs.

## 5.4 Structure: trees are easy

### The puzzle

Here's something remarkable. Suppose the constraint graph is a **tree**: no loops. Then you can solve the CSP with no backtracking at all, in time linear in the number of variables. How?

Pick any variable as the root and hang the tree from it. Now sweep from the leaves up to the root, making each arc *parent → child* consistent with REVISE. After that sweep, every value left in a parent has a supporting value in each child. Then sweep from the root down: give the root any value left, then give each child any value consistent with its parent. The child is guaranteed to have one, because the backward sweep made sure of it. And since there are no loops, no variable has two parents that could disagree.

What if the graph is *almost* a tree? Australia isn't a tree: SA is in the middle of every loop. But delete SA and what's left is a tree. That's **cutset conditioning**: pick a small set of variables (the cutset) whose removal leaves a tree. Try each assignment of the cutset, prune the neighbors' domains, and solve the remaining tree.

### The code

```python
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
```

```text
cutset conditioning on Australia, cutset = {SA}
  SA=R: tree solved
  {'SA': 'R', 'WA': 'G', 'NT': 'B', 'Q': 'G', 'NSW': 'B', 'V': 'G', 'T': 'R'}
random tree, n=2000: valid=True, constraint checks=17991 (n*d^2 = 18000); plain search space d^n = 3^2000
```

### What just happened

With SA removed, Australia falls apart into the chain WA–NT–Q–NSW–V plus lonely Tasmania. We set SA = R, pruned red from all its neighbors, and the tree solver colored the rest in two sweeps, no backtracking. The first cutset value worked.

The random tree is the real demonstration. Two thousand variables. The search space has $3^{2000}$ complete assignments, a number with nearly a thousand digits. The tree algorithm did fewer than $n d^2 = 18000$ constraint checks and produced a valid coloring. Structure turned an exponential problem into a linear one.

<div class="algo" markdown="1">
**Algorithm card — Tree-structured CSP, $O(nd^2)$**

1. Pick a root; order variables topologically $X_1,\ldots,X_n$ (parents before children).
2. Backward pass, for $i=n,\ldots,2$: REVISE(Parent($X_i$), $X_i$).
3. Forward pass, for $i=1,\ldots,n$: give $X_i$ any value consistent with its parent.

*Cutset conditioning:* with a cutset of size $c$, try all $d^c$ cutset assignments and solve each remaining tree: $O\!\left(d^c (n-c) d^2\right)$.
*Independent subproblems* of size $c$: $O\!\left(\tfrac{n}{c}\, d^c\right)$ instead of $O(d^n)$.
</div>

| Method | General runtime |
|---|---|
| Backtracking | $O(d^n)$ |
| AC-3 | $O(n^2 d^3)$ |
| Tree CSP | $O(n d^2)$ |
| Cutset conditioning | $O(d^c (n-c) d^2)$ |

## 5.5 Local search: start with a mess and fix it

### The puzzle

Every method so far builds a solution one variable at a time. Here's a completely different approach, and it's how most people actually solve these puzzles on paper. Put down a *complete* assignment, all queens on the board, even if they attack each other. Then repeatedly pick a queen that's under attack and move it, within its column, to the row where it's attacked the least. That's **min-conflicts**. It's absurdly simple, and on N-queens it is absurdly good. It solves a million queens in a handful of moves on average, because solutions are densely spread through the space.

Min-conflicts is a kind of **hill climbing**: always move to a better neighbor. The danger of hill climbing is that the landscape has **local optima** (no neighbor is better, but you're not at the top), **plateaus** (all neighbors equally good) and **ridges**. Two classical cures. **Random restarts**: if you get stuck, start over somewhere else. **Simulated annealing**: sometimes accept a *worse* move, with a probability that depends on how much worse it is and on a "temperature" that slowly drops. Hot: wander freely. Cold: only go uphill.

### The code

```python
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
```

```text
min-conflicts, 50 queens: solved in 124 steps, attacking pairs = 0
hill climbing, 8 queens: solved 35/200 from random starts; stuck runs average 1.38 attacks
hill climbing with random restarts: solved after 3 restarts
simulated annealing, 8 queens: solved 19/20 runs
```

### What just happened

Fifty queens, solved by min-conflicts in about a hundred moves, starting from a random board. Compare that with the backtracking table, where 24 queens was already work for the plain version.

Plain steepest-descent hill climbing on 8 queens solves only a small fraction of random starts; the rest end at a local minimum, a board where every single-queen move makes things no better, yet one or two pairs still attack. (AIMA reports about 14% success for this experiment; our number is in the same neighborhood.) Random restarts fix that, cheaply: just keep trying until one run lands in the right basin. Since each try has a fixed chance of success, restarts find a solution with probability approaching 1. Simulated annealing gets there in a different way: early on, at high temperature, it happily accepts bad moves and wanders out of local minima; as it cools it settles down.

One thing none of these can do: **prove that no solution exists**. Just like WalkSAT in Chapter 4. If local search fails, you don't know whether the puzzle is impossible or you were unlucky.

<div class="algo" markdown="1">
**Algorithm card — Local search for CSPs**

*Min-conflicts:* start from a complete assignment; repeat: pick a random conflicted variable, give it the value that violates the fewest constraints (break ties randomly).

*Hill climbing:* move to the best neighbor; stop when none is better. Gets stuck at local maxima, plateaus, ridges. Random restarts make it complete with probability 1.

*Simulated annealing:* pick a random neighbor; accept if $\Delta E>0$, else accept with probability

$$P(\text{accept}) = e^{\Delta E / T},$$

with $T$ decreasing over time. With a slow enough schedule it finds a global optimum with probability approaching 1.

*None of them can prove there is no solution.*
</div>

<div class="world" markdown="1">
**Out in the world**

- **Scheduling telescopes** — min-conflicts was popularized by work on scheduling observations for the Hubble Space Telescope, where, as AIMA tells it, the time to schedule a week of observations dropped from about three weeks to around ten minutes.
- **Timetabling and rostering** — university exam timetables, airline crew rosters, and hospital shift schedules are CSPs; constraint solvers such as Google's OR-Tools CP-SAT are widely used for them.
- **Configuration** — product configurators (choose a car's options, or a computer's parts, so that everything is compatible) are CSPs where arc consistency instantly greys out the options that can't work.
- **Puzzle and layout engines** — Sudoku solvers are a direct application of constraint propagation, and the same ideas drive layout constraint solvers in user-interface toolkits (for example, Apple's Auto Layout is built on the Cassowary constraint solver).
</div>

## The whole chapter on one napkin

- A CSP is variables + domains + constraints (unary, binary, higher-order). A solution is a complete, consistent assignment.
- **Backtracking** = DFS assigning one variable at a time and checking constraints as you go. $O(d^n)$ worst case.
- **Forward checking** prunes the neighbors of the variable just assigned. It doesn't propagate.
- **AC-3** makes every arc consistent: REVISE deletes unsupported values from the tail, then re-queues arcs into it. $O(n^2d^3)$. **MAC** runs it after every assignment.
- Arc consistency can leave an unsolvable CSP (the 2-color triangle). Failure shows up only as an empty domain.
- **MRV** (+ degree) for variables: fail first. **LCV** for values: fail last.
- **Tree CSPs** are $O(nd^2)$: backward REVISE leaves→root, then assign root→leaves with no backtracking. **Cutset conditioning** turns near-trees into trees: $O(d^c(n-c)d^2)$.
- **Min-conflicts**, hill climbing with restarts, and simulated annealing work on complete assignments, are often very fast, and can't prove unsolvability.
