"""Runnable code for ch06_planning of the PADM Feynman-style book.
All code blocks from the chapter, in order. Run: python ch06_planning.py"""
# ---- block 1 ----
import itertools, heapq, math
from collections import namedtuple, deque

# A ground action: name, preconditions, add list, delete list (all frozensets of atoms).
Action = namedtuple('Action', 'name pre add dele')

def hanoi(n=3):
    discs = [f'd{i}' for i in range(1, n + 1)]          # d1 is the smallest
    pegs = ['peg1', 'peg2', 'peg3']
    objects = discs + pegs
    # (smaller ?x ?y) is STATIC: no action changes it, so we check it once, while grounding.
    smaller = {(a, b) for i, a in enumerate(discs) for b in discs[i + 1:]} | \
              {(d, p) for d in discs for p in pegs}
    actions, naive = [], 0
    for disc, frm, to in itertools.product(discs, objects, objects):
        naive += 1
        if len({disc, frm, to}) < 3 or (disc, to) not in smaller:
            continue                                     # can never be applicable: skip it
        actions.append(Action(f'move({disc},{frm},{to})',
                              pre=frozenset({('on', disc, frm), ('clear', disc), ('clear', to)}),
                              add=frozenset({('clear', frm), ('on', disc, to)}),
                              dele=frozenset({('on', disc, frm), ('clear', to)})))
    def tower(peg):                                      # d1 on d2 on ... on dn on peg
        return {('on', d, b) for d, b in zip(discs, discs[1:] + [peg])}
    init = frozenset(tower('peg1') | {('clear', 'd1'), ('clear', 'peg2'), ('clear', 'peg3')})
    goal = frozenset(tower('peg3'))                      # a conjunction: just these atoms
    return init, goal, actions, naive

def applicable(s, a):
    return a.pre <= s                                    # Pre(a) is a subset of s

def result(s, a):
    return (s - a.dele) | a.add                          # (s minus Del) union Add

def fmt(atoms):
    return ' '.join('(' + ' '.join(p) + ')' for p in sorted(atoms))

init, goal, actions, naive = hanoi(3)
print('init :', fmt(init))
print('goal :', fmt(goal))
print(f'ground actions: {naive} naive (3 discs x 6 x 6), {len(actions)} after static pruning')
for a in actions:
    if applicable(init, a):
        print(f'  {a.name:20s} ->', fmt(result(init, a)))


# ---- block 2 ----
def bfs_plan(init, goal, actions):
    frontier, parent = deque([init]), {init: None}
    expanded = 0
    while frontier:
        s = frontier.popleft()
        expanded += 1
        if goal <= s:                                    # goal test on pop
            plan = []
            while parent[s]:
                s, a = parent[s]
                plan.append(a.name)
            return plan[::-1], expanded
        for a in actions:
            if applicable(s, a):
                t = result(s, a)
                if t not in parent:
                    parent[t] = (s, a)
                    frontier.append(t)
    return None, expanded

plan, expanded = bfs_plan(init, goal, actions)
print(f'BFS: {len(plan)} steps, {expanded} states expanded')
for step in plan:
    print('  ', step)


# ---- block 3 ----
def relevant(g, a):
    return bool(a.add & g) and not (a.dele & g)          # helps, and doesn't undo the goal

def regress(g, a):
    return (g - a.add) | a.pre                           # g' = (g minus Add) union Pre

def regression_plan(init, goal, actions, possible=lambda g: True):
    frontier, parent = deque([goal]), {goal: None}
    expanded = 0
    while frontier:
        g = frontier.popleft()
        expanded += 1
        if g <= init:                                    # the start state satisfies this subgoal
            plan = []
            while parent[g]:
                g, a = parent[g]
                plan.append(a.name)
            return plan, expanded                        # already in forward order
        for a in actions:
            if relevant(g, a):
                g2 = regress(g, a)
                if g2 not in parent and possible(g2):
                    parent[g2] = (g, a)
                    frontier.append(g2)
    return None, expanded

print('relevant to the goal:')
for a in actions:
    if relevant(goal, a):
        print(f'  {a.name:20s} new goal:', fmt(regress(goal, a)))
plan, expanded = regression_plan(init, goal, actions)
print(f'regression BFS: {len(plan)} steps, {expanded} subgoals expanded')

def hanoi_possible(g):
    """Domain knowledge: could any real Hanoi state contain all the atoms in g?"""
    on = [p[1:] for p in g if p[0] == 'on']
    movers, supports = [d for d, _ in on], [x for _, x in on]
    clear = {p[1] for p in g if p[0] == 'clear'}
    return (len(set(movers)) == len(movers)              # no disc is on two things
            and len(set(supports)) == len(supports)      # nothing holds two discs
            and not clear & set(supports)                # a clear object has nothing on it
            and all(not (x.startswith('d') and x < d) for d, x in on))   # no big disc on a small one

plan, expanded = regression_plan(init, goal, actions, hanoi_possible)
print(f'regression BFS, impossible subgoals pruned: {len(plan)} steps, {expanded} subgoals expanded')


# ---- block 4 ----
def rpg(s, goal, actions):
    """Relaxed planning graph. Returns (level of each fact, fact layers, action layers) or None."""
    level = {p: 0 for p in s}
    F, fact_layers, action_layers = set(s), [set(s)], []
    while not goal <= F:
        A = [a for a in actions if a.pre <= F]           # A_i: everything applicable in F_i
        new = set().union(*(a.add for a in A)) - F       # F_{i+1} = F_i plus Add(A_i), no deletes
        if not new:
            return None                                  # fixpoint without the goal: h = infinity
        for p in new:
            level[p] = len(fact_layers)
        F = F | new
        action_layers.append(A)
        fact_layers.append(set(F))
    return level, fact_layers, action_layers

level, F, A = rpg(init, goal, actions)
for i in range(1, len(F)):
    print(f'F{i}: {len(A[i - 1]):2d} actions in A{i - 1}; new facts:', fmt(F[i] - F[i - 1]))
print('goal levels:', {' '.join(g): level[g] for g in sorted(goal)}, '-> depth', len(F) - 1)


# ---- block 5 ----
def h_cost(s, goal, actions, combine):
    """h_max (combine=max) or h_add (combine=sum): cost of each fact, by fixpoint iteration."""
    cost = {p: 0 for p in s}
    changed = True
    while changed:
        changed = False
        for a in actions:
            if all(p in cost for p in a.pre):
                c = 1 + combine([cost[p] for p in a.pre])        # cost of the action
                for p in a.add:
                    if c < cost.get(p, math.inf):
                        cost[p], changed = c, True
    if any(g not in cost for g in goal):
        return math.inf
    return combine([cost[g] for g in goal])

def h_max(s, goal, actions): return h_cost(s, goal, actions, lambda xs: max(xs, default=0))
def h_add(s, goal, actions): return h_cost(s, goal, actions, sum)

def h_ff(s, goal, actions, show_plan=False):
    """Extract a relaxed plan backwards through the RPG and count its actions."""
    graph = rpg(s, goal, actions)
    if graph is None:
        return math.inf
    level, F, A = graph
    todo = {k: set() for k in range(len(F))}
    for g in goal:
        todo[level[g]].add(g)
    chosen = []
    for k in range(len(F) - 1, 0, -1):                   # from the top layer down
        for g in sorted(todo[k]):
            if any(g in a.add for a in chosen):
                continue                                 # already achieved by a chosen action
            a = min((a for a in A[k - 1] if g in a.add),   # an achiever, easiest preconditions
                    key=lambda a: (sum(level[p] for p in a.pre), a.name))
            chosen.append(a)
            for p in a.pre:
                todo[level[p]].add(p)                    # its preconditions become subgoals
    if show_plan:
        print('relaxed plan:', [a.name for a in reversed(chosen)])
    return len(chosen)

def h_plus(s, goal, actions):
    """Optimal delete-relaxed plan length h+, by BFS over relaxed states. Exponential in general!"""
    start = frozenset(s)
    frontier, seen = deque([(start, 0)]), {start}
    while frontier:
        F, d = frontier.popleft()
        if goal <= F:
            return d
        for a in actions:
            if a.pre <= F and not a.add <= F:            # only actions that add something new
                G = F | a.add
                if G not in seen:
                    seen.add(G)
                    frontier.append((G, d + 1))
    return math.inf

def h_goalcount(s, goal, actions): return len(goal - s)
def h_zero(s, goal, actions): return 0

print('at the start state:  h_max =', h_max(init, goal, actions), ' h_add =', h_add(init, goal, actions),
      ' h_FF =', h_ff(init, goal, actions, show_plan=True), ' h+ =', h_plus(init, goal, actions),
      ' h* = 7')


# ---- block 6 ----
def reachable(init, actions):
    seen, frontier = {init}, deque([init])
    while frontier:
        s = frontier.popleft()
        for a in actions:
            if applicable(s, a) and result(s, a) not in seen:
                seen.add(result(s, a))
                frontier.append(result(s, a))
    return seen

HEURISTICS = [('zero (UCS)', h_zero), ('goal count', h_goalcount), ('h_max', h_max),
              ('h_add', h_add), ('h_FF', h_ff), ('h+', h_plus)]

for n in (3, 4):
    init_n, goal_n, actions_n, _ = hanoi(n)
    states = reachable(init_n, actions_n)
    h_star = {s: len(bfs_plan(s, goal_n, actions_n)[0]) for s in states}
    print(f'{n} discs, {len(states)} states. States where h > h* (overestimates):')
    print('   ' + '  '.join(f'{name}: {sum(h(s, goal_n, actions_n) > h_star[s] for s in states)}'
                         for name, h in HEURISTICS[1:]))

# A room with two lamps. One switch lights lamp1; the master switch lights both at once.
lamps = [Action('flip(lamp1)', frozenset(), frozenset({('on', 'lamp1')}), frozenset()),
         Action('flip(master)', frozenset(), frozenset({('on', 'lamp1'), ('on', 'lamp2')}), frozenset())]
lamp_goal = frozenset({('on', 'lamp1'), ('on', 'lamp2')})
print('two lamps: h* = 1 (flip the master)')
print('   ' + '  '.join(f'{name}: {h(frozenset(), lamp_goal, lamps)}' for name, h in HEURISTICS[1:]))
h_ff(frozenset(), lamp_goal, lamps, show_plan=True)


# ---- block 7 ----
def astar(init, goal, actions, h):
    tie = itertools.count()                              # FIFO tie-breaking, deterministic
    frontier = [(h(init, goal, actions), 0, next(tie), init)]
    best_g, parent, closed, expanded = {init: 0}, {init: None}, set(), 0
    while frontier:
        f, g, _, s = heapq.heappop(frontier)
        if s in closed:
            continue
        closed.add(s)
        expanded += 1
        if goal <= s:                                    # goal test on pop
            length = 0
            while parent[s]:
                s, length = parent[s][0], length + 1
            return length, expanded
        for a in actions:
            if applicable(s, a):
                t = result(s, a)
                if g + 1 < best_g.get(t, math.inf):
                    best_g[t], parent[t] = g + 1, (s, a)
                    heapq.heappush(frontier, (g + 1 + h(t, goal, actions), g + 1, next(tie), t))
    return None, expanded

print(f'{"heuristic":12s} {"3 discs: len  expanded":>24s} {"4 discs: len  expanded":>24s}')
for name, h in HEURISTICS:
    row = f'{name:12s}'
    for n in (3, 4):
        init_n, goal_n, actions_n, _ = hanoi(n)
        length, expanded = astar(init_n, goal_n, actions_n, h)
        row += f'{length:>17d}{expanded:>9d}'
    print(row)


# ---- block 8 ----
init2, goal2, actions2, _ = hanoi(2)
plan2, _ = bfs_plan(init2, goal2, actions2)
print('hanoi3p2d plan:', plan2)

def blocks_world(blocks):
    acts = []
    for x in blocks:
        acts.append(Action(f'pickup({x})',
                           pre=frozenset({('clear', x), ('ontable', x), ('handempty',)}),
                           add=frozenset({('holding', x)}),
                           dele=frozenset({('clear', x), ('ontable', x), ('handempty',)})))
        for y in blocks:
            if y != x:
                acts.append(Action(f'stack({x},{y})',
                                   pre=frozenset({('holding', x), ('clear', y)}),
                                   add=frozenset({('on', x, y), ('clear', x), ('handempty',)}),
                                   dele=frozenset({('holding', x), ('clear', y)})))
    start = frozenset({('ontable', b) for b in blocks} | {('clear', b) for b in blocks} | {('handempty',)})
    return start, acts

b_init, b_actions = blocks_world(['a', 'b'])
b_goal = frozenset({('on', 'a', 'b'), ('ontable', 'b')})
b_level, b_F, b_A = rpg(b_init, b_goal, b_actions)
print('F0:', fmt(b_F[0]))
for i in range(1, len(b_F)):
    print(f'A{i - 1}:', [a.name for a in b_A[i - 1]])
    print(f'F{i}: (new)', fmt(b_F[i] - b_F[i - 1]))
print('h_FF =', h_ff(b_init, b_goal, b_actions, show_plan=True),
      ' h_max =', h_max(b_init, b_goal, b_actions), ' h_add =', h_add(b_init, b_goal, b_actions),
      ' true plan:', bfs_plan(b_init, b_goal, b_actions)[0])


# ---- block 9 ----
f = {k: (f'f{k}',) for k in range(1, 5)}                 # atoms ('f1',), ..., ('f4',)
counter = [Action('a1', frozenset(), frozenset({f[1]}), frozenset()),
           Action('a2', frozenset({f[1]}), frozenset({f[2]}), frozenset({f[1]})),
           Action('a3', frozenset({f[1], f[2]}), frozenset({f[3]}), frozenset({f[1], f[2]})),
           Action('a4', frozenset({f[1], f[2], f[3]}), frozenset({f[4]}), frozenset({f[1], f[2], f[3]}))]
c_init, c_goal = frozenset(), frozenset(f.values())
c_level, c_F, c_A = rpg(c_init, c_goal, counter)
for i in range(1, len(c_F)):
    print(f'A{i}: {[a.name for a in c_A[i - 1]]}  ->  F{i}: {fmt(c_F[i])}')
print('h_FF =', h_ff(c_init, c_goal, counter, show_plan=True), ' h_max =', h_max(c_init, c_goal, counter),
      ' h_add =', h_add(c_init, c_goal, counter))
c_plan, _ = bfs_plan(c_init, c_goal, counter)
print(f'optimal real plan ({len(c_plan)} steps):', ' '.join(c_plan))


# ---- block 10 ----
def robot_world(robots, objects, one_hand):
    """Ground Go/Pick/Drop. With one_hand, Pick needs (EmptyHand r), Drop gives it back."""
    locs, acts = ['L1', 'L2'], []
    for r in robots:
        hand = frozenset({('EmptyHand', r)}) if one_hand else frozenset()
        for x in locs:
            for y in locs:
                if x != y:
                    acts.append(Action(f'Go({r},{x},{y})', frozenset({('At', r, x)}),
                                       frozenset({('At', r, y)}), frozenset({('At', r, x)})))
            for o in objects:
                acts.append(Action(f'Pick({r},{o},{x})', frozenset({('At', r, x), ('At', o, x)}) | hand,
                                   frozenset({('Holding', r, o)}), frozenset({('At', o, x)}) | hand))
                acts.append(Action(f'Drop({r},{o},{x})', frozenset({('At', r, x), ('Holding', r, o)}),
                                   frozenset({('At', o, x)}) | hand, frozenset({('Holding', r, o)})))
    start = {('At', r, 'L1') for r in robots} | {('At', o, 'L1') for o in objects}
    if one_hand:
        start |= {('EmptyHand', r) for r in robots}
    return frozenset(start), frozenset({('At', o, 'L2') for o in objects}), acts

for label, robots, one_hand in [('1 robot, original operators ', ['R1'], False),
                                ('1 robot, with (EmptyHand)   ', ['R1'], True),
                                ('2 robots, (EmptyHand ?r)    ', ['R1', 'R2'], True)]:
    s0, g, acts = robot_world(robots, ['o1', 'o2'], one_hand)
    p, _ = bfs_plan(s0, g, acts)
    print(f'{label} {len(p)} steps:', ' '.join(p))


# ---- block 11 ----
people = ['Emily', 'Joe', 'Ann', 'Bob']
job = {('Emily', 'lawyer'), ('Joe', 'actor'), ('Joe', 'doctor'), ('Ann', 'surgeon'),
       ('Ann', 'doctor'), ('Bob', 'lawyer')}
customer = {('Ann', 'Bob'), ('Joe', 'Ann')}           # (x, y): x is a customer of y
boss = {('Bob', 'Emily')}                             # (x, y): x is the boss of y
jobs = {j for _, j in job}
w = lambda u, j: (u, j) in job
sentences = {
    '1 Emily is a surgeon or a lawyer':       w('Emily', 'surgeon') or w('Emily', 'lawyer'),
    '2 Joe is an actor with another job':     w('Joe', 'actor') and any(j != 'actor' and w('Joe', j) for j in jobs),
    '3 all surgeons are doctors':             all(not w(u, 'surgeon') or w(u, 'doctor') for u in people),
    '4 Joe has no lawyer':                    not any(('Joe', u) in customer and w(u, 'lawyer') for u in people),
    '5 Emily has a boss who is a lawyer':     any((u, 'Emily') in boss and w(u, 'lawyer') for u in people),
    '6 a lawyer whose customers are doctors': any(w(u, 'lawyer') and all(not (x, u) in customer or w(x, 'doctor')
                                                                        for x in people) for u in people),
    '7 every surgeon has a lawyer':           all(not w(u, 'surgeon') or any(w(x, 'lawyer') and (u, x) in customer
                                                                            for x in people) for u in people)}
for text, truth in sentences.items():
    print(f'{text:40s} {truth}')
