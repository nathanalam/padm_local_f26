# Chapter 6 — Plans Made of Facts: Classical Planning

Imagine you're a robot in a warehouse and your boss says: "Get the box to Paris." In the search chapters we would have drawn a giant graph of every possible world and searched it. But think about how big that graph is. There are trucks, boxes, cities, and every combination of where each one could be. Writing that graph down is hopeless. And yet, you, a human, have no trouble at all. You think: the box is on the truck, the truck is in city 2, so drive to Paris and unload. You never imagined the whole graph. You thought in terms of **facts** ("the box is on the truck") and **actions that change a few facts** ("unloading makes the box be in the city and no longer on the truck").

That's classical planning. The state isn't a black box anymore. It's a set of facts, and each action is described by what it needs, what it makes true, and what it makes false. This one change in representation pays off twice. First, you can describe enormous problems in a few lines. Second, and this is the beautiful part, because the computer can *read* the actions, it can invent its own heuristics automatically, for any problem, by solving a simplified version of it. By the end of this chapter you'll have a planner that solves Towers of Hanoi and derives its own A* heuristics, without being told anything about Hanoi.

## 6.1 States as sets of facts: STRIPS and PDDL

### The puzzle

Towers of Hanoi. Three discs, d1 (smallest), d2, d3 (largest), stacked on peg1. Move them all to peg3. One disc at a time, never a bigger disc on a smaller one. How do we describe this to a computer?

A **state** is the set of ground atoms that are true right now, things like `(on d1 d2)` and `(clear peg2)`. Anything *not* in the set is false. That's the **closed-world assumption**, and it saves us from listing the thousands of things that aren't true. An **action** has three parts: **preconditions** (atoms that must be true to do it), an **add list** (atoms it makes true), and a **delete list** (atoms it makes false). This is STRIPS, and its modern dialect is PDDL. Here is the Hanoi move action in PDDL, straight from the course:

```text
(:action move
  :parameters (?disc ?from ?to)
  :precondition (and (smaller ?disc ?to)
                     (on ?disc ?from) (clear ?disc) (clear ?to))
  :effect (and (clear ?from) (on ?disc ?to)
               (not (on ?disc ?from)) (not (clear ?to))))
```

Read the effect line slowly, because this is where people make mistakes. After moving the disc, the place it came *from* is clear, and the disc is on its destination. The disc is no longer on its old spot, and the destination is no longer clear. Notice the bookkeeping on *both* ends: the source gains `clear`, the destination loses it. The `?disc` stays clear, so nothing to say about it.

The parameters with `?` are variables. Plug in actual objects and you get a **ground action**, like `move(d1, d2, peg3)`. Here's the same thing in Python.

### The code

```python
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
```

```text
init : (clear d1) (clear peg2) (clear peg3) (on d1 d2) (on d2 d3) (on d3 peg1)
goal : (on d1 d2) (on d2 d3) (on d3 peg3)
ground actions: 108 naive (3 discs x 6 x 6), 48 after static pruning
  move(d1,d2,peg2)     -> (clear d1) (clear d2) (clear peg3) (on d1 peg2) (on d2 d3) (on d3 peg1)
  move(d1,d2,peg3)     -> (clear d1) (clear d2) (clear peg2) (on d1 peg3) (on d2 d3) (on d3 peg1)
```

### What just happened

The initial state is just six atoms. The goal is three atoms, and any state containing those three counts as a goal state, whatever else is true. (A goal is a *partial* description. That's a big difference from the single goal state of our early search problems.)

Grounding gave $3 \times 6 \times 6 = 108$ candidate actions, one for every way to fill in the three parameters with objects. That's the general rule: **the number of ground actions is the product, over parameters, of how many objects each one can take**. Most are nonsense (moving d3 onto d1, moving a disc onto itself), and since `smaller` is a static fact, we can throw those out at grounding time, leaving 48.

In the initial state only two actions are applicable: d1 can go to peg2 or peg3. Every other disc is covered. And `result` is literally one line: take away the delete list, add the add list.

A word on size. With $k$ ground atoms there are at most $2^k$ states. Here `on` pairs a disc with any other object ($3\times 5=15$ atoms) and `clear` takes any of the 6 objects, so there are 21 dynamic atoms and the bound is $2^{21}$, about 2 million. The reachable states number only 27. The factored description is tiny, but the state space it implies can be astronomically large in general, which is why we still need good search.

<div class="algo" markdown="1">
**Algorithm card — STRIPS semantics**

- State $s$: set of true ground atoms (closed world). Goal $g$: a set of atoms; $s$ is a goal state iff $g\subseteq s$.
- $a$ applicable in $s$ iff $\mathrm{Pre}(a)\subseteq s$.

$$\mathrm{Result}(s,a) = \left(s\setminus \mathrm{Del}(a)\right)\cup \mathrm{Add}(a)$$

- # ground actions $=\prod_{\text{params}}(\#\text{objects each can take})$. # states $\le 2^{\#\text{ground atoms}}$.
- PDDL splits a *domain* (predicates, action schemas) from a *problem* (objects, init, goal).
</div>

<div class="trap" markdown="1">
**Watch out (exam traps)**

- When writing effects: every precondition the action makes false needs a `(not …)`; every new fact gets added. Double-check the `clear`/`free` bookkeeping on *both* the source and the destination.
- Closed world: atoms not listed in the initial state are false.
- A goal is a conjunction; any state containing it counts.
</div>

## 6.2 Forward search: progression

### The puzzle

Now that we can compute applicable actions and their results, planning is just graph search again. Start at the initial state, generate successors with `result`, and search. This is **forward** or **progression** search. Breadth-first search gives the shortest plan.

### The code

```python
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
```

```text
BFS: 7 steps, 26 states expanded
   move(d1,d2,peg3)
   move(d2,d3,peg2)
   move(d1,peg3,d2)
   move(d3,peg1,peg3)
   move(d1,d2,peg1)
   move(d2,peg2,d3)
   move(d1,peg1,d2)
```

### What just happened

Seven moves, the famous $2^3-1$. BFS expanded essentially the whole reachable state space to find it. For three discs, who cares. For a logistics problem with fifty packages, the reachable space is beyond astronomical, and blind search is dead. We need a heuristic. But Hanoi is just one domain, and we want a planner that works on *any* domain. Where would a domain-independent heuristic come from? Hold that thought for Section 6.4.

## 6.3 Backward search: regression

### The puzzle

You can also plan backwards from the goal. Ask: which action could have been the *last* one? It had better add something we want, and it had better not delete anything we want. Such an action is **relevant**. If we use it, what must have been true just before? Everything in the goal that the action didn't provide, plus the action's own preconditions. That new, smaller-or-different goal is the **regression** of the goal through the action.

Why bother? Because the goal mentions only a few atoms, there are often far fewer relevant actions than applicable ones. Backward search focuses on what matters.

### The code

```python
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
```

```text
relevant to the goal:
  move(d1,d3,d2)       new goal: (clear d1) (clear d2) (on d1 d3) (on d2 d3) (on d3 peg3)
  move(d1,peg1,d2)     new goal: (clear d1) (clear d2) (on d1 peg1) (on d2 d3) (on d3 peg3)
  move(d1,peg2,d2)     new goal: (clear d1) (clear d2) (on d1 peg2) (on d2 d3) (on d3 peg3)
  move(d1,peg3,d2)     new goal: (clear d1) (clear d2) (on d1 peg3) (on d2 d3) (on d3 peg3)
  move(d2,d1,d3)       new goal: (clear d2) (clear d3) (on d1 d2) (on d2 d1) (on d3 peg3)
  move(d2,peg1,d3)     new goal: (clear d2) (clear d3) (on d1 d2) (on d2 peg1) (on d3 peg3)
  move(d2,peg2,d3)     new goal: (clear d2) (clear d3) (on d1 d2) (on d2 peg2) (on d3 peg3)
  move(d2,peg3,d3)     new goal: (clear d2) (clear d3) (on d1 d2) (on d2 peg3) (on d3 peg3)
  move(d3,d1,peg3)     new goal: (clear d3) (clear peg3) (on d1 d2) (on d2 d3) (on d3 d1)
  move(d3,d2,peg3)     new goal: (clear d3) (clear peg3) (on d1 d2) (on d2 d3) (on d3 d2)
  move(d3,peg1,peg3)   new goal: (clear d3) (clear peg3) (on d1 d2) (on d2 d3) (on d3 peg1)
  move(d3,peg2,peg3)   new goal: (clear d3) (clear peg3) (on d1 d2) (on d2 d3) (on d3 peg2)
regression BFS: 7 steps, 179053 subgoals expanded
regression BFS, impossible subgoals pruned: 7 steps, 27 subgoals expanded
```

### What just happened

Of the 48 actions, only a handful are relevant to the final goal: the ones that put a disc in its final spot. Each regressed goal keeps the goal atoms the action didn't provide and adds the action's preconditions. Now look at the very first line: "d1 on d3 *and* d2 on d3". Two discs on the same disc! Or the fourth: d1 on peg3 and d3 on peg3. These subgoals are physically impossible, but regression doesn't know that. It only knows the action descriptions, and nothing in them says "a disc can only hold one thing". So backward search happily chases ghosts.

The numbers show how bad it gets: plain regression BFS expanded 179,053 subgoals to find the 7-step plan, while forward BFS expanded 26 states. The ghosts multiply. Add a few lines of domain knowledge, a *state invariant* that rejects impossible subgoals, and the count collapses to 27. That's the lesson of regression: focusing on relevant actions is good, but the subgoal space includes sets of atoms that no real state could ever contain, and you need to prune them.

<div class="algo" markdown="1">
**Algorithm card — Regression (backward) search**

1. Start from the goal set $g$.
2. $a$ is **relevant** to $g$ iff $\mathrm{Add}(a)\cap g\neq\emptyset$ and $\mathrm{Del}(a)\cap g=\emptyset$.
3. Regress: $g' = (g\setminus \mathrm{Add}(a))\cup \mathrm{Pre}(a)$.
4. Stop when $g'\subseteq s_0$. The actions, read in the order found, form the plan.

*Complete* with graph search over subgoals; subgoal sets can be unreachable (inconsistent) states.
</div>

## 6.4 Heuristics for free: the relaxed planning graph

### The puzzle

Here's the trick that made modern planners fast. Take the real problem and make it *easier*, then solve the easy one quickly, and use its solution length as a heuristic for the real one. Which simplification? **Ignore all delete lists.** In the relaxed world, facts are never lost. Once the disc is on peg2, it's on peg2 forever, even after you move it to peg3. Once peg2 is clear, it stays clear, even after you put something on it. It's like a world where nothing is ever used up.

In that world, planning is easy. Start with the facts of the current state, $F_0$. Find every action whose preconditions are all in $F_0$: that's action layer $A_0$. Add all their effects: that's $F_1 = F_0\cup \mathrm{Add}(A_0)$. Repeat. The fact layers only grow. Stop when all the goals appear (the goal's **level**), or when nothing new shows up (the goal is unreachable even relaxed, so $h=\infty$). This is the **relaxed planning graph** (RPG).

From it, three classic heuristics:

- $h_{\max}$: the cost of the *hardest single goal*, where a fact's cost is 1 + the cost of the cheapest action's preconditions, and preconditions combine by **max**. With unit costs this is the level where all goals have appeared.
- $h_{\text{add}}$: the same, but costs combine by **sum**. It pretends subgoals don't share any work.
- $h_{\text{FF}}$: actually extract a relaxed plan by walking the RPG backwards, and count its actions.

And the ideal one, $h^+$: the length of the *optimal* relaxed plan.

Let's start with the F24 exam question: what's the depth of the RPG for the 3-disc Hanoi start?

### The code

```python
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
```

```text
F1:  2 actions in A0; new facts: (clear d2) (on d1 peg2) (on d1 peg3)
F2:  8 actions in A1; new facts: (clear d3) (on d2 peg2) (on d2 peg3)
F3: 17 actions in A2; new facts: (clear peg1) (on d1 d3) (on d3 peg2) (on d3 peg3)
goal levels: {'on d1 d2': 0, 'on d2 d3': 0, 'on d3 peg3': 3} -> depth 3
```

### What just happened

Two of the three goal atoms, `(on d1 d2)` and `(on d2 d3)`, are true in $F_0$, and in a relaxed world they *stay* true forever. So the only goal that matters is `(on d3 peg3)`. Layer 1: d1 can move to peg2 or peg3, which adds `(clear d2)`. Layer 2: d2 can now move, and in particular it can move to peg2, because `(clear peg2)` was never deleted, even though d1 is "on" it. That adds `(clear d3)`. Layer 3: d3 moves to peg3. Depth 3. That's the exam answer.

Compare that to the real answer, 7. The relaxation let discs "stay" in two places at once and let pegs stay clear under a disc. That's exactly the kind of optimism that makes a heuristic admissible.

Now let's compute all the heuristics.

```python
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
```

```text
relaxed plan: ['move(d1,d2,peg2)', 'move(d2,d3,peg2)', 'move(d3,peg1,peg3)']
at the start state:  h_max = 3  h_add = 3  h_FF = 3  h+ = 3  h* = 7
```

### What just happened

All four relaxed heuristics agree at the start: 3, while the truth is 7. The relaxed plan that FF extracted is the three-move story from the RPG: d1 out of the way, d2 out of the way, d3 to peg3.

How do $h_{\max}$ and $h_{\text{add}}$ differ? Think of a goal with two parts. If part A costs 3 and part B costs 4, $h_{\max}$ says 4: "at least as hard as the hardest part". That's an underestimate, so it's admissible, but it's weak, because it ignores everything except one goal. $h_{\text{add}}$ says 7: "do them separately". That's often much closer to the truth, but if A and B share work (the same action helps both), it double-counts, and can overestimate. $h_{\text{FF}}$ sits between: it builds an actual relaxed plan, so shared actions are counted once, but the plan it extracts isn't necessarily the shortest relaxed plan, so it's not admissible either. $h^+$ is the optimal relaxed plan: admissible and informative, but computing it is NP-hard, as you can feel from our BFS over sets of facts.

Let's check the admissibility claims for real, on every reachable state of 3- and 4-disc Hanoi, and then race them inside A*.

```python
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
```

```text
3 discs, 27 states. States where h > h* (overestimates):
   goal count: 0  h_max: 0  h_add: 0  h_FF: 0  h+: 0
4 discs, 81 states. States where h > h* (overestimates):
   goal count: 0  h_max: 0  h_add: 0  h_FF: 0  h+: 0
two lamps: h* = 1 (flip the master)
   goal count: 2  h_max: 1  h_add: 2  h_FF: 2  h+: 1
relaxed plan: ['flip(master)', 'flip(lamp1)']
```

### What just happened

On Hanoi, nobody ever overestimates, not even $h_{\text{add}}$ and $h_{\text{FF}}$. That surprised me the first time. But think about why. Overestimating needs *shared work*: one action that helps several goals at once, which $h_{\text{add}}$ then pays for twice. In Hanoi every move puts exactly one disc somewhere, so it achieves at most one `on` goal, and there's nothing to double count. An experiment that finds no counterexample proves nothing about admissibility in general.

So I built the smallest counterexample I could. Two lamps, and a master switch that lights both. The true answer is 1. $h_{\text{add}}$ says 2: lamp1 costs 1, lamp2 costs 1, add them, never noticing it's the same flip. $h_{\text{FF}}$ also says 2, because when it extracted a plan it picked the lamp1 switch for lamp1 (an equally "easy" achiever) and then still needed the master for lamp2. Goal count overestimates too, for the same reason. Meanwhile $h_{\max}$ and $h^+$ say 1. So: $h_{\max}$ and $h^+$ are admissible; $h_{\text{add}}$, $h_{\text{FF}}$, and plain goal counting are not.

Now the race. A* is the same algorithm as in the search chapters, with the goal test on pop.

```python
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
```

```text
heuristic      3 discs: len  expanded   4 discs: len  expanded
zero (UCS)                  7       26               15       68
goal count                  7       15               15       53
h_max                       7       17               15       57
h_add                       7       10               15       36
h_FF                        7       15               15       50
h+                          7       15               15       51
```

### What just happened

Every heuristic found the optimal plans here (7 and 15 moves), even the inadmissible ones; inadmissibility means A* *might* return a longer plan, not that it must. Every heuristic beat blind search, and $h_{\text{add}}$ expanded the fewest: because it adds up the goals instead of taking the hardest one, it is a bigger number, closer to $h^*$, and so A* wastes less time. $h_{\max}$ is the weakest of the relaxed heuristics, and $h^+$ improves on it (it is always at least $h_{\max}$). The general lesson: $h_{\max}$ is admissible but weak, $h_{\text{add}}$ and $h_{\text{FF}}$ are inadmissible but usually more informative, which is why satisficing planners (planners that want *a* good plan fast, not a provably optimal one) use them with greedy best-first search. On Hanoi the differences are modest, because every relaxed heuristic is badly fooled by the "a peg stays clear under a disc" optimism. On logistics-style domains the gap is enormous.

<div class="algo" markdown="1">
**Algorithm card — Relaxed planning graph and its heuristics**

1. $F_0 = s$.
2. $A_i = \{a : \mathrm{Pre}(a)\subseteq F_i\}$, $\;F_{i+1} = F_i\cup \mathrm{Add}(A_i)$. Layers only grow; no mutexes.
3. Stop when $g\subseteq F_i$ (the goal's level) or when $F_{i+1}=F_i$ (unreachable: $h=\infty$).

Fact costs: $c(p)=0$ if $p\in s$, else $c(p)=\min_{a:\,p\in\mathrm{Add}(a)}\left[1 + C(\mathrm{Pre}(a))\right]$.

| Heuristic | Definition | Admissible? |
|---|---|---|
| $h_{\max}$ / level | $C=\max$; max over goals of their level | yes |
| $h_{\text{add}}$ | $C=\sum$; sum over goals | no (more informative) |
| $h_{\text{FF}}$ | # actions in a relaxed plan extracted backward | no |
| $h^+$ | optimal delete-relaxed plan length | yes (NP-hard) |
| ignore preconditions | ≈ # unsatisfied goals (set cover) | yes if solved optimally |

$$h_{\max}\le h^+\le h^*,\qquad h^+\le h_{\text{FF}},\qquad h_{\max}\le h_{\text{add}}$$
</div>

<div class="trap" markdown="1">
**Watch out (exam traps)**

- F24 Hanoi: `(on d2 d3)` and `(on d1 d2)` are true in $F_0$ and stay true, so only `(on d3 peg3)` is needed. Level 1: move d1→peg2. Level 2: move d2→peg2 (`clear peg2` was never deleted). Level 3: move d3→peg3. Depth 3.
- Dropping *any* precondition is a relaxation, so the optimal length of the relaxed problem is admissible. The more you relax, the smaller $h$ gets. Dropping `(clear ?disc)` lets $n$ discs move in $n$ steps; that's a smaller $h$ than dropping `(smaller ?disc ?to)`.
- The RPG has no mutexes. Mutexes belong to GraphPlan.
</div>

## 6.5 GraphPlan mutexes and TAMP, briefly

The relaxed graph throws away a lot of information: it happily lets d1 be on peg2 and on peg3 at the same time. **GraphPlan** (Blum and Furst, 1995) builds the same layered graph *with* delete effects and records which pairs of things can't happen together, called **mutexes**. Two actions in a layer are mutex if they have **inconsistent effects** (one deletes what the other adds), **interference** (one deletes a precondition of the other), or **competing needs** (their preconditions are mutex in the previous layer). Two facts are mutex if one is the negation of the other, or if every way of achieving them is pairwise mutex. The graph grows until all goals appear with no mutex between them, and then GraphPlan searches backward through the graph for a plan. The level at which the goals first appear non-mutex is a tighter admissible heuristic than $h_{\max}$.

Finally, real robots don't live in a world of pure symbols. "Move the cup to the shelf" is a fine STRIPS action, but whether the arm can *actually* reach the shelf without hitting anything is a geometry question for a motion planner (the PRM and RRT world). **Task and motion planning** (TAMP) glues the two together: a symbolic task planner proposes a sequence of actions, a motion planner checks whether each one is geometrically feasible, and failures are fed back to the task planner as new constraints ("you can't reach the cup while the box is in the way"), and it tries again.

<div class="algo" markdown="1">
**Algorithm card — GraphPlan mutexes and TAMP**

*Action mutexes:* inconsistent effects, interference, competing needs.
*Fact mutexes:* negations of each other, or all pairs of achieving actions are mutex.
*GraphPlan:* expand until goals are present and pairwise non-mutex, then search backward; if it fails, expand another layer.

*TAMP loop:* task planner proposes a symbolic plan → motion planner checks feasibility → on failure, add the reason as a constraint and replan.
</div>

<div class="world" markdown="1">
**Out in the world**

- **Space missions** — NASA's Remote Agent, which flew on Deep Space 1 in 1999, used an onboard planner to generate the spacecraft's activity plans from goals; planning-and-scheduling systems in this tradition are used for missions and rover operations.
- **Robotics** — ROS 2's PlanSys2 package lets robot developers write tasks in PDDL and call off-the-shelf planners; TAMP methods are an active research area for household and warehouse manipulators.
- **Video games** — Goal-Oriented Action Planning (GOAP), used for enemy AI in the game *F.E.A.R.*, is STRIPS-style planning: actions with preconditions and effects, searched with A*.
- **The planning competitions** — the International Planning Competition has driven PDDL since 1998; FF (Hoffmann's planner, the source of $h_{\text{FF}}$) and Fast Downward are classic entrants whose heuristics you've just implemented in miniature.
</div>

## 6.6 Recitation workout: writing PDDL and drawing relaxed graphs by hand

### The puzzle

Recitation 5 asks four kinds of planning questions. Write a domain and a problem file. Draw a relaxed planning graph and read off $h_{\text{FF}}$. Explain why a relaxed plan can be wildly shorter than the real one. And patch a domain when the story changes ("now the robot has only one hand", "now there are two robots"). Each one is a few lines on top of the machinery we already built. Let's do them in order.

First, the Hanoi *problem file* for 3 pegs and 2 discs. The domain is the `move` action from Section 6.1, with predicates `(clear ?x)`, `(on ?x ?y)`, `(smaller ?x ?y)`. The problem file lists the objects, the initial state and the goal:

```text
(define (problem hanoi3p2d) (:domain hanoi)
  (:objects peg1 peg2 peg3 d1 d2)
  (:init (smaller d1 peg1) (smaller d2 peg1) (smaller d1 peg2) (smaller d2 peg2)
         (smaller d1 peg3) (smaller d2 peg3) (smaller d1 d2)
         (clear peg2) (clear peg3) (clear d1) (on d2 peg1) (on d1 d2))
  (:goal (and (on d2 peg3) (on d1 d2))))
```

Two things to notice. The `smaller` facts must be written out in `:init`, every one of them, because of the closed-world assumption: if `(smaller d1 peg3)` isn't listed, it's false, and d1 can never go onto peg3. And pegs are "smaller-than" targets for every disc, which is the trick that lets one `move` action handle both "disc onto disc" and "disc onto empty peg". Our `hanoi(n)` grounder builds exactly these facts.

Second, a two-block world from the recitation. The arm can `pickup(?x)` (needs `clear ?x`, `ontable ?x`, `handempty`; gives `holding ?x`; deletes the other three) and `stack(?x ?y)` (needs `holding ?x`, `clear ?y`; gives `on ?x ?y`, `clear ?x`, `handempty`; deletes `holding ?x`, `clear ?y`). Both blocks start on the table, clear, hand empty. Goal: `(on a b)` and `(ontable b)`.

### The code

```python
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
```

```text
hanoi3p2d plan: ['move(d1,d2,peg2)', 'move(d2,peg1,peg3)', 'move(d1,peg2,d2)']
F0: (clear a) (clear b) (handempty) (ontable a) (ontable b)
A0: ['pickup(a)', 'pickup(b)']
F1: (new) (holding a) (holding b)
A1: ['pickup(a)', 'stack(a,b)', 'pickup(b)', 'stack(b,a)']
F2: (new) (on a b) (on b a)
relaxed plan: ['pickup(a)', 'stack(a,b)']
h_FF = 2  h_max = 2  h_add = 2  true plan: ['pickup(a)', 'stack(a,b)']
```

### What just happened

The Hanoi problem file solves in three moves, the expected $2^2-1$.

The blocks RPG is the picture the recitation draws. Layer $F_0$ is the initial state. $A_0$ holds both pickups, which are applicable because both blocks are clear and on the table and the hand is empty. $F_1$ adds `holding a` *and* `holding b`, which is physically impossible with one hand, but the relaxed world never deletes `handempty`, so both pickups fit in one layer. $A_1$ adds the two stacks (and repeats the pickups; in the hand-drawn version these repeats are the "no-op" lines that carry facts forward). $F_2$ contains `(on a b)`, and `(ontable b)` has been there since $F_0$. So the goal first appears at level 2.

To get $h_{\text{FF}}$, walk backward exactly like the recitation's table. At $F_2$ we need `(on a b)` (achieved by `stack(a,b)`, +1) and `(ontable b)` (a no-op from below, free). `stack(a,b)` needs `holding a` and `clear b` at $F_1$: `holding a` comes from `pickup(a)` (+1), `clear b` is a no-op. Everything left is in $F_0$. Two actions, so $h_{\text{FF}} = 2$, which here equals the true plan length.

### The puzzle, part two: when the relaxation lies

Now a problem built to fool the relaxation. Four facts, four actions, start from nothing, and the goal is all four facts:

| Action | Pre | Add | Delete |
|---|---|---|---|
| $a_1$ | — | $f_1$ | — |
| $a_2$ | $f_1$ | $f_2$ | $f_1$ |
| $a_3$ | $f_1,f_2$ | $f_3$ | $f_1,f_2$ |
| $a_4$ | $f_1,f_2,f_3$ | $f_4$ | $f_1,f_2,f_3$ |

Each new fact *eats* all the ones below it. Before you run it, guess the relaxed plan length and the real one.

```python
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
```

```text
A1: ['a1']  ->  F1: (f1)
A2: ['a1', 'a2']  ->  F2: (f1) (f2)
A3: ['a1', 'a2', 'a3']  ->  F3: (f1) (f2) (f3)
A4: ['a1', 'a2', 'a3', 'a4']  ->  F4: (f1) (f2) (f3) (f4)
relaxed plan: ['a1', 'a2', 'a3', 'a4']
h_FF = 4  h_max = 4  h_add = 15
optimal real plan (15 steps): a1 a2 a1 a3 a1 a2 a1 a4 a1 a2 a1 a3 a1 a2 a1
```

### What just happened

(I've labeled the layers $A_1,F_1,\ldots$ the way the recitation does, starting the count at 1.) The relaxed graph climbs one fact per layer, and the relaxed plan is just $a_1a_2a_3a_4$: length 4. The real optimal plan is 15. Why such a gap? In the real world $a_2$ *deletes* $f_1$, so after making $f_2$ you have to run $a_1$ again to get $f_1$ back; $a_3$ wipes out $f_1$ and $f_2$, so you rebuild both; and so on. Look at the plan: it's a binary counter! $f_1$ is the ones bit, $f_2$ the twos bit, and so on, and counting from 0000 to 1111 takes $2^4-1 = 15$ steps, with $a_1$ (flip the lowest bit) appearing 8 times. The relaxed graph can't see any of this, because in it $f_1$ and $f_2$ happily coexist in $F_2$. In GraphPlan terms, $f_1$ and $f_2$ should be **mutex** at that level, since the only way to make $f_2$ destroys $f_1$.

A pretty coincidence: $h_{\text{add}}$ comes out to exactly 15. The fact costs are $c(f_1)=1$, $c(f_2)=1+1=2$, $c(f_3)=1+(1+2)=4$, $c(f_4)=1+(1+2+4)=8$, and $1+2+4+8=15$. Summing costs "rebuilds" each precondition separately, which happens to be exactly what the real world forces you to do here. Don't read too much into it: $h_{\text{add}}$ is still inadmissible in general (remember the two lamps).

### The puzzle, part three: changing the story

The recitation's last planning problem: a robot with `Go(?x ?y)`, `Pick(?o ?x)`, `Drop(?o ?x)`. As written, `Pick` only needs the robot and the object to be in the same place, so the robot can pick up as many objects as it likes. How do you limit it to one object? Add a fact `(EmptyHand)`: require it in `Pick`, delete it in `Pick`, add it back in `Drop`. How about several robots, each with one hand? Give every robot-related predicate a robot argument: `(At ?r ?x)`, `(Holding ?r ?o)`, `(EmptyHand ?r)`, and add `?r` to every action's parameters. Let's check that the patches do what we claim, by planning for two objects that must go from L1 to L2.

```python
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
```

```text
1 robot, original operators  5 steps: Pick(R1,o1,L1) Pick(R1,o2,L1) Go(R1,L1,L2) Drop(R1,o1,L2) Drop(R1,o2,L2)
1 robot, with (EmptyHand)    7 steps: Pick(R1,o1,L1) Go(R1,L1,L2) Drop(R1,o1,L2) Go(R1,L2,L1) Pick(R1,o2,L1) Go(R1,L1,L2) Drop(R1,o2,L2)
2 robots, (EmptyHand ?r)     6 steps: Pick(R1,o1,L1) Go(R1,L1,L2) Drop(R1,o1,L2) Pick(R2,o2,L1) Go(R2,L1,L2) Drop(R2,o2,L2)
```

### What just happened

With the original operators the planner exploits the loophole immediately: pick both, walk once, drop both. Five steps. With `EmptyHand`, the second `Pick` is blocked until a `Drop` gives the hand back, so the robot makes two trips: seven steps. With two one-handed robots, each carries one object: six actions. (A classical plan is a *sequence*, so the two robots' actions are listed one after the other even though in reality they could run in parallel.)

The pattern to remember: **a resource that can be used up becomes a fact**. You require it in the precondition, delete it when you use it, and add it back when you release it. And to go from "one robot" to "many robots", turn the constant `Robot` into a parameter `?r` everywhere it appears, in predicates and actions alike. If you forget it in one place, say `(EmptyHand)` without `?r`, then all the robots share one hand.

### A side trip: first-order logic, for the curious

The recitation ends with optional first-order logic practice. We don't use quantifiers in this course (PDDL's `?x` parameters are as far as we go), but they are easy to understand in code: over a finite world, $\forall$ is Python's `all`, $\exists$ is `any`, and $P\rightarrow Q$ is `not P or Q`. Here are the recitation's sentences, checked in a little made-up world.

```python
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
```

```text
1 Emily is a surgeon or a lawyer         True
2 Joe is an actor with another job       True
3 all surgeons are doctors               True
4 Joe has no lawyer                      True
5 Emily has a boss who is a lawyer       True
6 a lawyer whose customers are doctors   True
7 every surgeon has a lawyer             True
```

Each line is the recitation's formula transcribed literally. For example, sentence 7, $\forall v\,(\omega(v,s)\rightarrow\exists x\,(\omega(x,l)\wedge\delta(v,x)))$, is `all(not surgeon(v) or any(lawyer(x) and customer(v, x)))`. Two habits worth stealing: "all A are B" is $\forall v\,(A\rightarrow B)$, never $\forall v\,(A\wedge B)$ (that would say everyone is both); and "some A is B" is $\exists v\,(A\wedge B)$, never $\exists v\,(A\rightarrow B)$ (that is true as soon as anyone isn't an A). In this world Joe is a customer of Ann, a surgeon, not a lawyer, so sentence 4 holds; change Ann's job to lawyer and it flips.

<div class="algo" markdown="1">
**Algorithm card — Planning recitation checklist**

- *Problem file:* list every object; list every true fact in `:init`, including static ones like `smaller` (closed world); the goal is a conjunction.
- *Relaxed planning graph by hand:* $F_0$ = init; $A_i$ = every action whose preconditions are in $F_i$; $F_{i+1}=F_i\cup\mathrm{Add}(A_i)$; carry facts forward with no-ops; stop when the goal appears.
- *$h_{\text{FF}}$ by hand:* put each goal at its first level; from the top level down, pick one achiever per needed fact (a no-op if the fact was already there below), +1 per real action, and push its preconditions down as new needs. $h_{\text{FF}}$ = number of real actions.
- *Relaxed vs real:* the gap comes from deletes that force you to rebuild facts (the binary counter: relaxed 4, real $2^4-1=15$).
- *Patching a domain:* a consumable resource is a fact you require, delete on use, add on release; many agents = add a `?r` parameter to every predicate and action that mentions the agent.
</div>

## The whole chapter on one napkin

- A state is a set of true ground atoms (closed world). A goal is a set of atoms; any state containing it is a goal state.
- $a$ is applicable iff $\mathrm{Pre}(a)\subseteq s$; $\mathrm{Result}(s,a)=(s\setminus\mathrm{Del}(a))\cup\mathrm{Add}(a)$.
- # ground actions = product of the object counts per parameter. # states $\le 2^{\#\text{atoms}}$.
- **Progression** searches forward from $s_0$. **Regression**: relevant iff Add∩g≠∅ and Del∩g=∅; $g'=(g\setminus\mathrm{Add})\cup\mathrm{Pre}$.
- **Delete relaxation**: ignore delete lists. The RPG's layers only grow; stop at the goal's level or at a fixpoint ($h=\infty$).
- $h_{\max}$ and $h^+$ are admissible; $h_{\text{add}}$ and $h_{\text{FF}}$ are not, but are more informative. $h^+$ is NP-hard.
- Dropping any precondition gives an admissible heuristic; more relaxation means smaller $h$.
- F24 Hanoi RPG depth is 3 (true plan length 7).
- GraphPlan adds mutexes; TAMP couples a task planner with a motion planner.
- Relaxed plans can be far too short when deletes force rebuilding: the 4-fact "binary counter" has $h_{\text{FF}}=4$ but $h^*=15$.
- Patching PDDL: a consumable resource (one hand) is a fact you require, delete, and give back; many robots means a `?r` argument everywhere.
