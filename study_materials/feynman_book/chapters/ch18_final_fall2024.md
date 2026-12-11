# Chapter 18 — Final Prep I: The Fall 2024 Final, Worked in Code

There is a story about a student who studied for a physics exam by reading the textbook three times. He
knew every page and he still failed, because he had never once *done* a problem with a clock running. Reading
about swimming is not swimming. A past exam is the closest thing you have to the water, so this chapter
jumps in.

Here is how I would use it. First, look at the cover sheet. The Fall 2024 final had ten questions worth 118
points: Search 7, Games 10, Path Planning 12, MDPs 12, RL 10, Bayes Nets 8, Logic 17, Classical Planning 14,
Naive Bayes and Perceptron 12, Neural Networks 16. If your exam is three hours long (check yours), that's
about a minute and a half per point. A 2-point true/false deserves three minutes, not fifteen. The
instructors also said this year's final will be a little *longer*, because one question was dropped from
this one, so the clock is even tighter.

Second, **triage**. Walk through the whole exam in the first five minutes and sort the parts into three
piles:

1. *Mechanical* parts: "run two iterations of value iteration", "compute $\hat T$ and $\hat R$", "Naive Bayes
   with Laplace smoothing". These pay points for careful arithmetic. Do them first, and fast, but write
   every intermediate number down so partial credit is possible.
2. *Conceptual true/false* parts: "is alpha-beta optimal?", "can a big network get 100% test accuracy?". These
   are quick if you know the fact and a trap if you don't. Answer them on the first pass or skip them.
3. *Thinking* parts: the three-player pruning question, the "for what values of $p$" inequality, the
   state-space size. These are the ones to save time for.

For each question below I'll do the same four things. I paraphrase the problem with all the numbers you need.
I solve it in Python and print the answers. Where a part is conceptual, I write a small experiment that
*shows* the fact instead of just stating it. Then comes the hand method you'd actually use in the exam room,
then the official answer (checked against what the code printed), and finally a box of "if they change the
numbers" variations. A few of these problems already appear in earlier chapters (the Taylor Swift DPLL
in Chapter 4, the Hanoi relaxed planning graph in Chapter 6, Spot's degrees of freedom in Chapter 3). For
those I'll point back to the full treatment there and only do the parts we haven't seen.

All the code in this chapter runs as one script, so we import everything once at the top.

## 18.1 Question 1 — Search: Robo-Maze Madness (7 points)

**The problem.** Robo lives in an $M\times N$ warehouse grid. Each square starts with 0 or 1 component.
Robo starts top-left carrying nothing, can hold at most $A$ components, and must deliver every component to
the drop-off point in the bottom-right corner. There are $D$ drones. Each has a position and a heading and
shines a flashlight 3 cells ahead; getting caught ends the episode. There are also $P$ puddles at fixed,
known cells. Actions, each costing 1: pick up a component here (if there is one and Robo isn't full), drop
off everything (at the drop-off point), and move up/down/left/right. Asked: (a) the maximum branching factor,
(b) whether "number of components carried" must be in the state, and why, and (c) the minimum state-space size.

The way to answer every "state space" question is to ask: *what would I need to write on a sticky note so
that someone else could take over the search from here?* Let's let the code ask that.

```python
import itertools, math, random
from collections import Counter, deque
from fractions import Fraction as Fr
import numpy as np

# ---- Q1: Robo-Maze. What can Robo legally do in each cell? ----
def robo_actions(r, c, M, N, component_here, carrying, A):
    acts = []
    for name, dr, dc in (("up", -1, 0), ("down", 1, 0), ("left", 0, -1), ("right", 0, 1)):
        if 0 <= r + dr < M and 0 <= c + dc < N:      # can't walk off the grid
            acts.append(name)
    if component_here and carrying < A:              # 'pick' needs the carried count!
        acts.append("pick")
    if (r, c) == (M - 1, N - 1) and carrying > 0:    # drop-off is the bottom-right corner
        acts.append("drop")
    return acts

M, N, A = 4, 5, 2
legal = {(r, c): robo_actions(r, c, M, N, True, 1, A) for r in range(M) for c in range(N)}
print("action TYPES in the problem:   6")
print("most LEGAL actions in a cell: ", max(len(a) for a in legal.values()), "(interior cell, component there)")
print("legal at the drop-off corner: ", legal[(M - 1, N - 1)])

def robo_state_count(M, N, A, D):
    robo_pos  = M * N             # where Robo is
    carried   = A + 1             # 0..A components in hand
    leftovers = 2 ** (M * N)      # which squares still hold a component
    drones    = (4 * M * N) ** D  # each drone: a cell and one of 4 headings
    return robo_pos * carried * leftovers * drones   # puddles are fixed: not state

print("states for M=4, N=5, A=2, D=1:", robo_state_count(4, 5, 2, 1))
print("states for M=4, N=5, A=2, D=2:", robo_state_count(4, 5, 2, 2))
```

```text
action TYPES in the problem:   6
most LEGAL actions in a cell:  5 (interior cell, component there)
legal at the drop-off corner:  ['up', 'left', 'pick', 'drop']
states for M=4, N=5, A=2, D=1: 5033164800
states for M=4, N=5, A=2, D=2: 402653184000
```

### What just happened

The state is the sticky note. Robo's cell: $MN$ choices. How many components it holds: $A+1$ choices
($0,1,\dots,A$). Which squares still have a component: each square is a yes/no, so $2^{MN}$. Each drone has
a cell and one of four headings, so $(4MN)$ per drone and $(4MN)^D$ for all of them. Multiply:

$$|S| = MN\cdot(A+1)\cdot 2^{MN}\cdot (4MN)^D = 4^D (MN)^{D+1} (A+1)\, 2^{MN}.$$

What's *not* on the note? The puddles. They never move and are known at the start, so they belong to the
problem description, not the state. Adding one drone multiplied the count by $4MN = 80$. That's why drones,
not puddles, make this problem hard.

For part (b), look at the line marked `'pick' needs the carried count!`. The successor function can't decide
whether `pick` is legal (or whether `drop` does anything) without knowing the count. That alone makes it
necessary, and it's the official answer: "True, because it affects the successor function".

Is it also needed for the goal test? Here I think the answer key is a little generous to itself. The goal is
"every component delivered". The leftover bits tell you the floor is empty, but an empty floor is also what
you see when Robo is still *holding* the last components. To tell those apart you need "carrying = 0". So
"needed for both" is a defensible answer too. Take the key's answer on the exam, but if you pick "both",
write one line of justification. It's the kind of thing a regrade request is for.

Now look at the first three lines of output. The problem has six action *types*. But at the drop-off corner
Robo can only move up or left, because there's no square below or to the right. So it has at most 4 legal
actions there, and the most legal actions anywhere on the grid is 5: four moves plus `pick`, in the interior.

### How to do it by hand in the exam

<div class="algo" markdown="1">
**Algorithm card — sizing a search problem**

1. List every quantity that changes during the episode (agent position, inventory, which items remain,
   positions *and headings* of anything that moves). Static things (puddles, walls) are not state.
2. For each, count its values: position $MN$; a counter $0..A$ gives $A+1$; a set of $K$ yes/no flags gives
   $2^K$; $D$ independent movers give (values per mover)$^D$.
3. Multiply.
4. Branching factor = the largest number of actions available in one state. Count action *types* unless the
   question makes you think about legality.

$$|S| = \prod_i |\text{values of variable } i|$$
</div>

### The official answer

(a) **6**. (b) **True, because it affects the successor function.** (c) $4^D (MN)^{D+1}(A+1)\,2^{MN}$. The code
agrees with (c) and with the successor-function reason in (b). (See above for the goal-test caveat.)

On (a), there's a small wrinkle you should know about. The official explanation says all six actions are
available "at the drop off point". Our code shows that can't happen literally: the drop-off is a corner, so
two of the four moves walk off the grid. If you count *legal* actions, the maximum is 5. The answer key's 6
counts the action *types* (4 moves + pick + drop), which is the usual convention for "maximum branching
factor". On the exam, write 6 and, if you have five seconds, add "(counting action types; legal actions
in the corner are fewer)".

<div class="trap" markdown="1">
**If they change the numbers**

- Drones that move on a *fixed, known patrol schedule*: their positions are a function of time, so the state
  needs a time step (mod the patrol period) instead of $(4MN)^D$.
- Components that can be 0, 1 or 2 per square: $3^{MN}$ instead of $2^{MN}$.
- Robo must deliver components to the drop-off "one at a time": $A=1$, so the factor is 2.
- A "carrying" variable that only matters for the goal (say, no capacity limit): then the answer becomes
  "needed for the goal test", or not needed at all if the leftover flags already decide the goal.
- Puddles that *dry up* after $k$ steps: now they're state again (or time is).
</div>

## 18.2 Question 2 — Games: three players, one tree (10 points)

**The problem.** A three-player game tree. Left moves at the root, then Middle, then Right. Each leaf is a
vector (Left, Middle, Right), and each player maximizes its own component. Edges (a) and (b) leave the root.
Under (a) is a Middle node with edges (c) and (d). Under (c) is a Right node with one leaf, (g) = (8, 2, −10).
Under (d) is a Right node with leaves (h) = (−8, −1, 9) and (i) = (−10, 0, 10). Under (b) is a Middle node
with edges (e) and (f). Under (e) is a Right node with one leaf, (j) = (−9, 4, 5). Under (f) is a Right node
with leaves (k) = (−5, 10, −5) and (l) = (−2, 8, −6).

(a) Fill in every node's value. (b) Knowing the utilities always sum to zero, which of the edges (f), (i), (l)
can be pruned? (c) Same question if, in addition, every utility lies in $[-10, 10]$. (d) True/false facts
about two-player alpha-beta.

```python
# ---- Q2: a three-player max^n tree. Index 0 = Left, 1 = Middle, 2 = Right. ----
WHO = {"L": 0, "M": 1, "R": 2}
GAME = ("L", [("a", ("M", [("c", ("R", [("g", (8, 2, -10))])),
                            ("d", ("R", [("h", (-8, -1, 9)), ("i", (-10, 0, 10))]))])),
              ("b", ("M", [("e", ("R", [("j", (-9, 4, 5))])),
                            ("f", ("R", [("k", (-5, 10, -5)), ("l", (-2, 8, -6))]))]))])

def is_leaf(node):
    return not isinstance(node[0], str)

def maxn(node, record=None, name="root"):
    """Each player picks the child whose vector is best in ITS OWN component (ties: leftmost)."""
    if is_leaf(node):
        return node
    me, best = WHO[node[0]], None
    for edge, child in node[1]:
        v = maxn(child, record, edge)
        if best is None or v[me] > best[me]:
            best = v
    if record is not None:
        record[name] = best
    return best

vals = {}
maxn(GAME, vals)
for name in ("root", "a", "b", "c", "d", "e", "f"):
    label = "root" if name == "root" else f"node under ({name})"
    print(f"{label:>16}: {vals[name]}")
```

```text
            root: (8, 2, -10)
  node under (a): (8, 2, -10)
  node under (b): (-5, 10, -5)
  node under (c): (8, 2, -10)
  node under (d): (-10, 0, 10)
  node under (e): (-9, 4, 5)
  node under (f): (-5, 10, -5)
```

Now the pruning. In a two-player zero-sum game, one number is enough and alpha-beta knows what to do. With
three players it's murkier, so let's get the computer to be completely honest about what "can be pruned"
means. When depth-first search arrives at an edge, it has seen every leaf to the left. Everything else is
unknown: the leaves under the edge, and every subtree further right. The edge is prunable if *no possible
filling-in* of those unknowns, consistent with what we're allowed to assume, makes Left's value at the root
depend on that edge's subtree.

```python
# Brute-force pruning test. Unknowns = leaves under the edge + each subtree to the right of the
# edge's path (one unknown vector each, since such a subtree can produce any vector at all).
def get(node, path):
    return node if not path else get(node[1][path[0]][1], path[1:])

def put(node, path, new):                     # copy of the tree with get(node, path) replaced
    if not path:
        return new
    kids = list(node[1]); e, ch = kids[path[0]]
    kids[path[0]] = (e, put(ch, path[1:], new))
    return (node[0], kids)

def cut(node, path):                          # copy of the tree with that edge deleted
    kids = list(node[1])
    if len(path) == 1:
        return (node[0], kids[:path[0]] + kids[path[0] + 1:])
    e, ch = kids[path[0]]
    kids[path[0]] = (e, cut(ch, path[1:]))
    return (node[0], kids)

def find(node, label, path=()):
    if is_leaf(node):
        return None
    for i, (e, ch) in enumerate(node[1]):
        hit = path + (i,) if e == label else find(ch, label, path + (i,))
        if hit:
            return hit

def leaf_paths(node, path=()):
    if is_leaf(node):
        return [path]
    return [p for i, (e, ch) in enumerate(node[1]) for p in leaf_paths(ch, path + (i,))]

def unknown_slots(tree, path):
    slots = [path + p for p in leaf_paths(get(tree, path))]
    for d in range(len(path)):                # right-hand siblings of every node on the path
        parent = path[:d]
        slots += [parent + (j,) for j in range(path[d] + 1, len(get(tree, parent)[1]))]
    return slots

def prunable(tree, label, lo, hi):
    vecs = [(x, y, -x - y) for x in range(lo, hi + 1) for y in range(lo, hi + 1) if lo <= -x - y <= hi]
    random.Random(0).shuffle(vecs)            # order only affects how fast a counterexample shows up
    path = find(tree, label)
    slots = unknown_slots(tree, path)
    for fill in itertools.product(vecs, repeat=len(slots)):
        t = tree
        for s, v in zip(slots, fill):
            t = put(t, s, v)
        if maxn(t)[0] != maxn(cut(t, path))[0]:
            return "NOT prunable, e.g. unknowns = " + str(list(fill))
    return "prunable"

print("(b) zero-sum only (a wide box [-20,20] stands in for 'no bounds'):")
for e in "fil":
    print(f"   ({e})", prunable(GAME, e, -20, 20))
print("(c) zero-sum AND every utility in [-10,10]:")
for e in "fil":
    print(f"   ({e})", prunable(GAME, e, -10, 10))
```

```text
(b) zero-sum only (a wide box [-20,20] stands in for 'no bounds'):
   (f) NOT prunable, e.g. unknowns = [(3, 15, -18), (10, 5, -15)]
   (i) NOT prunable, e.g. unknowns = [(-18, 5, 13), (0, 14, -14)]
   (l) prunable
(c) zero-sum AND every utility in [-10,10]:
   (f) prunable
   (i) prunable
   (l) prunable
```

### What just happened

**Part (a).** Every node is "the child best for whoever moves here". The Right node under (d) compares 9 and 10
in the third slot and takes (−10, 0, 10). The Middle node under (a) then compares 2 (from (c)) against 0 and
keeps (8, 2, −10). On the other side, Right under (f) prefers −5 to −6, giving (−5, 10, −5). Middle under (b)
prefers 10 to 4. Left compares 8 against −5 and the root is (8, 2, −10).

**Part (b): only (l).** Here's the reasoning the brute force confirms. When we reach (l), Left already has 8
from (a). Middle, at the node under (b), already has 4 from (e). Right, under (f), already has −5 from (k).
For (l) to matter at all, Right must prefer it, so $l_3 > -5$. That forces $l_1 + l_2 < 5$. And for Middle to
pass it up, $l_2 > 4$, which forces $l_1 < 1$. That's less than 8, so Left still picks (a). If Middle doesn't
pass it up, Left sees −9 from (e). Either way, nothing changes. Two players' "already have" values gang up
through the zero-sum constraint.

Why can't (f) or (i) be pruned with zero-sum alone? The printed counterexamples show it. With no bounds, a
leaf under (f) can be (10, 5, −15), as in the first counterexample. Right prefers its −15 to the other leaf's −18,
Middle prefers 5 to 4, and Left gets 10 > 8. Without bounds, one player can be arbitrarily rich if another is
arbitrarily poor.

**Part (c): (f) and (i).** Bounds are what make *shallow* pruning work. At the Right node under (d), after
seeing (h), Right holds 9. So whatever this node returns has $r\ge 9$, and with every utility $\ge -10$ the
Middle component is at most $0 - 9 - (-10) = 1$. Middle already has 2 from (c), so it will never come here:
prune (i). Likewise at the Middle node under (b), after (e), Middle holds 4, so Left gets at most
$0 - 4 + 10 = 6 < 8$: prune all of (f). And since (l) is below (f), the instructions say not to mark it. (The
code reports (l) as prunable too, but that's the "don't mark downstream children" rule at work.)

**A note on the official explanation for (b).** It says Right "needs a value $> -4$" to pick (l). Right already
holds −5 from (k), so the exact condition is $> -5$. Run the same case analysis with −5 and the conclusion is
identical: prune (l). The answer is right; only that one number in the sentence is off by one.

### Part (d): the two-player facts, demonstrated

The last part asks which statements about ordinary alpha-beta are true. Rather than memorize, let's run
alpha-beta and minimax on a few hundred random trees and compare the value each one computes at *every*
internal node.

```python
# (d) Two-player alpha-beta vs minimax: compare the value returned at every internal node.
def mm_all(node, is_max, path, out):
    if isinstance(node, int):
        return node
    vs = [mm_all(ch, not is_max, path + (i,), out) for i, ch in enumerate(node)]
    out[path] = max(vs) if is_max else min(vs)
    return out[path]

def ab_all(node, is_max, alpha, beta, path, out, seen):
    if isinstance(node, int):
        seen.append(node)
        return node
    v = -math.inf if is_max else math.inf
    for i, ch in enumerate(node):
        w = ab_all(ch, not is_max, alpha, beta, path + (i,), out, seen)
        if is_max:
            v = max(v, w)
            if v >= beta: break                 # same convention as Chapter 7
            alpha = max(alpha, v)
        else:
            v = min(v, w)
            if v <= alpha: break
            beta = min(beta, v)
    out[path] = v
    return v

def random_tree(depth, b, rng):
    return rng.randint(0, 20) if depth == 0 else [random_tree(depth - 1, b, rng) for _ in range(b)]

rng = random.Random(0)
root_ok = left_ok = other_ok = other_n = leaves_seen = 0
TRIALS = 300
for _ in range(TRIALS):
    t = random_tree(4, 3, rng)
    exact, fast, seen = {}, {}, []
    mm_all(t, True, (), exact)
    ab_all(t, True, -math.inf, math.inf, (), fast, seen)
    leaves_seen += len(seen)
    root_ok += exact[()] == fast[()]
    left_ok += all(exact[p] == fast[p] for p in [(), (0,), (0, 0), (0, 0, 0)])
    for p in fast:
        if p.count(0) != len(p):                # not on the leftmost spine
            other_n += 1
            other_ok += exact[p] == fast[p]
print(f"root value equal to minimax:        {root_ok}/{TRIALS} trees")
print(f"whole leftmost spine equal:         {left_ok}/{TRIALS} trees")
print(f"other visited nodes equal:          {other_ok}/{other_n} = {other_ok / other_n:.0%}")
print(f"leaves looked at: {leaves_seen / TRIALS:.1f} of {3 ** 4} on average")
```

```text
root value equal to minimax:        300/300 trees
whole leftmost spine equal:         300/300 trees
other visited nodes equal:          6849/7832 = 87%
leaves looked at: 42.8 of 81 on average
```

Every root agreed, and so did every node on the leftmost spine. That's because when search goes down the
first branch, $\alpha=-\infty$ and $\beta=+\infty$ at every level, so nothing there can be cut short. Off the
spine, about one visited node in eight returned a *bound* instead of its true value ("worth at most 4").
That's all its parent needs to know, but it means you can't read off those nodes' minimax values. And it
looked at only about half the leaves, which is the whole point. So: "can reduce
computation time": true. "Loses optimality": false. "Same root value as minimax": true. "Same value on the
leftmost edge": true.

<div class="algo" markdown="1">
**Algorithm card — max$^n$ and pruning with more than two players**

1. Values: each node takes the child vector that is best in the *mover's* component.
2. Shallow pruning needs a constant sum $S$ and a lower bound $L$ on every utility. At a node of player $i$
   whose parent is player $j$: once player $i$ holds $v_i$, player $j$ can get at most
   $$S - v_i - (n-2)L.$$
   If that is $\le$ what $j$ already holds elsewhere, prune the remaining children.
3. Without a lower bound (only $\sum = S$), shallow pruning never fires. Deeper arguments that chain several
   players' "already have" values can still prune (here: (l)).
4. Two-player alpha-beta: root value always exact. Leftmost spine exact. Other nodes may hold only bounds.
</div>

### The official answer

(a) Root (8, 2, −10); Middle nodes (8, 2, −10) and (−5, 10, −5); Right nodes (8, 2, −10), (−10, 0, 10),
(−9, 4, 5), (−5, 10, −5). (b) **(l)** only. (c) **(f) and (i)**. (d) True, false, true, true. All four
match the code.

<div class="trap" markdown="1">
**If they change the numbers**

- Change the bound to $[-B, B]$: redo the "$S - v_i - (n-2)L$" arithmetic. With $L=-10$ and three players,
  the parent gets at most $10 - v_i$.
- Change the sum to a nonzero constant $S$: the same formula works with $S$ in place of 0.
- Reorder the children: pruning depends on order. If (e) and (f) were swapped, Middle would see 10 first,
  and Left's bound would be $10 - 10 = 0 < 8$, so (e) would be pruned instead.
- "Mark downstream children?" Follow the instruction literally. If the parent edge is pruned, the children
  aren't marked.
- Two-player version of (d): "alpha-beta returns the same value at *every* node" is false. Only the root and
  the leftmost spine are guaranteed.
</div>

## 18.3 Question 3 — Path Planning: Warehouse Wackiness (12 points)

**The problem.** (a) A cylindrical delivery robot with mecanum wheels (it moves in any direction without
turning), a perfect map, a flat one-storey floor, and instant start/stop. How many degrees of freedom does it
have? (b) What's the advantage of a regular grid over a PRM or RRT for this robot? Then the company buys a
Spot: a long cylinder body with a 3-joint arm plus a gripper, in a three-storey warehouse with stairs, where
its orientation changes on the stairs. (c) How many degrees of freedom now? (d) What's the advantage of a PRM
here? (e) Four true/false statements: RRT optimal? PRM optimal? "Sampling the goal more than once never helps
the PRM"? "...never helps the RRT"?

We counted DOFs for exactly this Spot in Chapter 3 (the table there prints `Spot on stairs (F24 exam) DOF = 9`),
so I won't repeat it. The short version: (a) a cylinder that can slide in any direction has an orientation
that affects neither collisions nor motion, so it has **2** DOF ($x,y$). (c) Spot needs $x,y,z$ (3), yaw and
pitch (2), and shoulder, elbow, wrist, gripper (4): **9**. If you argue roll on the stairs, 10 is accepted.

The interesting part is (e), because it's about the *personalities* of the two sampling planners. Let's
experiment in the simplest world there is: an empty unit square, start at $(0,0)$, goal at $(1,1)$. The true
shortest path is the diagonal, $\sqrt2\approx1.414$.

```python
# ---- Q3: sampling planners in an empty unit square, start (0,0), goal (1,1). ----
START, GOAL = np.array([0.0, 0.0]), np.array([1.0, 1.0])

def prm_length(n, radius, seed, goal_copies=1):
    """PRM: sample n points, connect every pair closer than radius, Dijkstra from START."""
    rng = np.random.default_rng(seed)
    pts = np.vstack([START] + [GOAL] * goal_copies + [rng.random((n, 2))])
    D = np.linalg.norm(pts[:, None] - pts[None], axis=2)
    dist = np.full(len(pts), np.inf); dist[0] = 0.0
    done = np.zeros(len(pts), bool)
    while not done.all():
        u = int(np.argmin(np.where(done, np.inf, dist)))
        if dist[u] == np.inf:
            break
        done[u] = True
        nbr = (D[u] <= radius) & ~done
        dist[nbr] = np.minimum(dist[nbr], dist[u] + D[u, nbr])
    return dist[1:1 + goal_copies].min()       # every copy sits at the goal

def rrt_run(seed, goal_bias, step=0.1, max_iters=5000):
    """RRT: grow toward random samples (or toward GOAL with prob goal_bias)."""
    rng = np.random.default_rng(seed)
    nodes, cost = [START], [0.0]
    for it in range(1, max_iters + 1):
        target = GOAL if rng.random() < goal_bias else rng.random(2)
        near = int(np.argmin(np.linalg.norm(np.array(nodes) - target, axis=1)))
        d = target - nodes[near]; L = np.linalg.norm(d)
        new = target if L <= step else nodes[near] + d * (step / L)
        nodes.append(new); cost.append(cost[near] + min(L, step))
        if np.linalg.norm(new - GOAL) <= step:  # close enough: connect straight to the goal
            return it, cost[-1] + np.linalg.norm(new - GOAL)
    return max_iters, math.inf

print("optimal length: %.3f" % math.sqrt(2))
for seed in range(3):
    one, three = prm_length(150, 0.2, seed, 1), prm_length(150, 0.2, seed, 3)
    print(f"PRM seed {seed}: length {one:.3f}   with the goal sampled 3 times: {three:.3f}")
for bias in (0.0, 0.1):
    runs = [rrt_run(s, bias) for s in range(20)]
    its = np.mean([r[0] for r in runs]); length = np.mean([r[1] for r in runs])
    print(f"RRT goal bias {bias:.1f}: {its:6.1f} iterations to reach goal, mean length {length:.3f}")
```

```text
optimal length: 1.414
PRM seed 0: length 1.485   with the goal sampled 3 times: 1.485
PRM seed 1: length 1.469   with the goal sampled 3 times: 1.469
PRM seed 2: length 1.439   with the goal sampled 3 times: 1.439
RRT goal bias 0.0:  279.9 iterations to reach goal, mean length 1.795
RRT goal bias 0.1:   54.1 iterations to reach goal, mean length 1.722
```

### What just happened

Neither planner found the 1.414 diagonal. The PRM's best path wiggles through whatever samples happened to
land near the diagonal, so it's a bit longer. The RRT's path is longer still, because each node attaches to
its nearest neighbor *at the time it was added*, and the tree never revisits that choice. So both "returns the
optimal path" statements are **false**. (RRT\* and PRM\* fix this asymptotically by rewiring, but that's not
what the question asked.)

Now the goal-sampling lines. Putting three copies of the goal in the PRM changed nothing, to the last digit.
A copy at the same point connects to exactly the same neighbors, so it adds no new route. The roadmap is a
fixed graph, and Dijkstra already finds the best path in it. **True: it never helps the PRM.** The RRT is
different. Sampling the goal 10% of the time ("goal bias") pulls the tree toward the goal and cuts the
iteration count dramatically. **False: it can help the RRT.**

And the advantages. A grid is **resolution-optimal**: search on it (Dijkstra or A\*) returns the best path
*the grid can represent*, and refining the grid makes that better and better, which is why the official answer
calls it "optimal up to the resolution". PRM and RRT have no such guarantee, as we just saw. But a grid in 9
dimensions is hopeless (Chapter 3's curse of dimensionality: even 10 values per DOF is $10^9$ cells). The PRM
**scales to high-dimensional C-spaces** and **supports multiple queries**: build the roadmap once, then answer
"from shelf A to shelf B" over and over with a graph search.

<div class="algo" markdown="1">
**Algorithm card — choosing a motion planner**

1. Count DOF: position + orientation that matters for collision or motion + joints. Velocity only if the robot
   can't stop and start instantly.
2. Low DOF (2–3): grid + A\*. Resolution-complete, resolution-optimal.
3. High DOF, many queries in the same environment: PRM (sample, connect neighbors, graph search).
   Probabilistically complete, not optimal.
4. High DOF, one query: RRT (grow a tree toward samples, optional goal bias). Probabilistically complete,
   not optimal.
5. Optimal variants: PRM\*/RRT\* are asymptotically optimal.
</div>

### The official answer

(a) 2 (3 accepted if you argue the tray's orientation matters). (b) Grids are optimal up to the resolution of
the grid; PRM and RRT have no optimality guarantees. (c) 9 (10 if you count roll). (d) Scales to
high-dimensional spaces, supports multiple queries. (e) RRT optimal: **False**. PRM optimal: **False**.
Goal-resampling never helps PRM: **True**. Never helps RRT: **False**. All consistent with the experiment.

<div class="trap" markdown="1">
**If they change the numbers**

- A *square* robot with mecanum wheels: now orientation affects collisions, so 3 DOF.
- A differential-drive (car-like) robot: still 3 DOF $(x,y,\theta)$. Nonholonomic constraints restrict
  motion, not the set of configurations.
- "Must carry a full cup of coffee without spilling": orientation of the tray matters, so add it.
- Can't stop instantly: velocities become state, which doubles the dimension.
- "RRT is complete": only *probabilistically* complete. "PRM is single-query": no, multi-query is its strength.
</div>

## 18.4 Question 4 — MDPs: Dungeon Escape (12 points)

**The problem.** A $1\times5$ corridor. Indiana starts in square 1 and the chest is in square 5. Each step he
can **move right** (succeeds with probability $p$, otherwise he stays put; reward 0 either way) or
**inspect** (always works, reward $R(d) = 4^{5-d}$ where $d$ is his distance to the chest). It's an
infinite-horizon MDP with no terminal state. Since $d = 5 - s$, the reward for inspecting in square $s$ is
simply $4^s$: 4, 16, 64, 256, 1024. (In square 5, "move right" just leaves him in place.)

(a) With $\gamma = 0.5$, for which $p$ is Policy 1 ("inspect forever from square 1") at least as good as
Policy 2 ("try to move once, then inspect forever")? (b) With $p=1$, for which $\gamma$? (c) Two iterations
of value iteration from $V_0=0$ with $\gamma=0.5$, $p=1$. (d) Two iterations of policy iteration starting from
$\pi_i$ = (move, inspect, inspect, inspect, inspect).

```python
# ---- Q4: Indiana's corridor. Inspect in square s pays 4**s (d = 5 - s). ----
SQ = [1, 2, 3, 4, 5]
RINS = {s: 4 ** s for s in SQ}

def nxt(s):
    return min(s + 1, 5)

def q_dungeon(V, s, a, g, p):
    if a == "inspect":
        return RINS[s] + g * V[s]
    return g * (p * V[nxt(s)] + (1 - p) * V[s])          # move: reward 0, maybe stay

# (a), (b): geometric series.  Policy 1 = 4/(1-g).
#           Policy 2 = g*(p*16 + (1-p)*4)/(1-g): one step of nothing, then inspect forever.
def pol1(g):    return Fr(RINS[1]) / (1 - g)
def pol2(g, p): return g * (p * RINS[2] + (1 - p) * RINS[1]) / (1 - g)
g = Fr(1, 2)
p_star = RINS[1] * (1 - g) / (g * (RINS[2] - RINS[1]))  # where pol1(g) == pol2(g, p)
print("(a) gamma=1/2: Policy 1 =", pol1(g), "; Policy 2 =", pol2(g, Fr(0)), "+", pol2(g, Fr(1)) - pol2(g, Fr(0)), "* p")
print("    Policy 1 >= Policy 2  iff  0 <= p <=", p_star, "  check at p*:", pol1(g) == pol2(g, p_star))
g_star = Fr(RINS[1], RINS[2])                           # p = 1: 4 >= 16*gamma
print("(b) p=1: Policy 1 >= Policy 2  iff  0 <= gamma <=", g_star, "  check:", pol1(g_star) == pol2(g_star, 1))

# (c) value iteration, gamma = 1/2, p = 1
V = {s: Fr(0) for s in SQ}
for k in (1, 2):
    V = {s: max(q_dungeon(V, s, a, g, 1) for a in ("move", "inspect")) for s in SQ}
    print(f"(c) V{k}:", [int(V[s]) for s in SQ])

# (d) policy iteration: exact evaluation (solve the linear system), then greedy improvement
def evaluate_dungeon(pi, g, p):
    A_, b_ = np.eye(5), np.zeros(5)
    for s in SQ:
        i = s - 1
        if pi[s] == "inspect":
            A_[i, i] -= g; b_[i] = RINS[s]
        else:
            A_[i, nxt(s) - 1] -= g * p; A_[i, i] -= g * (1 - p)
    return dict(zip(SQ, np.linalg.solve(A_, b_)))

pi = {1: "move", 2: "inspect", 3: "inspect", 4: "inspect", 5: "inspect"}
for k in (0, 1):
    Vpi = evaluate_dungeon(pi, 0.5, 1)
    pi = {s: max(("move", "inspect"), key=lambda a: q_dungeon(Vpi, s, a, 0.5, 1)) for s in SQ}
    print(f"(d) V_pi{k}:", [round(Vpi[s]) for s in SQ], "-> pi_next:", [pi[s] for s in SQ])
```

```text
(a) gamma=1/2: Policy 1 = 8 ; Policy 2 = 4 + 12 * p
    Policy 1 >= Policy 2  iff  0 <= p <= 1/3   check at p*: True
(b) p=1: Policy 1 >= Policy 2  iff  0 <= gamma <= 1/4   check: True
(c) V1: [4, 16, 64, 256, 1024]
(c) V2: [8, 32, 128, 512, 1536]
(d) V_pi0: [16, 32, 128, 512, 2048] -> pi_next: ['move', 'move', 'move', 'move', 'inspect']
(d) V_pi1: [128, 256, 512, 1024, 2048] -> pi_next: ['move', 'move', 'move', 'move', 'inspect']
```

### What just happened

**(a)** Inspecting forever in square 1 gives $4 + 2 + 1 + \tfrac12 + \dots = \frac{4}{1-0.5} = 8$. Policy 2
spends one step earning nothing. With probability $p$ it then sits in square 2 earning 16 forever, worth
$\gamma\cdot\frac{16}{1-\gamma}=16$. With probability $1-p$ it's still in square 1, worth $\gamma\cdot 8 = 4$.
So Policy 2 is $16p + 4(1-p) = 4 + 12p$, and $8 \ge 4 + 12p$ gives $p \le 1/3$.

**(b)** With $p=1$: $\frac{4}{1-\gamma}\ge\frac{16\gamma}{1-\gamma}$, and since $1-\gamma>0$ we can
multiply it away: $\gamma\le 1/4$. The $\frac{1}{1-\gamma}$ factor cancels. That's the trick that makes
these questions a one-liner.

**(c)** $V_1$ is just the best one-step reward: inspect everywhere, $4^s$. For $V_2$, compare
"inspect again" $= 4^s + \frac12 4^s$ with "move" $= \frac12 4^{s+1} = 2\cdot 4^s$. Moving wins in squares
1–4 (2 beats 1.5). In square 5 moving goes nowhere, so inspect: $1024 + 512 = 1536$.

**(d)** Evaluating $\pi_i$: squares 2–5 inspect forever, $V = 2\cdot4^s$. Square 1 moves (reward 0) into square
2, so $V(1) = \tfrac12\cdot 32 = 16$. Improving: in every square 1–4 the move looks better ($\tfrac12 \cdot 2
\cdot 4^{s+1} = 4^{s+1}$ versus $4^s + 4^s$), so $\pi_{i+1}$ = (right, right, right, right, inspect). Evaluating
that: $V(5)=2048$, and each step back halves it: 1024, 512, 256, 128. Improving again changes nothing, so
policy iteration has converged.

<div class="algo" markdown="1">
**Algorithm card — "for what values of $p$ / $\gamma$" questions**

1. Write each policy's value as a geometric series: a constant reward $r$ forever from now is
   $\frac{r}{1-\gamma}$; starting one step from now is $\frac{\gamma r}{1-\gamma}$.
2. A random outcome splits into branches weighted by probabilities: $p\cdot(\text{success value})
   + (1-p)\cdot(\text{fail value})$.
3. Set up the inequality and cancel common positive factors like $\frac{1}{1-\gamma}$.

Value iteration: $V_{k+1}(s)=\max_a\sum_{s'}T(s,a,s')\,[R(s,a,s')+\gamma V_k(s')]$, synchronous.

Policy iteration: evaluate $V^{\pi}$ exactly (solve the linear system), improve
$\pi'(s)=\arg\max_a\sum_{s'}T\,[R+\gamma V^\pi(s')]$, stop when $\pi'=\pi$.
</div>

### The official answer

(a) $0\le p\le \frac13$. (b) $0\le\gamma\le\frac14$. (c) $V_1 = 4, 4^2, 4^3, 4^4, 4^5$;
$V_2 = 2^{-1}4^2, 2^{-1}4^3, 2^{-1}4^4, 2^{-1}4^5, 4^5+2^{-1}4^5$, which is 8, 32, 128, 512, 1536. (d)
$V^{\pi_i} = 4^2, 2\cdot4^2, 2\cdot4^3, 2\cdot4^4, 2\cdot4^5$; $\pi_{i+1}$ = right ×4, inspect;
$V^{\pi_{i+1}} = 2^{-3}4^5, 2^{-2}4^5, 2^{-1}4^5, 4^5, 2\cdot4^5$; $\pi_{i+2} = \pi_{i+1}$. Every number
matches the code.

<div class="trap" markdown="1">
**If they change the numbers**

- Different $\gamma$ in (a): $p^* = \frac{R_1(1-\gamma)}{\gamma(R_2-R_1)}$. For $\gamma = 0.9$ that's
  $\frac{4\cdot0.1}{0.9\cdot12}\approx0.037$: a patient agent moves even when moving almost always fails.
- General $p$ in (b): $R_1 \ge \gamma(pR_2+(1-p)R_1)$.
- Move reward $-c$ instead of 0: subtract $c$ from Policy 2's first step (not discounted).
- A terminal chest state: values stop growing there. No more $\frac{1}{1-\gamma}$ at the end.
- "Run VI with $p<1$": the move Q-value becomes $\gamma(pV(s+1)+(1-p)V(s))$. Don't forget the stay branch.
</div>

## 18.5 Question 5 — Reinforcement Learning: Space Exploration (10 points)

**The problem.** Planets Earth, Beta, Gamma, Delta, Zeno. Wormholes: Earth →Right→ Beta, Beta →Right→ Delta,
Beta →Down→ Gamma, Delta →Down→ Zeno, Gamma →Right→ Zeno. Wormholes sometimes misfire. Eight observed samples
$(s, a, s', r)$: (Earth, Right, Beta, 10), (Beta, Right, Delta, 15), (Beta, Right, Gamma, −20),
(Beta, Down, Gamma, −5), (Beta, Down, Delta, 10), (Beta, Down, Gamma, −5), (Delta, Down, Zeno, 50),
(Beta, Down, Gamma, −5).

(a) Model-based RL: compute $\hat T$ and $\hat R$ for every triple. (b) TD update of $V^\pi(\text{Beta})$ from
the sample (Beta, Right, Gamma, −20), with $V$ = (Earth 0, Beta 20, Gamma −10, Delta 30, Zeno 50),
$\alpha = 0.5$, $\gamma=0.9$. (c) True/false statements about TD and Q-learning. (d) Which exploration
functions favor less-visited $(s,a)$ pairs?

```python
# ---- Q5: model-based estimates, a TD update, and exploration bonuses ----
DATA = [("Earth", "Right", "Beta", 10), ("Beta", "Right", "Delta", 15), ("Beta", "Right", "Gamma", -20),
        ("Beta", "Down", "Gamma", -5), ("Beta", "Down", "Delta", 10), ("Beta", "Down", "Gamma", -5),
        ("Delta", "Down", "Zeno", 50), ("Beta", "Down", "Gamma", -5)]
n_sa = Counter((s, a) for s, a, s2, r in DATA)
n_sas = Counter((s, a, s2) for s, a, s2, r in DATA)
r_sum = Counter()
for s, a, s2, r in DATA:
    r_sum[(s, a, s2)] += r
T_hat = {k: Fr(n, n_sa[k[:2]]) for k, n in n_sas.items()}
R_hat = {k: Fr(r_sum[k], n) for k, n in n_sas.items()}
for k in n_sas:
    print(f"(a) {str(k):28s} T_hat = {str(T_hat[k]):4s}  R_hat = {R_hat[k]}")

Vtd = {"Earth": 0, "Beta": 20, "Gamma": -10, "Delta": 30, "Zeno": 50}
alpha, gam = 0.5, 0.9
target = -20 + gam * Vtd["Gamma"]
Vtd["Beta"] += alpha * (target - Vtd["Beta"])
print(f"(b) TD target = {target:.1f};  new V(Beta) = {Vtd['Beta']:.1f}")

k_, eps = 1.0, 1e-6
bonuses = {"k*Q*N":        lambda Q, N: k_ * Q * N,
           "Q + k/(N+eps)": lambda Q, N: Q + k_ / (N + eps),
           "Q + k*N":      lambda Q, N: Q + k_ * N,
           "Q + k*e^-N":   lambda Q, N: Q + k_ * math.exp(-N)}
for name, f in bonuses.items():   # two actions with equal Q = 1; one tried once, one tried 10 times
    pick = "rarely-tried" if f(1.0, 1) > f(1.0, 10) else "often-tried"
    print(f"(d) f = {name:14s} prefers the {pick} action")
```

```text
(a) ('Earth', 'Right', 'Beta')   T_hat = 1     R_hat = 10
(a) ('Beta', 'Right', 'Delta')   T_hat = 1/2   R_hat = 15
(a) ('Beta', 'Right', 'Gamma')   T_hat = 1/2   R_hat = -20
(a) ('Beta', 'Down', 'Gamma')    T_hat = 3/4   R_hat = -5
(a) ('Beta', 'Down', 'Delta')    T_hat = 1/4   R_hat = 10
(a) ('Delta', 'Down', 'Zeno')    T_hat = 1     R_hat = 50
(b) TD target = -29.0;  new V(Beta) = -4.5
(d) f = k*Q*N          prefers the often-tried action
(d) f = Q + k/(N+eps)  prefers the rarely-tried action
(d) f = Q + k*N        prefers the often-tried action
(d) f = Q + k*e^-N     prefers the rarely-tried action
```

### What just happened

**(a)** Model-based learning is nothing but counting. Of the two times we tried Right in Beta, one went to
Delta and one to Gamma: $\hat T = 1/2$ each. Of the four times we tried Down in Beta, three went to Gamma:
$\hat T=3/4$, and one went to Delta: $1/4$. $\hat R$ is the average reward observed for that exact triple.

**(b)** The TD target is "what this one sample says $V(\text{Beta})$ should be": $-20 + 0.9\cdot(-10) =
-29$. The current estimate is 20, so the error is $-49$, and with $\alpha=0.5$ we move halfway:
$20 - 24.5 = -4.5$.

**(d)** An exploration function is optimism with an expiration date: a bonus that is big when $N(s,a)$ is
small and fades as you try the action more. $k/(N+\epsilon)$ and $k e^{-N}$ both do that. $k\cdot N$ rewards
actions you've *already* tried a lot, which is the opposite. And $k\cdot Q\cdot N$ multiplies instead of
adding, so it grows with visits and even flips sign when $Q$ is negative.

Part (c) has four statements, and two of them are worth running as experiments rather than taking on faith.

```python
# (c1) "TD often converges faster than direct evaluation."  Classic 5-state random walk:
# start in the middle, step left/right with prob 1/2, reward 1 only for exiting on the right.
TRUE_V = np.array([1, 2, 3, 4, 5]) / 6

def walk_episode(rng):
    s, ep = 2, []
    while True:
        s2 = s + rng.choice((-1, 1))
        ep.append((s, 1 if s2 == 5 else 0, s2))
        if s2 in (-1, 5):
            return ep
        s = s2

def errors(n_eps, seed, alpha_td):
    rng = random.Random(seed)
    eps_ = [walk_episode(rng) for _ in range(n_eps)]
    tot, cnt = np.zeros(5), np.zeros(5)            # direct evaluation: average observed returns
    for ep in eps_:
        G = 0
        for s, r, s2 in reversed(ep):
            G += r; tot[s] += G; cnt[s] += 1
    direct = np.where(cnt > 0, tot / np.maximum(cnt, 1), 0.5)
    V = np.full(5, 0.5)                            # TD(0), same episodes
    for ep in eps_:
        for s, r, s2 in ep:
            V[s] += alpha_td * (r + (0 if s2 in (-1, 5) else V[s2]) - V[s])
    rms = lambda est: np.sqrt(np.mean((est - TRUE_V) ** 2))
    return rms(direct), rms(V)

for n in (5, 10, 20, 50):
    e = np.mean([errors(n, seed, 0.1) for seed in range(300)], axis=0)
    print(f"(c1) {n:2d} episodes: RMS error  direct = {e[0]:.3f}   TD(alpha=0.1) = {e[1]:.3f}")

# (c2) "Q-learning can learn the optimal policy from data containing sub-optimal actions" (off-policy).
# Use the estimated model from (a), treat Gamma and Zeno as terminal (no data leaves Gamma),
# behave UNIFORMLY AT RANDOM, and learn Q.
ACTS = {"Earth": ["Right"], "Beta": ["Right", "Down"], "Delta": ["Down"]}
def sample_next(s, a, rng):
    outs = [(k[2], T_hat[k]) for k in T_hat if k[:2] == (s, a)]
    s2 = rng.choices([o for o, _ in outs], weights=[float(w) for _, w in outs])[0]
    return s2, float(R_hat[(s, a, s2)])

rng = random.Random(0)
Q = {(s, a): 0.0 for s in ACTS for a in ACTS[s]}
N_sa = Counter()
for episode in range(3000):
    s = "Earth"
    while s in ACTS:
        a = rng.choice(ACTS[s])                        # random behavior: half the time 'Down' in Beta
        s2, r = sample_next(s, a, rng)
        best_next = max((Q[(s2, b)] for b in ACTS.get(s2, [])), default=0.0)
        N_sa[(s, a)] += 1                              # alpha = 1/N(s,a): a running average
        Q[(s, a)] += (r + 0.9 * best_next - Q[(s, a)]) / N_sa[(s, a)]
        s = s2
print("(c2) learned Q(Beta,Right) = %.1f, Q(Beta,Down) = %.1f  (exact: 20.0, 10.0)"
      % (Q[("Beta", "Right")], Q[("Beta", "Down")]))
```

```text
(c1)  5 episodes: RMS error  direct = 0.229   TD(alpha=0.1) = 0.174
(c1) 10 episodes: RMS error  direct = 0.168   TD(alpha=0.1) = 0.127
(c1) 20 episodes: RMS error  direct = 0.120   TD(alpha=0.1) = 0.070
(c1) 50 episodes: RMS error  direct = 0.080   TD(alpha=0.1) = 0.048
(c2) learned Q(Beta,Right) = 19.9, Q(Beta,Down) = 11.1  (exact: 20.0, 10.0)
```

The first experiment shows TD reaching a given accuracy with fewer episodes. Direct evaluation treats each
state's return as a separate coin to average, while TD lets every state borrow its neighbors' estimates
through the Bellman equation. That's why the word in the statement is "often": with very few episodes or a
badly chosen $\alpha$, direct evaluation can win (try $\alpha=0.05$ at 10 episodes). The second experiment
behaves completely at random, so it takes the worse action half the time in Beta. It still learns (up to sampling noise) the
right Q-values and the right ranking ($Q(\text{Beta},\text{Right}) = 0.5(15+0.9\cdot50)+0.5(-20) = 20$ and
$Q(\text{Beta},\text{Down}) = 0.75(-5)+0.25(10+45) = 10$), because its update uses $\max_{a'}Q(s',a')$, not the
action actually taken next. That's what **off-policy** means. "TD computes an optimal policy directly" is
false: TD *evaluates* a fixed policy's $V^\pi$, and you can't even act greedily on $V$ without a model.

<div class="algo" markdown="1">
**Algorithm card — the RL toolbox**

1. Model-based: $\hat T(s,a,s')=\frac{N(s,a,s')}{N(s,a)}$, $\hat R(s,a,s')$ = mean observed reward. Then solve
   the MDP $(\hat T,\hat R)$.
2. Direct evaluation: $V^\pi(s)$ = average of observed returns from $s$.
3. TD(0): $V(s)\leftarrow V(s)+\alpha\,[r+\gamma V(s')-V(s)]$. Evaluates $\pi$; on-policy.
4. Q-learning: $Q(s,a)\leftarrow Q(s,a)+\alpha\,[r+\gamma\max_{a'}Q(s',a')-Q(s,a)]$. Off-policy; learns
   $Q^*$ from any behavior that keeps exploring.
5. Exploration function: $f(u,n)=u+\frac{k}{n}$ (or any bonus that *decreases* in $n$), used inside the max.
</div>

### The official answer

(a) $\hat T$ = 1.0, 0.5, 0.5, 0.75, 0.25, 1.0 and $\hat R$ = 10, 15, −20, −5, 10, 50 (in the order listed).
(b) Target −29; $V(\text{Beta}) = -4.5$. (c) True, true, false, true. (d) $Q + \frac{k}{N+\epsilon}$ and
$Q+k e^{-N}$. All match.

<div class="trap" markdown="1">
**If they change the numbers**

- Different rewards for the *same* triple (say −5 and −7 for Beta–Down–Gamma): $\hat R$ is their average.
- A TD update from a sample that lands in a terminal state: the target is just $r$.
- Q-learning instead of TD for (b): the target is $r+\gamma\max_{a'}Q(s',a')$, which needs Q-values for $s'$.
- "$\alpha=1$": the new value *is* the target. "$\alpha=0$": nothing changes.
- An exploration function like $Q - k/N$ (minus sign): it punishes rare actions, so it's wrong.
</div>

## 18.6 Question 6 — Bayes Nets (8 points)

**The problem.** (a) $X_1$ is binary with parents $X_2$ (3 values) and $X_3$ (2 values). How many parameters
does $P(X_1\mid X_2,X_3)$ need? Then a 5-node binary net with edges $A\to B$, $A\to C$, $A\to D$, $B\to C$,
$D\to C$, $E\to D$. (b) Markov blanket of $B$. (c) Markov blanket of $E$. (d) Given
$P(D{=}T\mid A,E)$ = 1, 1, 0, 0 for $(A,E)$ = TT, TF, FT, FF, priors $P(A{=}T)=0.5$ and $P(E{=}T)=0.8$, find
$P(E\mid A{=}T)$.

```python
# ---- Q6: CPT size, Markov blankets, and a posterior by enumeration ----
print("(a) CPT entries:", 3 * 2 * 2, " independent ones:", 3 * 2 * (2 - 1))

EDGES = [("A", "B"), ("A", "C"), ("A", "D"), ("B", "C"), ("D", "C"), ("E", "D")]
def markov_blanket(x):
    parents = {u for u, v in EDGES if v == x}
    children = {v for u, v in EDGES if u == x}
    coparents = {u for u, v in EDGES if v in children and u != x}
    return sorted(parents | children | coparents)
print("(b) MB(B) =", markov_blanket("B"), "  (c) MB(E) =", markov_blanket("E"))

def posterior_E(pD, evidence, seed):
    """P(E=T | evidence) by full enumeration. B's and C's CPTs aren't given, so we draw random ones."""
    rng = np.random.default_rng(seed)
    pB = rng.random(2)                       # P(B=T | A)
    pC = rng.random((2, 2, 2))               # P(C=T | A, B, D)
    num = den = 0.0
    for a, b, c, d, e in itertools.product([1, 0], repeat=5):
        w = {"A": a, "B": b, "C": c, "D": d, "E": e}
        if any(w[k] != v for k, v in evidence.items()):
            continue
        p = (0.5) * (0.8 if e else 0.2)
        p *= pB[a] if b else 1 - pB[a]
        p *= pD[(a, e)] if d else 1 - pD[(a, e)]
        p *= pC[a, b, d] if c else 1 - pC[a, b, d]
        den += p; num += p * e
    return num / den

exam_D = {(1, 1): 1.0, (1, 0): 1.0, (0, 1): 0.0, (0, 0): 0.0}
soft_D = {(1, 1): 0.9, (1, 0): 0.3, (0, 1): 0.6, (0, 0): 0.1}
for label, pD in (("exam CPT for D", exam_D), ("a different CPT for D", soft_D)):
    row = [posterior_E(pD, ev, seed) for ev in ({"A": 1}, {"A": 1, "D": 1}, {"A": 1, "C": 1}) for seed in (1, 2)]
    print(f"(d) {label:22s} P(E=T|A=T) = {row[0]:.3f} {row[1]:.3f}   "
          f"...,D=T: {row[2]:.3f} {row[3]:.3f}   ...,C=T: {row[4]:.3f} {row[5]:.3f}")
```

```text
(a) CPT entries: 12  independent ones: 6
(b) MB(B) = ['A', 'C', 'D']   (c) MB(E) = ['A', 'D']
(d) exam CPT for D         P(E=T|A=T) = 0.800 0.800   ...,D=T: 0.800 0.800   ...,C=T: 0.800 0.800
(d) a different CPT for D  P(E=T|A=T) = 0.800 0.800   ...,D=T: 0.923 0.923   ...,C=T: 0.490 0.809
```

### What just happened

**(a)** One probability for each combination of the child's value and the parents' values: $3\times2\times2=12$
numbers. Each row sums to one, so only $3\times2\times1 = 6$ are free. The key accepts either answer.

**(b), (c)** The Markov blanket is "parents, children, and the children's other parents". $B$: parent $A$,
child $C$, and $C$'s other parents $A, D$, giving $\{A, C, D\}$. $E$: no parents, child $D$, and $D$'s other
parent $A$, giving $\{A, D\}$. Notice that $C$ is *not* in $E$'s blanket even though it's downstream: it's a
grandchild.

**(d)** The answer is the prior, 0.8, and the experiment shows *why* more clearly than the answer key does.
Look at the second row: with a completely different, non-deterministic CPT for $D$, $P(E{=}T\mid A{=}T)$ is
*still* 0.800. That's because $A \to D \leftarrow E$ is a v-structure, and with neither $D$ nor its descendant
$C$ observed, $A$ and $E$ are d-separated. They're independent, whatever the CPTs say. The official explanation
("given $A=T$, $D$ must be true, so the posterior is the prior") is a correct observation, but it's the deeper
reason for something stronger. Look at the other columns. With the exam's deterministic CPT, even *observing*
$D$ or $C$ tells us nothing about $E$, because given $A=T$, $D$ is true regardless of $E$. With the soft CPT,
observing $D$ or $C$ opens the v-structure ("explaining away") and the posterior moves.

<div class="algo" markdown="1">
**Algorithm card — Bayes net bookkeeping**

1. CPT size for $X$ with parents $Y_1..Y_k$: $|X|\prod_i|Y_i|$ entries, $(|X|-1)\prod_i|Y_i|$ free.
2. Markov blanket: parents $\cup$ children $\cup$ children's other parents.
3. Before enumerating, check d-separation. A v-structure $A\to D\leftarrow E$ blocks the path unless $D$ or a
   descendant of $D$ is observed.
4. Enumeration: $P(Q\mid e)\propto\sum_{\text{hidden}}\prod_i P(x_i\mid\text{parents}(x_i))$, then normalize.
</div>

### The official answer

(a) 12 (or 6). (b) $\{A, C, D\}$. (c) $\{A, D\}$. (d) $P(E) = [0.8, 0.2]$. All match.

<div class="trap" markdown="1">
**If they change the numbers**

- Observe $D$ (or $C$) with a non-deterministic CPT: now you must enumerate. $E$ and $A$ become dependent.
- Ask for $P(A\mid E{=}T)$: by the same d-separation, it's the prior $P(A)$.
- A child with $k$ values: multiply by $k$ (entries) or $k-1$ (free parameters).
- Markov blanket of $C$: its parents $A, B, D$ (no children, so no co-parents).
- Markov blanket of $A$: children $B, C, D$, plus co-parents $B$ (of $C$), $D$ (of $C$), $E$ (of $D$), giving
  $\{B, C, D, E\}$.
</div>

## 18.7 Question 7 — Logical Inference: Nick, Athens, and Taylor Swift (17 points)

**The problem.** (a) Translate "If Nick has been to Nashville, he has seen Taylor Swift" and "If and only if Nick
has been to Nashville or to Athens, he has seen the Parthenon" into propositional logic with $BA, BN, STS, SP$.
(b) Convert to CNF. Then, with clauses (1) $\neg BN\vee STS$, (2) $\neg SP\vee BN\vee BA$, (3) $\neg BA$,
(4) $SP$: (c) which fifth clause do we add to test whether Nick saw Taylor Swift? (d)–(g) Which clauses are
known true or false after the partial assignments $\{BA{=}T\}$ and $\{BA{=}F, BN{=}T, SP{=}T, STS{=}T\}$?
(h) Did he see her? (i) Does $\neg Q\wedge R\wedge S\wedge W$ entail $\neg Q$, or the reverse? (j) How do
you test $a\models b$ with a SAT solver?

Chapter 4 already runs DPLL on exactly these five clauses and watches it prove unsatisfiability, so go back
there for the full search trace. Here I'll check the pieces Chapter 4 didn't: the translation, the CNF, the
clause-status questions, and the two entailment facts.

```python
# ---- Q7: logic by brute force over all worlds ----
SYMS = ["BA", "BN", "SP", "STS"]
def all_worlds(syms):
    for bits in itertools.product([True, False], repeat=len(syms)):
        yield dict(zip(syms, bits))

def lit_true(l, w):
    return (not w[l[1:]]) if l.startswith("-") else w[l]
def cnf_true(clauses, w):
    return all(any(lit_true(l, w) for l in c) for c in clauses)

english = lambda w: ((not w["BN"]) or w["STS"]) and ((w["BN"] or w["BA"]) == w["SP"])
CNF = [["-BN", "STS"], ["-BN", "SP"], ["-BA", "SP"], ["-SP", "BN", "BA"]]
print("(b) CNF has exactly the same models as the English:",
      all(english(w) == cnf_true(CNF, w) for w in all_worlds(SYMS)))

KB5 = [["-BN", "STS"], ["-SP", "BN", "BA"], ["-BA"], ["SP"], ["-STS"]]   # clause 5 = NOT query
def clause_status(c, partial):
    if any(l.lstrip("-") in partial and lit_true(l, partial) for l in c):
        return True
    if all(l.lstrip("-") in partial for l in c):
        return False                           # every literal assigned, none true
    return None

for partial in ({"BA": True}, {"BA": False, "BN": True, "SP": True, "STS": True}):
    st = [clause_status(c, partial) for c in KB5]
    print(f"(d-g) {partial}: true = {[i + 1 for i, v in enumerate(st) if v is True]},",
          f"false = {[i + 1 for i, v in enumerate(st) if v is False]}")
print("(h) clauses 1-4 + NOT STS satisfiable?", any(cnf_true(KB5, w) for w in all_worlds(SYMS)))

def entails(a, b, syms):                       # a |= b  iff  a AND NOT b has no model
    return not any(a(w) and not b(w) for w in all_worlds(syms))
qa = lambda w: (not w["Q"]) and w["R"] and w["S"] and w["W"]
qb = lambda w: not w["Q"]
print("(i) a |= b:", entails(qa, qb, "QRSW"), "  b |= a:", entails(qb, qa, "QRSW"))
```

```text
(b) CNF has exactly the same models as the English: True
(d-g) {'BA': True}: true = [2], false = [3]
(d-g) {'BA': False, 'BN': True, 'SP': True, 'STS': True}: true = [1, 2, 3, 4], false = [5]
(h) clauses 1-4 + NOT STS satisfiable? False
(i) a |= b: True   b |= a: False
```

### What just happened

**(a), (b)** The translation: $BN\Rightarrow STS$ and $(BN\vee BA)\Leftrightarrow SP$. To get CNF, turn
$\Rightarrow$ into $\neg BN\vee STS$. Split $\Leftrightarrow$ into two implications:
$(BN\vee BA)\Rightarrow SP$ becomes $\neg(BN\vee BA)\vee SP$, which by De Morgan is
$(\neg BN\vee SP)\wedge(\neg BA\vee SP)$. And $SP\Rightarrow(BN\vee BA)$ becomes $\neg SP\vee BN\vee BA$. That
gives four clauses. The code checks all 16 worlds and confirms the CNF means exactly what the English means.

**(c)** To prove a query, add its *negation* and show the result is unsatisfiable. So clause 5 is
$\neg STS$.

**(d)–(g)** A clause is true as soon as one literal is true. It's false only when every literal is assigned
and false. Setting $BA=T$ makes clause 2 true (it contains $BA$) and clause 3 false (it's exactly
$\neg BA$). Clauses 1, 4, 5 don't mention $BA$, so they're unknown. The longer assignment makes 1–4 true and
5 false.

**(h)** No world satisfies all five clauses. Clauses 1–4 together with $\neg STS$ are a contradiction, so the
KB entails $STS$. Yes, he saw her. (Chapter 4 shows unit propagation forcing $BA=F$, then $BN=T$, then
$STS=T$, which clashes with clause 5.)

**(i), (j)** $\neg Q\wedge R\wedge S\wedge W$ is *more specific*, so it entails $\neg Q$, but not the
reverse. The SAT recipe is the one `entails` uses: $a\models b$ iff $a\wedge\neg b$ is unsatisfiable.

<div class="algo" markdown="1">
**Algorithm card — CNF and entailment**

1. Eliminate $\Leftrightarrow$: $\alpha\Leftrightarrow\beta \equiv (\alpha\Rightarrow\beta)\wedge(\beta\Rightarrow\alpha)$.
2. Eliminate $\Rightarrow$: $\alpha\Rightarrow\beta\equiv\neg\alpha\vee\beta$.
3. Push $\neg$ inward (De Morgan), then distribute $\vee$ over $\wedge$.
4. $KB\models q$ iff $KB\wedge\neg q$ is unsatisfiable. Add $\neg q$ as a clause and run DPLL.
5. Under a partial assignment, a clause is true if any literal is true, false if all are false, otherwise unknown.
</div>

### The official answer

(a) $BN\Rightarrow STS$; $(BN\vee BA)\Leftrightarrow SP$. (b) $\neg BN\vee STS$, $\neg BN\vee SP$,
$\neg BA\vee SP$, $\neg SP\vee BN\vee BA$. (c) $\neg STS$. (d) 2. (e) 3. (f) 1, 2, 3, 4. (g) 5. (h) Yes,
because clauses 1–4 plus $\neg STS$ are unsatisfiable. (i) $a\models b$. (j) Check that $a\wedge\neg b$ is
unsatisfiable. All match.

<div class="trap" markdown="1">
**If they change the numbers**

- "Only if" instead of "if and only if": $SP\Rightarrow(BN\vee BA)$ alone, which is one clause.
- Query $\neg STS$ ("did he *not* see her?"): add $STS$ as the fifth clause. Then the clauses are
  satisfiable, so the answer is "not entailed".
- Asked which clauses are true after $BN=T$ alone: 2 (contains $BN$). Clause 1 is still unknown, since
  $\neg BN$ is false but $STS$ is unassigned.
- "$a\Rightarrow\neg b$ valid" tests whether $a\models\neg b$, not $a\models b$. "$a\wedge b$ unsat" tests
  whether $a\models\neg b$. Both are wrong options for testing $a\models b$.
- Empty-clause trap: in DPLL a clause is false only when *every* literal is assigned false.
</div>

## 18.8 Question 8 — Classical Planning: Towers of Hanoi (14 points)

**The problem.** PDDL Hanoi with predicates `(clear ?x)`, `(on ?x ?y)`, `(smaller ?x ?y)` (every disc is
smaller than every peg). The single operator is `move(?disc ?from ?to)` with preconditions
`(smaller ?disc ?to) (on ?disc ?from) (clear ?disc) (clear ?to)`. (a) Write the effects. (b) Start with d3 on
peg1, d2 on d3, d1 on d2 (pegs 2 and 3 clear). At what RPG depth do all goal fluents
`(on d3 peg3) (on d2 d3) (on d1 d2)` first appear? (c) If you drop one precondition and use the length of the
optimal plan in that easier problem as a heuristic, is it admissible? Do it for `(smaller ?disc ?to)` and for
`(clear ?disc)`. (d) Which gives smaller values?

Chapter 6 builds this exact relaxed planning graph level by level and gets depth 3, so see that chapter for the
layer-by-layer picture. What's new here is (c) and (d), and the best way to answer them is to actually *solve*
the relaxed problems.

```python
# ---- Q8: Hanoi in STRIPS. Facts are tuples like ("on", "d1", "d2"). ----
DISCS, PEGS = ["d1", "d2", "d3"], ["peg1", "peg2", "peg3"]
SMALLER = {("smaller", a, b) for i, a in enumerate(DISCS) for b in DISCS[i + 1:] + PEGS}

def hanoi_ops(drop=None):
    ops = []
    for disc in DISCS:
        for frm in DISCS + PEGS:
            for to in DISCS + PEGS:
                if len({disc, frm, to}) < 3:
                    continue
                pre = {("smaller", disc, to), ("on", disc, frm), ("clear", disc), ("clear", to)}
                if drop == "smaller": pre.discard(("smaller", disc, to))
                if drop == "clear":   pre.discard(("clear", disc))
                add = {("clear", frm), ("on", disc, to)}                 # (a) the effects
                delete = {("on", disc, frm), ("clear", to)}
                ops.append((f"move({disc},{frm},{to})", frozenset(pre), frozenset(add), frozenset(delete)))
    return ops

H_INIT = frozenset({("on", "d3", "peg1"), ("on", "d2", "d3"), ("on", "d1", "d2"),
                    ("clear", "d1"), ("clear", "peg2"), ("clear", "peg3")} | SMALLER)
H_GOAL = {("on", "d3", "peg3"), ("on", "d2", "d3"), ("on", "d1", "d2")}

def bfs_plan(start, ops):
    parent, q = {start: None}, deque([start])
    while q:
        s = q.popleft()
        if H_GOAL <= s:
            plan = []
            while parent[s]:
                s, name = parent[s]; plan.append(name)
            return plan[::-1]
        for name, pre, add, delete in ops:
            if pre <= s:
                s2 = (s - delete) | add
                if s2 not in parent:
                    parent[s2] = (s, name); q.append(s2)

def rpg_depth(start, ops):
    facts, depth = set(start), 0
    while not H_GOAL <= facts:
        facts |= set().union(*(add for _, pre, add, _ in ops if pre <= facts))   # no deletes
        depth += 1
    return depth

print("(b) RPG depth:", rpg_depth(H_INIT, hanoi_ops()))
for drop in (None, "smaller", "clear"):
    plan = bfs_plan(H_INIT, hanoi_ops(drop))
    print(f"(c) drop {str(drop):8s}: optimal length {len(plan)}" + ("  " + " ".join(plan) if len(plan) < 7 else ""))

# admissibility, checked everywhere: h(s) <= h*(s) for every legal state reachable from H_INIT
reach, q, ops_full = {H_INIT}, deque([H_INIT]), hanoi_ops()
while q:
    s = q.popleft()
    for _, pre, add, delete in ops_full:
        if pre <= s and (s2 := (s - delete) | add) not in reach:
            reach.add(s2); q.append(s2)
ok = {d: all(len(bfs_plan(s, hanoi_ops(d))) <= len(bfs_plan(s, ops_full)) for s in reach)
      for d in ("smaller", "clear")}
print(f"    checked {len(reach)} states; admissible everywhere: {ok}")
```

```text
(b) RPG depth: 3
(c) drop None    : optimal length 7
(c) drop smaller : optimal length 5  move(d1,d2,peg2) move(d2,d3,d1) move(d3,peg1,peg3) move(d2,d1,d3) move(d1,peg2,d2)
(c) drop clear   : optimal length 1  move(d3,peg1,peg3)
    checked 27 states; admissible everywhere: {'smaller': True, 'clear': True}
```

### What just happened

**(a)** Moving the disc means it's now on `?to`, no longer on `?from`, the thing it left (`?from`) is now
clear, and `?to` is no longer clear. That's two adds and two deletes. Notice we never touch `(clear ?disc)`:
the disc stays clear because it's on top.

**(b)** The goal fluents `(on d2 d3)` and `(on d1 d2)` are true at level 0 and, since the RPG never deletes,
they stay true. We only need `(on d3 peg3)`, which needs `(clear d3)`, which needs d2 moved, which needs d1
moved. Level 1 moves d1 to peg2, level 2 moves d2 to peg2 (`(clear peg2)` is never deleted in the relaxed
graph), level 3 moves d3 to peg3. Depth **3**. The real puzzle takes 7 moves.

**(c)** Dropping a precondition makes every real plan still legal, and maybe adds shortcuts. So the optimal
relaxed length can only be shorter or equal: **admissible**, both times. The code checks this in all 27 legal
Hanoi states, not just the start.

**(d)** Look at the plans. Dropping `smaller` still forces you to dig d3 out from under the others (5 moves).
Dropping `(clear ?disc)` lets you yank d3 out from under the stack in **one** move, and `(on d2 d3)` and
`(on d1 d2)` are already true. Officially: dropping `(clear ?disc)` lets you move discs in any order, so $n$
discs never need more than $n$ moves. That's the weaker (smaller) heuristic.

<div class="algo" markdown="1">
**Algorithm card — relaxations as heuristics**

1. Any relaxation that keeps every real plan legal (drop preconditions, drop delete lists) has optimal cost
   $\le h^*$, so it's **admissible**.
2. The RPG (delete relaxation): $F_{i+1}=F_i\cup\bigcup_{a:\,\mathrm{pre}(a)\subseteq F_i}\mathrm{add}(a)$.
   Depth = first $i$ with $G\subseteq F_i$. $h_{\max}$-style level counts are admissible.
3. The more you drop, the smaller (weaker) the heuristic. Fewer nodes are pruned, but it's still admissible.
4. Effects for a move: add (new location, old support becomes clear), delete (old location, new support is
   no longer clear).
</div>

### The official answer

(a) `(and (clear ?from) (on ?disc ?to) (not (on ?disc ?from)) (not (clear ?to)))`. (b) Level **3** (move d1
peg1 peg2, move d2 peg1 peg2, move d3 peg1 peg3). (c) Both **admissible** (strict relaxations).
(d) **Dropping `(clear ?disc)`** gives smaller values. All match. (A small note on (b): the key writes the
level-2 action as `move(d2 peg1 peg2)`, but d2's `from` is d3, not peg1. The correct grounding is
`move(d2, d3, peg2)`. It doesn't change the depth.)

<div class="trap" markdown="1">
**If they change the numbers**

- $n$ discs, same goal: RPG depth is still $n$ (unstack $n-1$ discs one per level, then move the bottom one).
  The true length is $2^n-1$.
- Goal "everything on peg3, in order" from a scrambled start: goal fluents that already hold count as level 0.
- Drop `(clear ?to)`: also admissible (any relaxation is). It lets you stack onto a covered disc.
- Drop a *delete* effect instead of a precondition: also a relaxation. Dropping *all* deletes gives $h^+$.
- "Is the RPG depth admissible?" The level at which the goal first appears ($h_{\max}$-style) is. The
  FF relaxed-plan *length* is not guaranteed to be.
</div>

## 18.9 Question 9 — Naive Bayes and Perceptron (12 points)

**The problem.** Six training signals with binary features Light, Sound, Motion and a label:
(1,1,0) D, (1,0,1) D, (1,0,0) D, (0,1,0) D, (0,0,0) S, (0,1,1) S (D = Dangerous, S = Safe).
(a) Priors. (b) Under Naive Bayes, compute $P(L{=}1\mid D)$, $P(L{=}0\mid S)$, $P(M{=}1\mid D, S{=}0)$, and
$P(S{=}1, M{=}0\mid \text{Safe})$. (c) How to pick the Laplace $k$. (d) Classify $(1,1,1)$ with $k=1$.
Then a perceptron with bias on numeric features: (7,3) +1, (0,2) −1, (5,5) +1, (1,1) −1. (e) Will it classify
every *incoming* signal correctly once it converges? (f) Three updates from $w=[0,0,-1]$ (bias last).
(g) Classify $(2,1)$ with $w=[5,1,-1]$.

```python
# ---- Q9: Naive Bayes by counting, then a perceptron trace ----
NB = [((1, 1, 0), "D"), ((1, 0, 1), "D"), ((1, 0, 0), "D"), ((0, 1, 0), "D"), ((0, 0, 0), "S"), ((0, 1, 1), "S")]
L_, S_, M_ = 0, 1, 2

def prior(c, k=0):
    return Fr(sum(y == c for _, y in NB) + k, len(NB) + 2 * k)

def cond(f, v, c, k=0):                       # P(feature f = v | class c), Laplace k
    rows = [x for x, y in NB if y == c]
    return Fr(sum(x[f] == v for x in rows) + k, len(rows) + 2 * k)

print("(a) P(Safe) =", prior("S"), " P(Dangerous) =", prior("D"))
print("(b) P(L=1|D) =", cond(L_, 1, "D"), " P(L=0|S) =", cond(L_, 0, "S"))
raw = lambda pred, given: Fr(sum(pred(x) for x, y in NB if given(x, y)), sum(given(x, y) for x, y in NB))
print("    P(M=1|D,S=0): Naive Bayes =", cond(M_, 1, "D"),
      "  raw counting =", raw(lambda x: x[M_] == 1, lambda x, y: y == "D" and x[S_] == 0))
print("    P(S=1,M=0|Safe): Naive Bayes =", cond(S_, 1, "S") * cond(M_, 0, "S"),
      "  raw counting =", raw(lambda x: x[S_] == 1 and x[M_] == 0, lambda x, y: y == "S"))

for c in ("D", "S"):
    joint = prior(c, 1) * cond(L_, 1, c, 1) * cond(S_, 1, c, 1) * cond(M_, 1, c, 1)
    print(f"(d) P({c}, L=1,S=1,M=1) = {prior(c, 1)}*{cond(L_, 1, c, 1)}*{cond(S_, 1, c, 1)}*{cond(M_, 1, c, 1)} = {joint}")

PX = [((7, 3), 1), ((0, 2), -1), ((5, 5), 1), ((1, 1), -1)]
w = np.array([0, 0, -1])
for i, (x, y) in enumerate(PX[:3], 1):
    f = np.array([*x, 1])                     # bias feature = 1
    pred = 1 if w @ f > 0 else -1             # score 0 counts as -1
    if pred != y:
        w = w + y * f
    print(f"(f) after point {i}: score {int(w @ f) if pred == y else 'was wrong'} -> w = {w.tolist()}")
print("(g) score of (2,1) with [5,1,-1]:", np.array([5, 1, -1]) @ np.array([2, 1, 1]))

ok_bias = all((1 if np.array([1, 0, -3]) @ np.array([*x, 1]) > 0 else -1) == y for x, y in PX)
print("(e) separable WITH bias (w=[1,0,-3]):", ok_bias,
      "| through origin impossible: (5,5) = 5*(1,1) but labels differ")
```

```text
(a) P(Safe) = 1/3  P(Dangerous) = 2/3
(b) P(L=1|D) = 3/4  P(L=0|S) = 1
    P(M=1|D,S=0): Naive Bayes = 1/4   raw counting = 1/2
    P(S=1,M=0|Safe): Naive Bayes = 1/4   raw counting = 0
(d) P(D, L=1,S=1,M=1) = 5/8*2/3*1/2*1/3 = 5/72
(d) P(S, L=1,S=1,M=1) = 3/8*1/4*1/2*1/2 = 3/128
(f) after point 1: score was wrong -> w = [7, 3, 0]
(f) after point 2: score was wrong -> w = [7, 1, -1]
(f) after point 3: score 39 -> w = [7, 1, -1]
(g) score of (2,1) with [5,1,-1]: 10
(e) separable WITH bias (w=[1,0,-3]): True | through origin impossible: (5,5) = 5*(1,1) but labels differ
```

### What just happened

**(a), (b)** It's all counting. Four of six are Dangerous, so 2/3. Three of the four Dangerous rows have
$L=1$: 3/4. Both Safe rows have $L=0$: 1. The interesting pair is the last two. Naive Bayes says features are
independent *given the class*, so $P(M{=}1\mid D, S{=}0)$ is just $P(M{=}1\mid D) = 1/4$, and the $S=0$ is
irrelevant. Raw counting from the table gives 1/2 instead. Similarly
$P(S{=}1,M{=}0\mid \text{Safe}) = P(S{=}1\mid\text{Safe})P(M{=}0\mid\text{Safe}) = \tfrac12\cdot\tfrac12$, while
raw counting gives 0. The exam is checking whether you apply the model's assumption, and the answer key even
says so.

**(d)** With $k=1$ on a binary feature, add 1 to the count and 2 to the denominator (one per value). For the
prior, two classes means $(4+1)/(6+2)$. The joint for Dangerous is $\frac{5}{8}\cdot\frac23\cdot\frac12
\cdot\frac13 = \frac{5}{72}\approx0.069$. For Safe it's $\frac38\cdot\frac14\cdot\frac12\cdot\frac12 =
\frac{3}{128}\approx0.023$. Dangerous wins.

**(c)** $k$ is a hyperparameter, so you tune it on **validation** data. Training data would always prefer
$k=0$ (it's the maximum-likelihood fit), and test data must stay untouched until the end.

**(e)** The data *is* linearly separable with a bias ($n_1 > 3$ works), so the perceptron converges on the
training set. But that says nothing about new signals. Convergence means zero *training* error, not perfect
future predictions. So the answer is "No, but not for the reason above". The third option is a nice trap
because its claim is actually *true*: no line through the origin can separate the data, since $(5,5)$ and
$(1,1)$ lie on the same ray with opposite labels. It's just irrelevant, because this perceptron has a bias.

**(f)** Point 1: score $-1$, wrong, so add $[7,3,1]$ to get $[7,3,0]$. Point 2: score $6>0$ but the label is
$-1$, so subtract $[0,2,1]$ to get $[7,1,-1]$. Point 3: score $35+5-1=39>0$, correct, so no change.
**(g)** $5\cdot2+1\cdot1-1=10>0$: Dangerous.

<div class="algo" markdown="1">
**Algorithm card — Naive Bayes and the perceptron**

1. NB: $P(y\mid x)\propto P(y)\prod_j P(x_j\mid y)$. Joint conditionals *factor*:
   $P(x_1,x_2\mid y)=P(x_1\mid y)P(x_2\mid y)$, and other features in the condition drop out.
2. Laplace $k$: $P(x_j{=}v\mid y)=\frac{N(v,y)+k}{N(y)+k|X_j|}$. Choose $k$ on validation data.
3. Perceptron (with bias feature 1): if $\mathrm{sign}(w\cdot f)\neq y$, then $w\leftarrow w+y f$.
   Score 0 counts as $-1$ (course convention).
4. Converges iff training data is linearly separable. No promise about test data.
</div>

### The official answer

(a) 1/3, 2/3. (b) 3/4, 1, 1/4, 1/4. (c) Validation data. (d) $5/72 > 3/128$, so **Dangerous**. (e) "No, but not
for the reason above". (f) $[7,3,0]$, $[7,1,-1]$, $[7,1,-1]$. (g) Score 10, **Dangerous**. All match.

<div class="trap" markdown="1">
**If they change the numbers**

- A feature value never seen with a class and no smoothing: probability 0 wipes out the whole product. That's
  why you smooth.
- A three-valued feature with Laplace $k$: add $3k$ to the denominator, not $2k$.
- Ask "inference by enumeration" from the table instead of "under Naive Bayes": then you count the rows
  directly (1/2 and 0 above).
- A perceptron score of exactly 0: check which sign the course uses (here, $-1$). That decides whether an
  update happens.
- A perceptron with no bias and data like $(1,1)$ vs $(5,5)$ with opposite labels: it never converges.
</div>

## 18.10 Question 10 — ML: Alien Language and Neural Networks (16 points)

**The problem.** Five languages, seven characters. The occurrence table says which characters can appear in
each language: Zoronese {a, b, c}; Rigelian {a, b, c, δ}; Centaurian {a, b, c, γ, δ}; Andromedan
{a, b, c, α, β, γ}; Betelian {a, b, c, α, β}. The frequency table gives $P(\text{a}), P(\text{b}),
P(\text{c})$: Zoronese .4/.4/.2, Rigelian .6/.1/.25, Centaurian .4/.25/.3, Andromedan .4/.2/.3, Betelian
.5/.2/.1. (a) Not seeing γ: which languages are still plausible? (b) Robo remembers seeing α. A new message
decodes as a, a, a, b. With a uniform prior over languages and independent characters, find the posterior.
(c)–(e) Three true/false statements about what neural networks can achieve. (f) Match seven terms to their
roles. (g)–(i) After one epoch on noisy data, test accuracy is 60%. When does each of three fixes make sense?

```python
# ---- Q10: alien languages, then three experiments about what networks can and can't do ----
CHARS = {"Zoronese": "abc", "Rigelian": "abcδ", "Centaurian": "abcγδ",
         "Andromedan": "abcαβγ", "Betelian": "abcαβ"}
FREQ = {"Zoronese": (.4, .4, .2), "Rigelian": (.6, .1, .25), "Centaurian": (.4, .25, .3),
        "Andromedan": (.4, .2, .3), "Betelian": (.5, .2, .1)}
print("(a) still plausible after NOT seeing gamma:", list(CHARS))     # absence rules nothing out
like = {L: (FREQ[L][0] ** 3 * FREQ[L][1] if "α" in CHARS[L] else 0.0) for L in CHARS}
Z = sum(like.values())
print("(b) posterior:", {L: round(v / Z, 2) for L, v in like.items()})

# (c) capacity: a 1-hidden-layer ReLU net that EXACTLY interpolates any points with distinct x
rng = np.random.default_rng(0)
xs = np.sort(rng.random(30)); ys = rng.integers(0, 5, 30)            # random labels 0..4
slopes = np.diff(ys) / np.diff(xs)
a_out = np.concatenate([[slopes[0]], np.diff(slopes)])               # output weights
net = lambda x: ys[0] + np.maximum(0, x[:, None] - xs[None, :-1]) @ a_out
print("(c) training accuracy of the constructed net on random labels:",
      np.mean(np.rint(net(xs)) == ys))

# (d) the same input with two different labels: no function can get both right
X_dup = [0, 0, 1, 1, 1, 2]; Y_dup = ["A", "B", "A", "A", "B", "B"]
best = sum(max(Counter(y for x, y in zip(X_dup, Y_dup) if x == u).values()) for u in set(X_dup))
print(f"(d) best possible TRAINING accuracy with conflicting labels: {best}/{len(X_dup)}")

# (e) labels flipped 20% of the time: even the TRUE rule can't beat ~80% on fresh test data
xt = rng.random(10000); clean = (xt > 0.5).astype(int)
noisy = np.where(rng.random(10000) < 0.2, 1 - clean, clean)
print(f"(e) test accuracy of the perfect rule on noisy labels: {np.mean(clean == noisy):.3f}")
```

```text
(a) still plausible after NOT seeing gamma: ['Zoronese', 'Rigelian', 'Centaurian', 'Andromedan', 'Betelian']
(b) posterior: {'Zoronese': 0.0, 'Rigelian': 0.0, 'Centaurian': 0.0, 'Andromedan': 0.34, 'Betelian': 0.66}
(c) training accuracy of the constructed net on random labels: 1.0
(d) best possible TRAINING accuracy with conflicting labels: 4/6
(e) test accuracy of the perfect rule on noisy labels: 0.809
```

### What just happened

**(a)** Not seeing γ in a short message doesn't mean the language can't produce γ. It just hasn't yet. Only
*seeing* a character that a language never uses rules that language out. So all five remain plausible.

**(b)** Seeing α *does* rule things out: only Andromedan and Betelian use α. Among those two, the likelihood of
a, a, a, b is $0.4^3\cdot0.2 = 0.0128$ versus $0.5^3\cdot0.2 = 0.025$. Normalize: 0.34 and 0.66. The 0.2 for
"b" is the same in both and cancels, so really it's $64 : 125$.

**(c)** This is the universal approximation idea made concrete. Thirty points with *random* labels, and a
network with one hidden layer of ReLUs (one unit per "kink") hits every point exactly: 100% training
accuracy. With two hidden layers and enough units, it's at least as easy. **True.**

**(d)** If the same input appears twice with different labels, any function, network or not, gets one of them
wrong. The best possible is 4/6 here. **False.**

**(e)** Test accuracy is capped by the noise in the world. If 20% of labels are flipped at random, the *true*
rule scores 80%, and no network can do better on average. **False.**

### (f)–(i): vocabulary and diagnosis

The matching question is vocabulary, but it helps to see SGD and batch gradient descent side by side. Both
compute a **gradient** using **backpropagation**. The only difference is how many data points go into it.

```python
# (f) SGD vs batch: one point's gradient is a noisy estimate of the full-batch gradient
Xg = rng.normal(size=(200, 2)); yg = (Xg[:, 0] + Xg[:, 1] > 0).astype(float)
wg = np.array([0.5, -0.5])
def grad_logloss(X, y, w):                    # gradient of mean logistic loss
    p = 1 / (1 + np.exp(-(X @ w)))
    return X.T @ (p - y) / len(y)
batch = grad_logloss(Xg, yg, wg)
singles = np.array([grad_logloss(Xg[i:i + 1], yg[i:i + 1], wg) for i in range(200)])
print("(f) batch gradient:", batch.round(3), "  one SGD gradient:", singles[0].round(3),
      "  mean of all SGD gradients:", singles.mean(axis=0).round(3))
logits = np.array([2.0, 1.0, 0.1])
soft = np.exp(logits) / np.exp(logits).sum(); sig = 1 / (1 + np.exp(-logits))
print(f"    softmax outputs sum to {soft.sum():.2f}; independent sigmoids sum to {sig.sum():.2f}")

# (i) overfitting: a degree-9 polynomial on 12 vs 200 noisy points from the same curve
def poly_errors(n, seed):
    r = np.random.default_rng(seed)
    x = r.uniform(-1, 1, n); y = np.sin(3 * x) + r.normal(0, 0.2, n)
    c = np.polyfit(x, y, 9)
    xt = np.linspace(-1, 1, 500)
    return np.mean((np.polyval(c, x) - y) ** 2), np.mean((np.polyval(c, xt) - np.sin(3 * xt)) ** 2)
for n in (12, 200):
    tr, te = np.median([poly_errors(n, s) for s in range(20)], axis=0)   # median of 20 runs
    print(f"(i) {n:3d} training points: train error {tr:.4f}   test error {te:.4f}")
```

```text
(f) batch gradient: [-0.132 -0.474]   one SGD gradient: [-0.196 -0.057]   mean of all SGD gradients: [-0.132 -0.474]
    softmax outputs sum to 1.00; independent sigmoids sum to 2.14
(i)  12 training points: train error 0.0034   test error 180.3205
(i) 200 training points: train error 0.0373   test error 0.0025
```

The mean of the 200 one-point gradients equals the batch gradient exactly. SGD is an unbiased but noisy
estimate, which is cheaper per step. Softmax outputs sum to 1, so they form a probability distribution over
classes. Independent sigmoids don't. That's why the **output layer** (with softmax) is the one that "computes
a probability distribution over classes", and why swapping softmax for sigmoids is no cure for anything here.

The polynomial lines show the diagnosis for (i). With 12 points, training error is tiny and test error is
large: that's **overfitting** (training accuracy high, test accuracy low). More data shrinks the gap. So "add
more training data" helps **if the training accuracy is high**. If training accuracy is *low*, you're
underfitting, and more data of the same kind won't fix a model that can't even fit what it has. Adding output
nodes is meaningless: there's one per class, and there are five languages.

<div class="algo" markdown="1">
**Algorithm card — capacity, noise, and the train/test diagnosis**

1. Universal approximation: wide enough networks fit any function, so they can reach ~100% *training* accuracy
   on data with distinct inputs.
2. Limits: conflicting labels cap training accuracy. Label noise (Bayes error) caps test accuracy.
3. Diagnosis. Training low, test low: underfitting, so try a bigger model, longer training, better
   features. Training high, test low: overfitting, so try more data, regularization, early stopping.
4. Vocabulary: activation (tanh, ReLU, sigmoid); hidden unit (weight vector + activation); output layer
   (softmax gives class probabilities); SGD = gradient from one point, batch GD = gradient from many;
   backpropagation = how the gradient is computed.
</div>

### The official answer

(a) All five. (b) Zoronese 0, Rigelian 0, Centaurian 0, Andromedan 0.34, Betelian 0.66. (c) True. (d) False.
(e) False. (f) tanh → activation function; weight vectors → hidden unit; single point → SGD computes a
gradient using backpropagation; many points → batch GD computes a gradient using backpropagation; output
layer → probability distribution over classes. (g) None of the above. (h) None of the above. (i) If the
training accuracy is high. All match the code and experiments.

<div class="trap" markdown="1">
**If they change the numbers**

- Robo saw δ instead of α: then Rigelian and Centaurian are the candidates. Recompute with their a/b
  frequencies (.6, .1) and (.4, .25).
- Robo saw *both* α and γ: only Andromedan is left, so its posterior is 1.
- A non-uniform prior over languages: multiply each likelihood by its prior before normalizing.
- "A network with *one* hidden layer can approximate any continuous function": also true (universal
  approximation). "...with zero hidden layers": false (that's a linear model).
- "Training accuracy low, add more data": no. Under-fitting needs more capacity, not more data.
</div>

## The whole chapter on one napkin

- **Budget**: 118 points; about a minute and a half per point if you have three hours. Triage first. Do
  mechanical parts fast, answer T/F on sight or skip, and save time for pruning and inequalities.
- **State size** = product over changing variables: $MN\cdot(A+1)\cdot2^{MN}\cdot(4MN)^D$. Static things
  aren't state. Branching = count action types (and know the corner caveat).
- **Max$^n$ pruning** needs a constant sum *and* bounds for shallow cuts: the parent gets at most
  $S-v_i-(n-2)L$. With only a constant sum, only deep chains of bounds prune. Alpha-beta is exact at the root
  and along the leftmost spine.
- **Planners**: grid = resolution-optimal; PRM = multi-query, high-D; neither PRM nor RRT is optimal. Goal
  bias helps RRT, and duplicate goals never help PRM.
- **MDP inequalities**: geometric series $\frac{r}{1-\gamma}$, then cancel $\frac{1}{1-\gamma}$. Dungeon: $p\le1/3$,
  $\gamma\le1/4$.
- **RL**: $\hat T$ = counts/counts, $\hat R$ = mean. TD: move $\alpha$ of the way to $r+\gamma V(s')$. Q-learning is
  off-policy. Exploration bonuses must *shrink* with $N$.
- **Bayes nets**: Markov blanket = parents + children + co-parents. Check d-separation before enumerating:
  $A\to D\leftarrow E$ with $D$ unobserved makes $P(E\mid A)=P(E)$.
- **Logic**: $KB\models q$ iff $KB\wedge\neg q$ is unsat. A clause is false only when all its literals are false.
- **Planning**: dropping preconditions is always admissible. The more you drop, the smaller $h$. The RPG
  never deletes.
- **ML**: under NB, joint conditionals factor and extra conditions drop out. Tune $k$ on validation.
  Perceptron convergence is a training-set promise. Noise and conflicting labels cap accuracy. High train +
  low test means more data.
