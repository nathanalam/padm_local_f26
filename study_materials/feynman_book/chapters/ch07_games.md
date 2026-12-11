# Chapter 7 — Playing Against Someone: Games

Up to now our searchers have had the world to themselves. You plan a route, the roads hold still, and the
only thing between you and the goal is your own cleverness. But a lot of life is not like that. When you
play chess, the board answers back. When you bid at an auction, someone else is bidding too. When Pacman
runs for the last dot, the ghosts are running for Pacman.

So here is the puzzle for this chapter. Suppose you are about to move, and after you move, *someone else*
moves, and they want the opposite of what you want. How do you choose? You cannot just pick the move that
leads to the best possible outcome, because your opponent gets a say in whether you ever reach it. You
have to think: "If I go here, what is the worst thing they can do to me? And which of my moves has the
least bad worst thing?" That one sentence is the whole idea of *minimax*. The rest of the chapter is about
doing it fast (alpha-beta), doing it when you cannot see to the end (evaluation functions), doing it when
the "opponent" is really a pair of dice (expectimax), and doing it when the tree is too big for any of
that (Monte Carlo tree search).

## 7.1 Minimax: assume the worst, then do your best

Picture the smallest interesting game. I move first and pick one of three doors. Behind each door my
opponent picks one of three envelopes, and I get whatever number is inside. Big numbers are good for me
(I am MAX); my opponent wants them small (MIN). Door one has envelopes 3, 12, 8. Door two has 2, 4, 6.
Door three has 14, 5, 2.

Door three has the juiciest envelope, 14. But be honest: if you open door three, does your opponent hand
you the 14? Of course not. They hand you the 2. So the value of a door is not its best envelope but its
*worst* one, and then you pick the door whose worst is best. Let's make the computer do exactly that.

```python
import math, random

# A game tree as nested lists. A number is a leaf: the utility for MAX.
# A list is an internal node; its elements are its children.
# Levels alternate MAX, MIN, MAX, ... starting with MAX at the root.
TREE = [[3, 12, 8], [2, 4, 6], [14, 5, 2]]

def minimax(node, is_max, stats):
    """Return the minimax value of `node`; count leaves in stats['leaves']."""
    if not isinstance(node, list):          # a leaf: the game is over, report the score
        stats["leaves"] += 1
        return node
    # Ask every child what it is worth when the *other* player moves there.
    values = [minimax(child, not is_max, stats) for child in node]
    # MAX takes the largest child value, MIN takes the smallest.
    return max(values) if is_max else min(values)

stats = {"leaves": 0}
root_value = minimax(TREE, True, stats)
door_values = [minimax(door, False, {"leaves": 0}) for door in TREE]
print("value of each door (MIN's reply):", door_values)
print("minimax value of the root:", root_value)
print("leaves visited:", stats["leaves"])
```

```text
value of each door (MIN's reply): [3, 2, 2]
minimax value of the root: 3
leaves visited: 9
```

### What just happened

The function is a recursion that bottoms out at the leaves and then passes numbers *up*. Each MIN node
looked at its three envelopes and reported the smallest: 3, 2, 2. The MAX root looked at those three
reports and took the largest: 3. So the best I can *guarantee* is 3, by opening door one. Notice the word
"guarantee". If the opponent is sloppy I may get 12, but I can never get less than 3. Minimax is a
pessimist's promise, and the promise holds no matter how the opponent actually plays.

Notice also that the tree is just a depth-first search. That matters for memory: at any moment we only
hold one path from root to leaf, plus the siblings along it. That's why minimax needs very little space
even though it needs a lot of time.

<div class="algo" markdown="1">
**Algorithm card — Minimax**

1. If $s$ is terminal, return its utility.
2. If MAX is to move, return the largest value among the successors.
3. If MIN is to move, return the smallest value among the successors.

$$V(s)=\begin{cases}\mathrm{Utility}(s) & s \text{ terminal}\\ \max_{s'\in \mathrm{succ}(s)} V(s') & \text{MAX to move}\\ \min_{s'\in \mathrm{succ}(s)} V(s') & \text{MIN to move}\end{cases}$$

*Complete:* yes, for finite trees. *Optimal:* yes, against an optimal opponent (and never worse than $V$ against any opponent).
*Time:* $O(b^m)$. *Space:* $O(bm)$ (it is depth-first search). Zero-sum, two players, turns alternate.
</div>

<div class="world" markdown="1">
**Out in the world**

- **Solved games** — checkers was solved (it is a draw with perfect play) by Jonathan Schaeffer's Chinook project, using minimax-style search over a huge endgame database.
- **Chess engines** — Deep Blue, which beat Kasparov in 1997, and engines like Stockfish are at heart minimax with alpha-beta pruning and an evaluation function at the depth cutoff.
- **Worst-case design** — worst-case (H-infinity) control and security analysis use the same "assume an adversary picks the worst disturbance" reasoning.
</div>

## 7.2 Alpha-beta pruning: knowing when to stop looking

Go back to door two. Its first envelope is 2. Now stop and think. Door one already guaranteed me 3. Door
two is a MIN node, so its value is *at most* 2, whatever the other envelopes say. Do I care whether they
hold 4 and 6, or a million? No! I'm never opening door two. I can skip them.

That is alpha-beta pruning. We carry two numbers down the tree. $\alpha$ is the best value MAX can already
guarantee somewhere on the path above: a *lower bound* on what MAX will accept. $\beta$ is the best value
MIN can already guarantee: an *upper bound*. When they cross, $\alpha \ge \beta$, the node we are in can
never be reached under good play, and the rest of its children are irrelevant.

```python
def count_leaves(node):
    return 1 if not isinstance(node, list) else sum(count_leaves(c) for c in node)

def alphabeta(node, is_max, alpha, beta, stats):
    """Minimax value with alpha-beta pruning. Records visited leaves in stats['seen']."""
    if not isinstance(node, list):
        stats["seen"].append(node)
        return node
    if is_max:
        v = -math.inf
        for child in node:
            v = max(v, alphabeta(child, False, alpha, beta, stats))
            if v >= beta:              # MIN above already has something <= beta: stop
                return v
            alpha = max(alpha, v)      # raise MAX's guaranteed floor
        return v
    else:
        v = math.inf
        for child in node:
            v = min(v, alphabeta(child, True, alpha, beta, stats))
            if v <= alpha:             # MAX above already has something >= alpha: stop
                return v
            beta = min(beta, v)        # lower MIN's guaranteed ceiling
        return v

stats = {"seen": []}
print("alpha-beta value:", alphabeta(TREE, True, -math.inf, math.inf, stats))
print("leaves visited, in order:", stats["seen"], f"({len(stats['seen'])} of {count_leaves(TREE)})")
```

```text
alpha-beta value: 3
leaves visited, in order: [3, 12, 8, 2, 14, 5, 2] (7 of 9)
```

Seven leaves instead of nine. The 4 and 6 behind door two were never looked at. Door three was not so
lucky: its first two envelopes (14, 5) were both above 3, so we had to keep looking until the 2 showed up.
That's the hint about what makes pruning work: **order**. If the best moves are examined first, the
bounds get tight early and lots of the tree is cut away. Let's measure that on a bigger random tree.

```python
def random_tree(branching, depth, rng):
    if depth == 0:
        return rng.randint(0, 99)
    return [random_tree(branching, depth - 1, rng) for _ in range(branching)]

def perfectly_ordered(node, is_max):
    """Reorder children so the best move for the player to move comes first."""
    if not isinstance(node, list):
        return node
    kids = [perfectly_ordered(c, not is_max) for c in node]
    kids.sort(key=lambda c: minimax(c, not is_max, {"leaves": 0}), reverse=is_max)
    return kids

b, m = 4, 6
rng = random.Random(0)
tree = random_tree(b, m, rng)
best = perfectly_ordered(tree, True)
worst = perfectly_ordered(tree, False)        # sorted the wrong way round for both players

for name, t in [("plain minimax", None), ("alpha-beta, worst order", worst),
                ("alpha-beta, given order", tree), ("alpha-beta, best order", best)]:
    if t is None:
        s = {"leaves": 0}; v = minimax(tree, True, s); n = s["leaves"]
    else:
        s = {"seen": []}; v = alphabeta(t, True, -math.inf, math.inf, s); n = len(s["seen"])
    print(f"{name:26s} value={v:3d}  leaves={n:5d}")
print(f"b^m = {b**m},  b^(3m/4) ~ {b**(3*m/4):.0f},  best case b^ceil(m/2)+b^floor(m/2)-1 = {b**(m//2)*2-1}")
```

```text
plain minimax              value= 31  leaves= 4096
alpha-beta, worst order    value= 31  leaves= 1539
alpha-beta, given order    value= 31  leaves= 1056
alpha-beta, best order     value= 31  leaves=  127
b^m = 4096,  b^(3m/4) ~ 512,  best case b^ceil(m/2)+b^floor(m/2)-1 = 127
```

### What just happened

Every version returns the same root value. Pruning never changes the answer at the root; it only skips
work. But the amount of work swings wildly with the order. With the worst ordering little gets pruned,
because each new child looks better than the last and the bounds rarely cross. With perfect ordering
we touched only 127 of 4096 leaves, which is the textbook best case, about $b^{m/2}$. Think about what that
means: in the same time, you can search **twice as deep**. A real chess program does not know the perfect
order (if it did, it wouldn't need to search!), but cheap guesses, like trying captures first or trying
the move that was best last time, get close.

One subtle point. Only the root's value is guaranteed exact. A node that got pruned returns a *bound*, not
its true value. Door two reported 2, which happens to be right, but if one of the skipped envelopes had
held a 1, alpha-beta would *still* have reported 2. All it really knows is "door two is worth at most 2",
and that is all the root needs.

<div class="algo" markdown="1">
**Algorithm card — Alpha-beta pruning**

Root call: MAX-VALUE$(s, -\infty, +\infty)$.

1. MAX-VALUE$(s,\alpha,\beta)$: $v\leftarrow-\infty$. For each child $c$: $v\leftarrow\max(v,\text{MIN-VALUE}(c,\alpha,\beta))$; if $v\ge\beta$ return $v$ (prune); $\alpha\leftarrow\max(\alpha,v)$. Return $v$.
2. MIN-VALUE$(s,\alpha,\beta)$: $v\leftarrow+\infty$. For each child $c$: $v\leftarrow\min(v,\text{MAX-VALUE}(c,\alpha,\beta))$; if $v\le\alpha$ return $v$ (prune); $\beta\leftarrow\min(\beta,v)$. Return $v$.

$\alpha$ = best MAX can guarantee on the current path (lower bound). $\beta$ = best MIN can guarantee (upper bound). Prune when $\alpha\ge\beta$. Bounds go *down* the tree, values come *up*.

*Time:* $O(b^m)$ worst case, $\approx O(b^{3m/4})$ random order, $O(b^{m/2})$ perfect order. *Space:* $O(bm)$. Root value is exact; pruned interior nodes hold only bounds.
</div>

Now let's play a real game. Tic-tac-toe, with x as MAX (+1 if x wins, −1 if o wins, 0 for a draw),
which is exactly the setup in Problem Set 5.

```python
LINES = [(0,1,2),(3,4,5),(6,7,8),(0,3,6),(1,4,7),(2,5,8),(0,4,8),(2,4,6)]

def winner(b):
    for i, j, k in LINES:
        if b[i] != " " and b[i] == b[j] == b[k]:
            return b[i]
    return None

def to_move(b):            # x always starts, so x moves whenever the counts are equal
    return "x" if b.count("x") == b.count("o") else "o"

def terminal(b):
    return winner(b) is not None or " " not in b

def utility(b):
    w = winner(b)
    return 1 if w == "x" else -1 if w == "o" else 0

def successors(b):
    p = to_move(b)
    return [(i, b[:i] + p + b[i+1:]) for i in range(9) if b[i] == " "]

def ttt_minimax(b, stats):
    stats["nodes"] += 1
    if terminal(b):
        return utility(b)
    vals = [ttt_minimax(c, stats) for _, c in successors(b)]
    return max(vals) if to_move(b) == "x" else min(vals)

def ttt_alphabeta(b, alpha, beta, stats):
    stats["nodes"] += 1
    if terminal(b):
        return utility(b)
    if to_move(b) == "x":
        v = -math.inf
        for _, c in successors(b):
            v = max(v, ttt_alphabeta(c, alpha, beta, stats))
            if v >= beta: return v
            alpha = max(alpha, v)
    else:
        v = math.inf
        for _, c in successors(b):
            v = min(v, ttt_alphabeta(c, alpha, beta, stats))
            if v <= alpha: return v
            beta = min(beta, v)
    return v

empty = " " * 9
s1, s2 = {"nodes": 0}, {"nodes": 0}
print("minimax    value of empty board:", ttt_minimax(empty, s1), " nodes:", s1["nodes"])
print("alpha-beta value of empty board:", ttt_alphabeta(empty, -math.inf, math.inf, s2), " nodes:", s2["nodes"])
```

```text
minimax    value of empty board: 0  nodes: 549946
alpha-beta value of empty board: 0  nodes: 18297
```

Both agree that tic-tac-toe is a draw with perfect play, which you knew in third grade. But alpha-beta
reached that conclusion after visiting about 3% of the states that plain minimax visited.

<div class="world" markdown="1">
**Out in the world**

- **Deep Blue (IBM, 1997)** — custom chess hardware running alpha-beta, searching hundreds of millions of positions per second.
- **Stockfish** — the leading open-source chess engine uses alpha-beta with aggressive move-ordering tricks (iterative deepening, killer moves, transposition tables).
- **Game AI in video games** — turn-based strategy and board-game apps commonly use depth-limited alpha-beta for their computer opponents.
</div>

<div class="trap" markdown="1">
**Watch out (exam traps)**

- The first child of any node is never pruned, and the leaves under the left-most path are always explored.
- Prune on *equality* in this course: MAX stops when $v\ge\beta$, MIN when $v\le\alpha$.
- Alpha-beta returns the *same root value* as minimax. Interior nodes that were pruned may carry only a bound.
- Best case is $O(b^{m/2})$, which means "twice the depth in the same time", not "half the time".
</div>

## 7.3 When you cannot see the end: depth limits and evaluation functions

Tic-tac-toe has fewer than 600,000 nodes. Chess has something like $35^{80}$. You will never see the
bottom. So what do real players do? They look a few moves ahead and then *guess* how good the position
is: "I'm a knight up, my king is safe, that looks good." That guess is an **evaluation function**. We cut
the search off at some depth and use the guess in place of the true utility.

Let me make one for tic-tac-toe. A line (row, column, diagonal) is still "open" for x if o has not put
anything in it. A reasonable guess: (open lines for x) minus (open lines for o).

```python
def evaluate(b):
    """Heuristic for x: lines x can still complete minus lines o can still complete."""
    if terminal(b):
        return 100 * utility(b)                      # real wins/losses dominate any guess
    open_x = sum(1 for L in LINES if all(b[i] != "o" for i in L))
    open_o = sum(1 for L in LINES if all(b[i] != "x" for i in L))
    return open_x - open_o

def depth_limited(b, depth, alpha, beta, evalfn, stats):
    stats["nodes"] += 1
    if terminal(b) or depth == 0:
        return evalfn(b)                             # cutoff: trust the guess
    best = -math.inf if to_move(b) == "x" else math.inf
    for _, c in successors(b):
        v = depth_limited(c, depth - 1, alpha, beta, evalfn, stats)
        if to_move(b) == "x":
            best = max(best, v); alpha = max(alpha, best)
        else:
            best = min(best, v); beta = min(beta, best)
        if alpha >= beta:
            break
    return best

def choose_move(b, depth, evalfn):
    stats = {"nodes": 0}
    scored = [(depth_limited(c, depth - 1, -math.inf, math.inf, evalfn, stats), i) for i, c in successors(b)]
    pick = max(scored) if to_move(b) == "x" else min(scored)
    return pick[1], stats["nodes"]

for name, fn in [("open-lines eval", evaluate), ("no-information eval", lambda b: 100 * utility(b))]:
    move, nodes = choose_move(empty, 2, fn)
    print(f"depth 2, {name:20s}: x plays square {move}  ({nodes} nodes)")
```

```text
depth 2, open-lines eval     : x plays square 4  (81 nodes)
depth 2, no-information eval : x plays square 8  (81 nodes)
```

### What just happened

With only two plies of look-ahead, the open-lines heuristic tells x to take square 4, the center, which is
what every good player does. The "no-information" version sees nothing within two plies (nobody can win
that fast), scores everything 0, and so picks a move purely by tie-breaking (`max` over `(value, square)`
pairs picks the largest square, a corner). The search is identical; all the intelligence came from the
evaluation function. That is the deal you make with depth-limited search: you trade the guarantee of
optimality for speed, and the quality of the play is only as good as the guess at the frontier.

Two more practical notes. First, **iterative deepening**: search depth 1, then 2, then 3, until the clock
runs out, and always keep the best move found so far. The shallow searches are cheap and give you a good
move ordering for the deeper ones. Second, the **horizon effect**: something terrible just past your depth
limit is invisible to you. The usual cure is to search "noisy" positions (captures, checks) a bit deeper.

<div class="algo" markdown="1">
**Algorithm card — Depth-limited search with an evaluation function**

1. Run minimax / alpha-beta as usual, but pass a remaining-depth counter.
2. At depth 0 (or a terminal state), return $\mathrm{Eval}(s)$ instead of recursing.
3. Typical form: $\mathrm{Eval}(s)=w_1 f_1(s)+w_2 f_2(s)+\dots+w_n f_n(s)$ (weighted features).

*Optimal:* no, only as good as Eval. Deeper search with a mediocre Eval usually beats shallow search with a great Eval. Combine with iterative deepening for anytime behaviour.
</div>

<div class="world" markdown="1">
**Out in the world**

- **Classical chess engines** — hand-tuned evaluations (material, mobility, king safety, pawn structure) at the cutoff for decades; modern Stockfish uses a small neural network (NNUE) as the evaluation instead.
- **TD-Gammon (Tesauro, 1992)** — a depth-2 search plus a neural-network evaluation learned by reinforcement learning reached world-class backgammon.
</div>

## 7.4 Expectimax: when the opponent is a pair of dice

Minimax assumes the other side is out to get you. But what if it isn't? A die doesn't hate you. A ghost
that wanders randomly isn't plotting. Treat dice as an adversary and you'll play like a coward, giving up
real chances because you assume every roll goes against you.

The fix is almost too simple: replace the MIN node with a **chance node** whose value is the *average* of
its children, weighted by their probabilities. Let me redo the doors, but now the envelope is drawn at
random instead of chosen by a spiteful opponent.

```python
def value(node):
    """General game-tree value. Nodes are numbers (leaves) or (kind, children) pairs.
    kind is 'max', 'min', or 'chance'; a chance node's children are (probability, child)."""
    if not isinstance(node, tuple):
        return node
    kind, kids = node
    if kind == "max":
        return max(value(c) for c in kids)
    if kind == "min":
        return min(value(c) for c in kids)
    return sum(p * value(c) for p, c in kids)       # chance: expectation

def uniform(leaves):
    return ("chance", [(1 / len(leaves), x) for x in leaves])

# The lecture's one-node example: probabilities 1/2, 1/3, 1/6.
print("chance node:", value(("chance", [(1/2, 8), (1/3, 24), (1/6, -12)])))

doors = [[3, 4, 5], [2, 4, 6], [15, 9, 1]]
as_minimax    = ("max", [("min", d) for d in doors])
as_expectimax = ("max", [uniform(d) for d in doors])
print("minimax    door values:", [value(("min", d)) for d in doors], "-> root", value(as_minimax))
print("expectimax door values:", [round(value(uniform(d)), 2) for d in doors], "-> root", round(value(as_expectimax), 2))
```

```text
chance node: 10.0
minimax    door values: [3, 2, 1] -> root 3
expectimax door values: [4.0, 4.0, 8.33] -> root 8.33
```

The two methods pick *different doors*. Against a spiteful opponent, door one is the safe choice: its
worst envelope is 3, and door three could stick you with a 1. Against a random draw, door three averages
8.33, about twice what the others offer, and the minimax player walks right past it. Which tree is right?
Neither, by itself. It depends on what you believe the other side does. Let's test that belief in
tic-tac-toe. This time our agent plays o (the minimizer, moving second) against an x that is either
uniformly random or perfect.

```python
from functools import lru_cache

@lru_cache(maxsize=None)
def mm_value(b):                       # minimax value, memoized
    if terminal(b): return utility(b)
    vals = [mm_value(c) for _, c in successors(b)]
    return max(vals) if to_move(b) == "x" else min(vals)

@lru_cache(maxsize=None)
def em_value(b):                       # o minimizes, x is MODELED as uniformly random
    if terminal(b): return utility(b)
    vals = [em_value(c) for _, c in successors(b)]
    return min(vals) if to_move(b) == "o" else sum(vals) / len(vals)

def o_policy(valuefn):                 # o picks the successor with the smallest value
    return lambda b: min(successors(b), key=lambda ic: valuefn(ic[1]))[1]

def x_random(rng):
    return lambda b: rng.choice(successors(b))[1]

def x_perfect(b):
    return max(successors(b), key=lambda ic: mm_value(ic[1]))[1]

def play(x_agent, o_agent):
    b = empty
    while not terminal(b):
        b = x_agent(b) if to_move(b) == "x" else o_agent(b)
    return utility(b)

rng = random.Random(0)
for oname, oa in [("minimax o", o_policy(mm_value)), ("expectimax o", o_policy(em_value))]:
    r = [play(x_random(rng), oa) for _ in range(1000)]
    vs_perf = play(x_perfect, oa)
    print(f"{oname:13s} vs random x: o wins {r.count(-1):3d}, draws {r.count(0):3d}, "
          f"o loses {r.count(1)} | vs perfect x: {['o wins','draw','o loses'][vs_perf + 1]}")
```

```text
minimax o     vs random x: o wins 811, draws 189, o loses 0 | vs perfect x: draw
expectimax o  vs random x: o wins 932, draws  61, o loses 7 | vs perfect x: draw
```

### What just happened

The minimax o never loses, to anyone. But against the random x it wins only about 81% of games. The
expectimax o wins about 93%, because it is willing to set traps that a perfect player would avoid but a
random one usually walks into. Minimax, assuming a perfect x, sees many moves as "a draw" and has no
reason to prefer the ones that give the opponent more chances to blunder. The price of the expectimax
agent's optimism also shows up: it lost 7 games to a *random* player, something minimax never does. Its
model said "x will probably not find that move", and sometimes x did. (Against the perfect x both happen
to draw here; tic-tac-toe is forgiving. In richer games the optimist gets punished much harder.)

This is what the slides call the danger of optimism and pessimism. In the CS188 Pacman experiment, minimax
Pacman won 5 of 5 games against both kinds of ghost; expectimax Pacman won 5 of 5 against a random ghost
(with the best score) but only 1 of 5 against an adversarial ghost. Minimax is safe but leaves points on
the table. Expectimax is greedy and can be punished. And remember: a probability over the opponent's moves
is a *belief*, not a claim that the opponent is flipping coins. If you know the opponent runs depth-2
minimax 80% of the time and moves randomly otherwise, the right chance node simulates that opponent and
puts 0.8 + 0.2/k on its choice.

<div class="algo" markdown="1">
**Algorithm card — Expectimax (and expectiminimax)**

1. Terminal: return utility.
2. MAX node: $\max$ over children. (MIN node, if present: $\min$.)
3. Chance node: probability-weighted average.

$$V(s)=\sum_{s'} P(s'\mid s)\,V(s')\quad\text{at chance nodes}$$

Backgammon-style games interleave MAX, chance, MIN, chance (expectiminimax). *Time* $O(b^m)$ with $b$ counting chance outcomes too (backgammon: 21 dice rolls times ~20 moves per ply). Optimal for the stated probability model, and only for it.
</div>

### Can we prune a chance node?

With MIN nodes, one small child was enough to cap the node's value. With an average, one small child tells
you nothing: the next child could be a billion. So in general **you cannot prune expectimax**. But if you
know the leaves are bounded, say every utility is at most $U$, you can. After seeing children carrying
total probability $q$, the chance node is worth at most

$$\sum_{\text{seen}} p_i v_i + (1-q)\,U .$$

If that ceiling is already $\le \alpha$ (what the MAX parent can get elsewhere), stop.

```python
def max_over_chance(chance_nodes, U):
    """MAX root over uniform chance nodes with leaves in [0, U]; prune using the upper bound."""
    alpha, best, visited = -math.inf, None, 0
    for name, leaves in chance_nodes:
        p, total, q, pruned = 1 / len(leaves), 0.0, 0.0, False
        for k, v in enumerate(leaves):
            visited += 1
            total += p * v; q += p
            ceiling = total + (1 - q) * U            # best case for the leaves not yet seen
            if ceiling <= alpha and k < len(leaves) - 1:
                print(f"  {name}: after {leaves[:k+1]} ceiling={ceiling:.2f} <= alpha={alpha:.2f} -> prune {leaves[k+1:]}")
                pruned = True
                break
        if not pruned:
            print(f"  {name}: exact value {total:.2f}")
            if total > alpha:
                alpha, best = total, name
    print(f"root picks {best} with value {alpha:.2f}; visited {visited} of {sum(len(l) for _, l in chance_nodes)} leaves")

max_over_chance([("A", [6, 8, 7]), ("B", [0, 1, 9]), ("C", [9, 5, 10]), ("D", [2, 9, 9])], U=10)
```

```text
  A: exact value 7.00
  B: after [0] ceiling=6.67 <= alpha=7.00 -> prune [1, 9]
  C: exact value 8.00
  D: after [2] ceiling=7.33 <= alpha=8.00 -> prune [9, 9]
root picks C with value 8.00; visited 8 of 12 leaves
```

Node B is dropped after a single leaf: a zero means that even if the other two were perfect tens, B could
average only 6.67, less than the 7 that A already offers. Node D falls the same way. Notice how much the
bound depends on $U$: if we did not know leaves stop at 10, we could prune nothing. Sorting leaves from
largest to smallest does not help you prune earlier either; small leaves seen first tighten the bound
fastest.

<div class="world" markdown="1">
**Out in the world**

- **Backgammon** — TD-Gammon used a shallow expectiminimax search over dice rolls with a learned evaluation function.
- **Card games with hidden information** — poker and bridge programs average over the possible hidden hands (Monte Carlo sampling of chance nodes) rather than assuming the worst deal.
- **Robot motion with slip** — when a wheel may slip, a planner should average over outcomes, not assume the floor is malicious. That idea grows into the MDPs of the next chapter.
</div>

<div class="trap" markdown="1">
**Watch out (exam traps)**

- Expectimax can't be pruned unless leaf values are bounded. With leaves $\le U$, after seeing probability mass $q$, the value is $\le \sum_{\text{seen}} p_i v_i + (1-q)U$; prune when that is $\le\alpha$ of the MAX parent.
- Minimax against a suboptimal opponent still gets *at least* the minimax value. Expectimax against a true adversary can do much worse than the minimax value.
- Expectimax computes an action for the current state only; it does not produce a whole policy. (MDPs will.)
</div>

## 7.5 What do the numbers at the leaves mean? Utilities and lotteries

Here's a question that sounds philosophical but has a sharp answer. If I double every leaf in a game tree,
does the best move change? What if I square every leaf? Or cube it?

For minimax the answer is: none of them change anything, as long as the transformation keeps the order
(bigger stays bigger). Minimax only ever *compares* numbers. Expectimax *averages* numbers, and an average
cares about how far apart they are, not just which is bigger.

```python
def best_root_child(node):
    kind, kids = node
    vals = [value(c) for c in kids]
    return vals.index(max(vals))

def transform(node, f):
    if not isinstance(node, tuple):
        return f(node)
    kind, kids = node
    if kind == "chance":
        return (kind, [(p, transform(c, f)) for p, c in kids])
    return (kind, [transform(c, f) for c in kids])

leaves = [[0, 40], [25, 25]]                   # a gamble versus a sure thing
games = {"minimax": ("max", [("min", l) for l in leaves]),
         "expectimax": ("max", [uniform(l) for l in leaves])}
fs = {"x": lambda x: x, "2x+5 (pos. affine)": lambda x: 2 * x + 5,
      "x^3 (monotone)": lambda x: x ** 3, "x^2 (monotone on x>=0)": lambda x: x ** 2}
for gname, g in games.items():
    picks = {fname: ["gamble", "sure"][best_root_child(transform(g, f))] for fname, f in fs.items()}
    print(f"{gname:10s}", picks)
```

```text
minimax    {'x': 'sure', '2x+5 (pos. affine)': 'sure', 'x^3 (monotone)': 'sure', 'x^2 (monotone on x>=0)': 'sure'}
expectimax {'x': 'sure', '2x+5 (pos. affine)': 'sure', 'x^3 (monotone)': 'gamble', 'x^2 (monotone on x>=0)': 'gamble'}
```

### What just happened

Minimax picked the sure thing under every transform: the gamble's worst case (0) is below 25 no matter how
you stretch the axis. Expectimax picked the sure thing (25 > 20) for $x$ and for $2x+5$, but squaring or
cubing the leaves blew up the 40 more than the 25 and flipped it to the gamble. So:

- Minimax: any **monotone** (order-preserving) transform of the leaves leaves the decision unchanged.
- Expectimax: only **positive affine** transforms $aU+b$ with $a>0$ are guaranteed safe.

This connects to a classic idea from economics. A **lottery** $[p, A;\ 1-p, B]$ is a gamble that gives
$A$ with probability $p$ and $B$ otherwise. A rational agent with utility function $U$ values it at
$pU(A)+(1-p)U(B)$. Money is not utility: most people would take \$40 for sure over a coin flip for \$0 or
\$100, even though the flip averages \$50.

```python
U = math.sqrt                                             # a concave utility of money
lottery = [(0.5, 0), (0.5, 100)]
eu = sum(p * U(x) for p, x in lottery)
print(f"expected money {sum(p * x for p, x in lottery):.0f}, expected utility {eu:.2f}, "
      f"sure $40 utility {U(40):.2f}")
print(f"certainty equivalent (sure amount worth the same as the lottery): ${eu ** 2:.0f}")
```

```text
expected money 50, expected utility 5.00, sure $40 utility 6.32
certainty equivalent (sure amount worth the same as the lottery): $25
```

With $U(x)=\sqrt{x}$ the lottery is worth only as much as \$25 for sure, so \$40 for sure is better. A
concave utility means **risk-averse**: the second hundred dollars helps you less than the first. A convex
utility means risk-seeking, and a straight line means risk-neutral. Insurance companies make money exactly
because their customers are risk-averse and they (with many independent policies) are nearly risk-neutral.

<div class="algo" markdown="1">
**Algorithm card — Utilities**

$$U([p, A;\ 1-p, B]) = p\,U(A) + (1-p)\,U(B)$$

- Minimax decisions are invariant under any strictly increasing transform of the leaves.
- Expectimax decisions are invariant only under $U' = aU + b$, $a>0$.
- Concave $U$ ⇒ risk-averse; linear ⇒ risk-neutral; convex ⇒ risk-seeking.
</div>

<div class="world" markdown="1">
**Out in the world**

- **Insurance and finance** — expected-utility theory with concave utilities is the textbook model of why people buy insurance and diversify portfolios.
- **Reward design for robots** — scaling a reward by a positive constant is safe for expected-value planners; applying a nonlinear squash (for example clipping rewards, as DQN did for Atari scores) can change which risks the agent takes.
</div>

## 7.6 Games that are not zero-sum

So far one player's gain was the other's loss. Many real games are not like that: three players, or two
players who both prefer some outcomes. The generalization is natural. Each leaf holds a **vector** of
utilities, one per player. At each node, the player to move picks the child whose vector is best *in
their own component*.

```python
def vector_minimax(node, player, n_players):
    """Leaves are tuples of utilities; internal nodes are lists. Players move in turn 0,1,2,..."""
    if isinstance(node, tuple):
        return node
    kids = [vector_minimax(c, (player + 1) % n_players, n_players) for c in node]
    return max(kids, key=lambda u: u[player])     # this player maximizes its OWN entry

# The lecture's three-player tree: player 0 at the root, then 1, then 2 above the leaves.
tree3 = [[[(1,6,6), (7,1,2)], [(6,1,2), (7,2,1)]],
         [[(5,1,7), (1,5,2)], [(7,7,1), (5,2,5)]]]
print("player 2's choices:", [vector_minimax(n, 2, 3) for half in tree3 for n in half])
print("player 1's choices:", [vector_minimax(half, 1, 3) for half in tree3])
print("root value:", vector_minimax(tree3, 0, 3))
```

```text
player 2's choices: [(1, 6, 6), (6, 1, 2), (5, 1, 7), (5, 2, 5)]
player 1's choices: [(1, 6, 6), (5, 2, 5)]
root value: (5, 2, 5)
```

Look at the root. Player 0 ends up with 5, even though there is a leaf $(7,7,1)$ where players 0 and 1
would both be happier. Player 2 refuses to go there, because it gets only 1. Cooperation and competition
emerge from each player's selfish choices. Ordinary alpha-beta does not apply: there is no single number
that one player raises and the other lowers. You can only prune when the chooser already has the maximum
possible score in its own component, since nothing can beat that.

<div class="algo" markdown="1">
**Algorithm card — Multi-player / non-zero-sum games**

1. Leaves store utility vectors $(u_1,\dots,u_n)$.
2. At a node where player $i$ moves, return the child vector with the largest $u_i$ (use the stated tie-break; e.g. prefer a larger own-minus-other difference).
3. Zero-sum two-player minimax is the special case $u_2 = -u_1$.

Pruning: only when the mover has already reached the maximum possible value of its own component.
</div>

<div class="world" markdown="1">
**Out in the world**

- **Multi-player board games** (Diplomacy, Settlers-style games) — AI players reason about each opponent's own goals; Meta's CICERO for Diplomacy combined such strategic reasoning with language.
- **Autonomous driving interactions** — merging cars are not zero-sum: both prefer "no collision", so planners model the other driver's own utility rather than a pure adversary.
</div>

## 7.7 Monte Carlo tree search: let random games do the thinking

Alpha-beta in chess reaches depth 8 in about $35^4\approx 1.5$ million leaves. Go has around 250–300 legal
moves per turn; $300^4$ is about 8 billion. Worse, nobody could write a good evaluation function for Go.
The pieces don't have values the way chess pieces do. So for decades Go programs were weak.

The breakthrough idea sounds almost silly. To estimate how good a position is, *play it out at random* to
the end, many times, and count how often you win. These random play-outs are called **rollouts**. Random
play is terrible play, but a position where you win 65% of random games really is usually better than one
where you win 39%. Then add a second idea: don't spend rollouts evenly. Spend more on moves that look
promising, but keep spending a little on moves you know little about, because your estimate of them might
be wrong. The formula that balances these is **UCB1**:

$$\mathrm{UCB1}(n) = \frac{U(n)}{N(n)} + C\sqrt{\frac{\ln N(\mathrm{parent}(n))}{N(n)}}$$

The first term is the win rate (exploit); the second is an exploration bonus that is large for rarely
tried children.

```python
class Node:
    def __init__(self, board, parent=None, move=None):
        self.board, self.parent, self.move = board, parent, move
        self.children = []
        self.untried = [] if terminal(board) else [i for i, _ in successors(board)]
        self.N = 0          # rollouts through this node
        self.U = 0.0        # total reward, from the view of the player who MOVED INTO this node

    def ucb1(self, C):
        return self.U / self.N + C * math.sqrt(math.log(self.parent.N) / self.N)

def rollout(b, rng):
    while not terminal(b):                     # random play to the end of the game
        b = rng.choice(successors(b))[1]
    return utility(b)

def mcts(root_board, iterations, rng, C=math.sqrt(2)):
    root = Node(root_board)
    for _ in range(iterations):
        node = root
        # 1. Selection: descend by UCB1 while the node is fully expanded.
        while not node.untried and node.children:
            node = max(node.children, key=lambda c: c.ucb1(C))
        # 2. Expansion: add one new child.
        if node.untried:
            i = node.untried.pop(rng.randrange(len(node.untried)))
            b = node.board[:i] + to_move(node.board) + node.board[i+1:]
            node.children.append(Node(b, node, i))
            node = node.children[-1]
        # 3. Simulation: random rollout from the new node.
        result = rollout(node.board, rng)      # +1 x wins, -1 o wins, 0 draw
        # 4. Backpropagation: credit each node from the view of the player who moved into it.
        while node is not None:
            node.N += 1
            if node.parent is not None:
                mover = to_move(node.parent.board)
                node.U += {1: 1.0, 0: 0.5, -1: 0.0}[result if mover == "x" else -result]
            node = node.parent
    return root

def show(b):
    return "\n".join(" " + " | ".join(c if c != " " else str(r * 3 + k) for k, c in enumerate(b[r*3:r*3+3])) for r in range(3))

board = "xox" + " o " + "   "          # x to move; o threatens the middle column
print(show(board))
root = mcts(board, 3000, random.Random(0))
for c in sorted(root.children, key=lambda c: -c.N):
    print(f"move {c.move}: visits {c.N:4d}  avg score for x {c.U / c.N:.2f}  minimax value {mm_value(c.board):+d}")
print("MCTS plays the most-visited move:", max(root.children, key=lambda c: c.N).move)
```

```text
 x | o | x
 3 | o | 5
 6 | 7 | 8
move 7: visits 2608  avg score for x 0.50  minimax value +0
move 3: visits  104  avg score for x 0.18  minimax value -1
move 5: visits  103  avg score for x 0.18  minimax value -1
move 8: visits   96  avg score for x 0.17  minimax value -1
move 6: visits   89  avg score for x 0.15  minimax value -1
MCTS plays the most-visited move: 7
```

### What just happened

o has two in the middle column, so x must play square 7 or lose. Nobody told MCTS that. It simply noticed,
through random play-outs, that every other move led to lots of losses, so UCB1 kept steering rollouts
toward square 7, and that is where almost all of the 3000 visits went. The minimax column confirms it: 7
is the only move that does not lose. (The "avg score" counts a win as 1 and a draw as 0.5.) Notice the
scores for the bad moves are not zero; random play from those positions sometimes lets x escape, because
random o sometimes forgets to win. That's the
noise of rollouts. More rollouts and the deeper tree built by selection wash it out: as $N\to\infty$, the
UCB-based tree search (called UCT) picks the minimax move.

Two bookkeeping details are easy to get wrong. Each node's $U$ counts wins *for the player who moved into
that node*, so that every parent can simply pick the child with the highest UCB1. And at the end we play
the **most visited** child, not the one with the highest win rate: a child with 1 visit and 1 win has a
win rate of 100%, but we barely know anything about it.

<div class="algo" markdown="1">
**Algorithm card — Monte Carlo tree search (UCT)**

Repeat until out of time:

1. **Selection:** from the root, repeatedly pick the child maximizing UCB1 until reaching a node with untried moves (or a terminal).
2. **Expansion:** add one new child $c$.
3. **Simulation:** play a rollout from $c$ to the end with a fast (random) policy.
4. **Backpropagation:** for every node on the path, $N \mathrel{+}= 1$ and $U \mathrel{+}=$ result from the viewpoint of the player who moved into it.

$$\mathrm{UCB1}(n)=\frac{U(n)}{N(n)}+C\sqrt{\frac{\ln N(\mathrm{parent})}{N(n)}},\qquad C\approx\sqrt2$$

Finally play the child with the largest $N$. Cost depends on the number of rollouts, not directly on $b$ or $m$; no evaluation function needed; anytime.
</div>

<div class="world" markdown="1">
**Out in the world**

- **AlphaGo (DeepMind, 2016)** — MCTS whose rollouts and node values were guided by neural networks trained on expert games and self-play; it beat Lee Sedol 4–1. The famous "move 37" was one human experts first called a mistake.
- **AlphaZero / MuZero** — the same MCTS skeleton with learned value and policy networks, mastering chess, shogi and Go from self-play.
- **Planning under uncertainty for robots** — Project 2 in this course uses MCTS to plan a rescue robot's moves around a spreading fire, where it can hedge bets better than a determinized planner.
</div>

<div class="trap" markdown="1">
**Watch out (exam traps)**

- In UCB1, $N$ under the log is the *parent's* visits; $n_j$ in the denominator is the *child's* visits. The first term exploits, the second explores.
- Backpropagate each node's wins from the viewpoint of the player who moved into it (for zero-sum: if MIN wins 2 of 6, MAX wins the other 4).
- Play the most-visited child at the end.
- MCTS is a Monte Carlo (sampling) method: answers improve with more rollouts, and are random for any finite number.
</div>

## The whole chapter on one napkin

- **Minimax**: MAX takes the max, MIN takes the min, values flow up. $O(b^m)$ time, $O(bm)$ space. It guarantees at least the minimax value against *any* opponent.
- **Alpha-beta**: $\alpha$ = MAX's floor, $\beta$ = MIN's ceiling; prune when $\alpha\ge\beta$. Same root value, far fewer nodes; perfect ordering gives $O(b^{m/2})$, twice the depth.
- **Depth limits** need an evaluation function; the play is only as good as the guess at the frontier.
- **Expectimax**: chance nodes average. Optimal for your probability model and dangerous if the world is really adversarial. Prune only with bounded leaves.
- **Transforms**: minimax cares only about order (any monotone transform is fine); expectimax cares about magnitudes (only $aU+b$, $a>0$).
- **Lotteries**: $U([p,A;1-p,B])=pU(A)+(1-p)U(B)$; concave utility means risk-averse.
- **Non-zero-sum**: vector payoffs, each player maximizes its own entry; no ordinary alpha-beta.
- **MCTS**: selection by UCB1, expansion, random simulation, backpropagation; play the most-visited move. No evaluation function needed, and it converges to minimax.
