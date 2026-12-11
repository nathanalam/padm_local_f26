"""Runnable code for ch07_games of the PADM Feynman-style book.
All code blocks from the chapter, in order. Run: python ch07_games.py"""
# ---- block 1 ----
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


# ---- block 2 ----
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


# ---- block 3 ----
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


# ---- block 4 ----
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


# ---- block 5 ----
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


# ---- block 6 ----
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


# ---- block 7 ----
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


# ---- block 8 ----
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


# ---- block 9 ----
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


# ---- block 10 ----
U = math.sqrt                                             # a concave utility of money
lottery = [(0.5, 0), (0.5, 100)]
eu = sum(p * U(x) for p, x in lottery)
print(f"expected money {sum(p * x for p, x in lottery):.0f}, expected utility {eu:.2f}, "
      f"sure $40 utility {U(40):.2f}")
print(f"certainty equivalent (sure amount worth the same as the lottery): ${eu ** 2:.0f}")


# ---- block 11 ----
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


# ---- block 12 ----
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


# ---- block 13 ----
PACMAN = [[2, 8, 10], [0, 9], [3, 4, 7], [1, 6]]
pac_leaves = [x for kid in PACMAN for x in kid]           # A..J, all values distinct
print('X, Y, Z, Q =', [minimax(kid, False, {'leaves': 0}) for kid in PACMAN],
      ' root =', minimax(PACMAN, True, {'leaves': 0}))
pac_stats = {'seen': []}
alphabeta(PACMAN, True, -math.inf, math.inf, pac_stats)
print('pruned leaves:', [name for name, v in zip('ABCDEFGHIJ', pac_leaves) if v not in pac_stats['seen']])


# ---- block 14 ----
def unsure(x, q, shift=5):
    """A leaf from the faulty evaluator: true value x (prob 1-q) or x - shift (prob q)."""
    return ("chance", [(1 - q, x), (q, x - shift)])

seen_tree = ("max", [("min", [2, 8]), ("min", [0])])
for q in (0.5, 0.2):
    chance_tree = transform(seen_tree, lambda x: unsure(x, q))      # leaves become chance nodes
    flat_tree = transform(seen_tree, lambda x: value(unsure(x, q)))  # leaves become expectations
    print(f"q={q}: new leaf values {sorted(x - s for x in (2, 8, 0) for s in (0, 5))}")
    print(f"       replace 0, 2, 8 by {[round(value(unsure(x, q)), 2) for x in (0, 2, 8)]}; "
          f"root {round(value(chance_tree), 2)} vs {round(value(flat_tree), 2)}; "
          f"best move {best_root_child(chance_tree)} (original tree: {best_root_child(seen_tree)})")


# ---- block 15 ----
from fractions import Fraction
from itertools import product

def leaf(name, v):
    return ("leaf", name, v)

def bounded_search(node, alpha, beta, lo, hi, seen):
    """Value of a labeled tree, pruning with alpha/beta AND the leaf bounds [lo, hi].
    Strict tests: never prune on equality. Appends every visited node's name to `seen`."""
    kind, name, body = node
    seen.append(name)
    if kind == "leaf":
        return body
    if kind in ("max", "min"):
        v = -math.inf if kind == "max" else math.inf
        for kid in body:
            x = bounded_search(kid, alpha, beta, lo, hi, seen)
            if kind == "max":
                v = max(v, x)
                if v > beta: return v
                alpha = max(alpha, v)
            else:
                v = min(v, x)
                if v < alpha: return v
                beta = min(beta, v)
        return v
    if kind == "chance":
        total, rest = 0, 1                       # rest = probability of children not yet seen
        for p, kid in body:
            rest -= p
            # This child only matters if it can lift the average above alpha or below beta,
            # even when every unseen sibling is as extreme as possible.
            a_k = (alpha - total - rest * hi) / p
            b_k = (beta - total - rest * lo) / p
            total += p * bounded_search(kid, a_k, b_k, lo, hi, seen)
            if total + rest * hi < alpha: return total + rest * hi     # can't reach alpha
            if total + rest * lo > beta: return total + rest * lo      # can't get below beta
        return total
    vals, mid = [], len(body) // 2               # "median": the middle child's value
    for kid in body:
        vals.append(bounded_search(kid, -math.inf, math.inf, lo, hi, seen))
        missing = len(body) - len(vals)
        upper = sorted(vals + [hi] * missing)[mid]   # best case for the unseen children
        lower = sorted(vals + [lo] * missing)[mid]   # worst case
        if upper < alpha: return upper
        if lower > beta: return lower
    return sorted(vals)[mid]

def exp_tree(leaves, p):
    """MAX over chance nodes M, N; each has two MIN children over two leaves (named A..H)."""
    names, kids = iter("ABCDEFGH"), []
    for c, cname in enumerate("MN"):
        mins = [("min", f"{cname}{k + 1}", [leaf(next(names), leaves[4 * c + 2 * k + j]) for j in range(2)])
                for k in range(2)]
        kids.append(("chance", cname, [(p, mins[0]), (1 - p, mins[1])]))
    return ("max", "root", kids)

def all_names(node):
    return [node[1]] + ([] if node[0] == "leaf" else
                        [n for kid in node[2] for n in all_names(kid[1] if node[0] == "chance" else kid)])

def pruned(tree, lo=0, hi=10):
    seen = []
    v = bounded_search(tree, -math.inf, math.inf, lo, hi, seen)
    return v, [n for n in all_names(tree) if n not in seen]

p8 = Fraction(4, 5)
t = exp_tree([5, 3, 9, 10, 5, 0, 8, 5], p8)
print("(a) M =", float(bounded_search(t[2][0], -math.inf, math.inf, 0, 10, [])),
      " N =", float(bounded_search(t[2][1], -math.inf, math.inf, 0, 10, [])),
      " root =", float(pruned(t)[0]))
print("(b) pruned:", pruned(t)[1])
most = max(len(pruned(exp_tree(ls, p8))[1]) for ls in product((0, 5, 10), repeat=8))
example = next(ls for ls in product((10, 5, 0), repeat=8) if len(pruned(exp_tree(ls, p8))[1]) == most)
print("(c) most nodes ever pruned:", most, " e.g. leaves", example, "->", pruned(exp_tree(example, p8))[1])
for p in [Fraction(1, 5), Fraction(3, 10), Fraction(1, 3), Fraction(7, 20), Fraction(1, 2), Fraction(9, 10)]:
    v, gone = pruned(exp_tree([5, 3, 9, 10, 1, 0, 8, 5], p))
    print(f"(d) p={str(p):5s} M={float(3 * p + 9 * (1 - p)):.2f}  N can reach {float(p * 1 + (1 - p) * 10):.2f}"
          f"  pruned leaves: {[n for n in gone if n in 'ABCDEFGH']}")


# ---- block 16 ----
def median_tree(X, Y):
    groups = [("A", 10, "B", 5, "C", X), ("D", 0, "E", 6, "F", 8),
              ("G", 5, "H", 0, "I", 9), ("J", 6, "K", Y, "L", 7)]
    return ("max", "root", [("median", f"P{k + 1}", [leaf(g[i], g[i + 1]) for i in (0, 2, 4)])
                            for k, g in enumerate(groups)])

def median_leaves_pruned(X, Y):
    v, gone = pruned(median_tree(X, Y))
    return v, [n for n in gone if len(n) == 1]

print("(a) X=1, Y=2: root =", median_leaves_pruned(1, 2)[0])
runs = {(X, Y): median_leaves_pruned(X, Y) for X in range(11) for Y in range(11)}
print("(b) possible root values:", sorted({v for v, _ in runs.values()}))
always = set.intersection(*(set(g) for _, g in runs.values()))
print("(c) pruned for every X, Y:", sorted(always))
most = max(len(g) for _, g in runs.values())
winners = [xy for xy, (_, g) in runs.items() if len(g) == most]
print(f"(d) most leaves pruned: {most}, namely {sorted(runs[winners[0]][1])}")
print("    X values that allow it:", sorted({X for X, _ in winners}))
print("    Y values that allow it:", sorted({Y for _, Y in winners}))
