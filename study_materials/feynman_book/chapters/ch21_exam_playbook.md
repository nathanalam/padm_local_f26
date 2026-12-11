# Chapter 21 — Final Prep IV: The Exam-Day Playbook

You have now worked two whole exams in code. This last chapter is short, and it is about something
different: not *what* to know, but *how to spend three hours* with what you know. I used to tell students
that an exam is an experiment on yourself. You can design it well or badly. A good experimenter decides in
advance what to measure, where the time goes, and what to do when something unexpected shows up.

## Where do the points actually live?

Let's not guess. Let's count. Here are the point values from the two finals you have, the Fall 2024 final and
the practice final, grouped by the part of the course they come from.

```python
from collections import defaultdict

# (topic as printed on the exam, points, which unit of the course it belongs to)
fall_2024 = [
    ("Search", 7, "search & planning"), ("Games", 10, "search & planning"),
    ("Path Planning", 12, "search & planning"), ("MDPs", 12, "MDPs & RL"),
    ("RL", 10, "MDPs & RL"), ("Bayes Nets", 8, "probability"),
    ("Logic", 17, "logic & CSP"), ("Classical Planning", 14, "search & planning"),
    ("Naive Bayes and Perceptron", 12, "machine learning"),
    ("ML Neural Networks", 16, "machine learning"),
]
practice = [
    ("Search", 12, "search & planning"), ("Path Planning", 12, "search & planning"),
    ("MDPs", 13, "MDPs & RL"), ("RL", 14, "MDPs & RL"), ("Games", 10, "search & planning"),
    ("Probabilistic Inference", 14, "probability"), ("HMMs", 16, "probability"),
    ("ML text", 10, "machine learning"), ("ML Pac-ML", 14, "machine learning"),
    ("Q-Learning", 16, "MDPs & RL"), ("Bayes Nets", 15, "probability"),
    ("HMMs", 14, "probability"), ("RL Blackjack", 18, "MDPs & RL"),
    ("Probabilistic Inference", 15, "probability"),
]

def share_by_unit(exam):
    total = sum(p for _, p, _ in exam)
    by = defaultdict(int)
    for _, p, unit in exam:
        by[unit] += p
    return {u: 100 * p / total for u, p in by.items()}, total

units = ["search & planning", "logic & CSP", "MDPs & RL", "probability", "machine learning"]
f24, t1 = share_by_unit(fall_2024)
pr, t2 = share_by_unit(practice)
print(f"{'unit':<18}{'F24 %':>8}{'practice %':>12}{'average %':>11}")
for u in units:
    a, b = f24.get(u, 0), pr.get(u, 0)
    print(f"{u:<18}{a:>8.1f}{b:>12.1f}{(a + b) / 2:>11.1f}")
print(f"totals: F24 = {t1} points, practice set = {t2} points")
```

```text
unit                 F24 %  practice %  average %
search & planning     36.4        17.6       27.0
logic & CSP           14.4         0.0        7.2
MDPs & RL             18.6        31.6       25.1
probability            6.8        38.3       22.6
machine learning      23.7        12.4       18.1
totals: F24 = 118 points, practice set = 193 points
```

## What just happened

Two lessons come out of that little table.

First, **no unit is safe to skip.** Logic and CSPs are the smallest unit (the practice set has none at all),
yet logic was the single biggest question on the Fall 2024 final, at 17 points. Every other unit averages a
fifth to a quarter of the points. The practice set leans hard on probability (Bayes nets, inference, HMMs);
the Fall 2024 final leaned on search, planning and logic. Your final can lean either way, so the second half
of the course (Chapters 8 to 16) deserves at least half of your remaining study time.

Second, notice that the practice set is 193 points while a real final is about 118. The practice set says
so itself: it is "far too long for the final". So the real exam gives you roughly **1.5 minutes per point**
if it is three hours long. A 12-point question is an 18-minute question. When you pass that budget, write
what you have, flag it, and move on.

<div class="algo" markdown="1">
**Algorithm card — the time budget**

1. Minutes available $\div$ total points $=$ minutes per point (about 1.5 for 180 min / 118 pts).
2. On the first pass, do every question in order but *stop* at $1\times$ its budget.
3. Second pass: return to flagged questions, highest points-remaining first.
4. Last 10 minutes: check every T/F and "select all" box; an unanswered box is a sure zero.
</div>

## The first five minutes

Before you write anything, flip through the whole exam. You are looking for three kinds of question:

- **Mechanical** (run an algorithm by hand): a search trace, alpha-beta pruning, value iteration steps,
  a Q-learning update, variable elimination, a forward-algorithm step, a perceptron update. These are
  the cheapest points in the room. You have a recipe on your cheat sheet; just execute it carefully.
- **Modeling** (state spaces, PDDL, CSP formulation, Bayes-net structure, "how many parameters"): these
  reward slowing down. Write the variables down *explicitly* before you count anything.
- **Conceptual true/false** ("A* tree search with an admissible heuristic is optimal"): fast, but they're
  where the traps live. Every trap box in this book exists because the course tests that exact sentence.

Do the mechanical ones first if you feel nervous. A finished trace in the first twenty minutes is the best
cure for nerves I know of.

## Sixty-second recipes for the mechanical questions

These are the hand-trace recipes, one line each, with the chapter where the code lives. If you can say each
line aloud and know *why* it's true, you are ready.

| Question type | The recipe | Chapter |
|---|---|---|
| BFS / DFS / UCS / A* trace | Keep the frontier written out; goal-test on **pop** for UCS/A*; break ties as the question says | 1, 2 |
| Admissible / consistent? | Admissible: $h \le h^*$ everywhere. Consistent: $h(a) - h(b) \le c(a,b)$ on every edge | 2 |
| State-space size | Product of the number of values of each state variable; drop variables that never change | 1 |
| RRT / PRM / C-space | DOF = number of numbers you need to fix the robot; obstacles grow by the robot's shape | 3 |
| Entailment / DPLL / resolution | To show $KB \models \alpha$, show $KB \wedge \neg\alpha$ unsatisfiable | 4 |
| CSP | MRV picks the variable, LCV orders its values; arc $X\to Y$ prunes $X$; requeue arcs *into* $X$ | 5 |
| Planning graph / $h_{add}$ / $h_{max}$ | Ignore delete lists; level of a fact = first layer it appears in | 6 |
| Alpha-beta | Pass $(\alpha,\beta)$ down; prune on *equality* in this course: MAX stops at $v\ge\beta$, MIN at $v\le\alpha$ | 7 |
| Value iteration | $V_{k+1}(s)=\max_a \sum_{s'}T(s,a,s')[R+\gamma V_k(s')]$, synchronous, from $V_0=0$ | 8 |
| TD / Q-learning update | $\text{new} = (1-\alpha)\,\text{old} + \alpha\,\text{sample}$; sample uses $\max_{a'}$ for Q-learning | 9 |
| Independence | d-separation: chain/fork blocked by observed middle; collider *opened* by observing it or a descendant | 10 |
| Variable elimination | Join all factors mentioning the variable, sum it out; its table size is the product of the remaining domain sizes | 10 |
| Likelihood weighting | Fix evidence, sample the rest top-down, weight $=\prod P(e_i \mid \text{parents})$ | 11 |
| Forward algorithm / particle filter | Elapse time (sum over $T$), then observe (multiply by emission), then normalize | 12 |
| Naive Bayes | $P(y)\prod_i P(x_i\mid y)$, compare, normalize; Laplace: $(c+k)/(N+k\,\lvert X\rvert)$ | 13 |
| Perceptron | If wrong: $w \leftarrow w + y^* f$ (binary) or $w_{y^*} \mathrel{+}= f$, $w_{\hat y} \mathrel{-}= f$ | 14 |
| Logistic / NN gradient | Chain rule along the graph; count parameters as (in $+1$) $\times$ out per layer | 15, 16 |

<div class="trap" markdown="1">
**Watch out (the traps that cost the most points on past finals)**

- Goal-testing on push instead of pop for UCS/A*: it breaks optimality.
- Forgetting that *consistent implies admissible* but not the other way round.
- Writing $\gamma^k$ in a Q-learning sample: the sample is $r + \gamma \max_{a'} Q(s',a')$, one step.
- Treating "Q-learning converges to optimal" as needing optimal actions: it is *off-policy*; it needs
  enough exploration and a suitably decaying learning rate, not a good behaviour policy.
- In a Bayes net, observing a common *effect* makes its causes dependent.
- Forgetting to normalize at the end (and normalizing too early in likelihood weighting).
- Counting CPT parameters: each row has $|X|-1$ free numbers, not $|X|$.
</div>

## The last five days

Today is Friday, December 11; the final is Wednesday, December 16. Here is a plan that I'd defend in
front of any teacher.

1. **Friday–Saturday:** Chapters 18–20. Do each problem *on paper first*, then compare with the code.
   The code is your answer key that never gets tired.
2. **Sunday:** Re-read only the trap boxes and napkin sections of Chapters 1–17. Anything that surprises
   you goes onto your cheat sheet, page 3 or 4, in your own words.
3. **Monday:** One timed run of the Fall 2024 final (or a mixed set of practice problems), 1.5 minutes per
   point, closed book except the cheat sheet. Mark every place you hesitated.
4. **Tuesday:** Only the hesitation list. Then stop early and sleep. A tired brain makes arithmetic errors,
   and arithmetic errors are most of the lost points on a mechanical exam.
5. **Wednesday:** Two sheets, calculator, timer, pencils. Read the whole exam first.

## The whole chapter on one napkin

- Search/planning, MDPs/RL, probability and ML each average a fifth to a quarter of the points; logic was F24's biggest single question.
- Budget about 1.5 minutes per point; stop at the budget, flag, move on, come back.
- Skim the whole exam first; bank the mechanical traces early.
- For modeling questions, write the variables down before counting anything.
- The trap boxes are the T/F questions. Re-read them the night before.
- Normalize at the end; goal-test on pop; requeue arcs into the variable you pruned.
- Practice on paper, check with the code.
- Sleep. It is the cheapest score improvement there is.
