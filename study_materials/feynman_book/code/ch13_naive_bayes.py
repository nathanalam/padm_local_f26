"""Runnable code for ch13_naive_bayes of the PADM Feynman-style book.
All code blocks from the chapter, in order. Run: python ch13_naive_bayes.py"""
# ---- block 1 ----
import math
import random
from collections import defaultdict
import numpy as np

# A tiny SMS corpus, already cleaned (lowercase, no punctuation), like PS10's SMS_data.
TRAIN = [
    ("spam", "free entry to win a cash prize text win to 80086"),
    ("spam", "urgent you have won a 1000 cash prize call now"),
    ("spam", "congratulations you won a free holiday claim now"),
    ("spam", "free ringtone text tone to 87121 now"),
    ("spam", "claim your free prize call 09061 now"),
    ("spam", "you have been selected to receive a cash award call now"),
    ("spam", "win a brand new phone text yes to 80488"),
    ("spam", "urgent your mobile number has won a prize claim today"),
    ("ham",  "are you free for lunch today"),
    ("ham",  "i will call you later tonight"),
    ("ham",  "ok see you at home"),
    ("ham",  "can you pick up milk on the way home"),
    ("ham",  "sorry i am running late"),
    ("ham",  "did you finish the problem set"),
    ("ham",  "lets meet at the library at noon"),
    ("ham",  "thanks for dinner last night"),
    ("ham",  "call me when you get home"),
    ("ham",  "what time is the lecture tomorrow"),
    ("ham",  "happy birthday hope you have a great day"),
    ("ham",  "i am going to sleep now see you tomorrow"),
]
# Held-out data: used ONLY to choose hyperparameters (like the smoothing k).
HELD_OUT = [
    ("spam", "you won a free cash prize text now"),
    ("spam", "claim your award call 09061 today"),
    ("spam", "free phone for you text win now"),
    ("ham",  "see you at lunch tomorrow"),
    ("ham",  "i won the game today see you at home"),
    ("ham",  "running late call you soon"),
]
# Test data: touched exactly ONCE, at the very end. Never peek!
TEST = [
    ("spam", "urgent claim your cash prize now"),
    ("spam", "win a free ringtone text yes now"),
    ("spam", "you have won a holiday call to claim"),
    ("ham",  "are you home for dinner tonight"),
    ("ham",  "did you get the milk"),
    ("ham",  "see you at the lecture today"),
]

for name, data in [("train", TRAIN), ("held-out", HELD_OUT), ("test", TEST)]:
    n_spam = sum(1 for y, _ in data if y == "spam")
    print(f"{name:9s}: {len(data):2d} messages ({n_spam} spam, {len(data) - n_spam} ham)")


# ---- block 2 ----
def naive_bayes_posterior(prior, likelihoods, evidence):
    """prior[y] = P(y); likelihoods[y][i][value] = P(F_i = value | y).
    Returns the joint P(y, evidence) and the normalized posterior P(y | evidence)."""
    joint = {}
    for y in prior:
        p = prior[y]
        for i, value in enumerate(evidence):
            p *= likelihoods[y][i][value]          # the "naive" product
        joint[y] = p
    total = sum(joint.values())                    # P(evidence), by summing out y
    return joint, {y: joint[y] / total for y in joint}

prior = {"spam": 0.4, "ham": 0.6}
likelihoods = {
    "spam": [{"yes": 0.1, "no": 0.9}, {0: 0.75, 1: 0.12, 2: 0.13}],
    "ham":  [{"yes": 0.7, "no": 0.3}, {0: 0.85, 1: 0.07, 2: 0.08}],
}
joint, post = naive_bayes_posterior(prior, likelihoods, evidence=("yes", 1))
for y in prior:
    print(f"P({y:4s}, F1=yes, F2=1) = {joint[y]:.4f}   ->   P({y:4s} | evidence) = {post[y]:.2f}")


# ---- block 3 ----
def likelihood(theta, n_red, n_blue):
    # P(observed draws | theta): each red has prob theta, each blue has prob 1 - theta
    return theta ** n_red * (1 - theta) ** n_blue

thetas = np.linspace(0, 1, 100001)
for n_red, n_blue in [(2, 1), (7, 3), (1, 4)]:
    best = thetas[np.argmax(likelihood(thetas, n_red, n_blue))]
    print(f"saw {n_red} red, {n_blue} blue -> argmax theta = {best:.4f}   "
          f"count estimate = {n_red / (n_red + n_blue):.4f}")


# ---- block 4 ----
def get_counts(messages):
    """word -> number of messages the word occurs in (each message counts a word at most once)."""
    counts = defaultdict(int)
    for message in messages:
        for word in set(message.split()):
            counts[word] += 1
    return counts

def get_log_probabilities(messages, k):
    """word -> log of the Laplace-smoothed fraction of messages containing the word.
    A word occurs or not (2 outcomes), so we add k to the count and 2k to the total."""
    counts = get_counts(messages)
    n = len(messages)
    def log_prob(count):
        with np.errstate(divide="ignore"):         # k = 0 and count = 0 gives log(0) = -inf
            return float(np.log(count + k) - np.log(n + 2 * k))
    unseen = log_prob(0)
    log_probs = defaultdict(lambda: unseen)        # never-seen words get the count-0 value
    for word, count in counts.items():
        log_probs[word] = log_prob(count)
    return log_probs

def learn_distributions(messages_by_category, k):
    """messages_by_category = [spam_messages, ham_messages].
    Returns ([log P(w|spam), log P(w|ham)], [log P(spam), log P(ham)])."""
    total = sum(len(m) for m in messages_by_category)
    log_probs = [get_log_probabilities(m, k) for m in messages_by_category]
    log_prior = [math.log(len(m) / total) for m in messages_by_category]
    return log_probs, log_prior

def split_by_label(data):
    return ([m for y, m in data if y == "spam"], [m for y, m in data if y == "ham"])

spam_train, ham_train = split_by_label(TRAIN)
log_probs, log_prior = learn_distributions([spam_train, ham_train], k=0)
for word in ["free", "now", "you", "home", "prize"]:
    ps, ph = math.exp(log_probs[0][word]), math.exp(log_probs[1][word])
    print(f"{word:6s} P(w|spam) = {ps:.3f}   P(w|ham) = {ph:.3f}")
print(f"prior   P(spam) = {math.exp(log_prior[0]):.3f}   P(ham) = {math.exp(log_prior[1]):.3f}")


# ---- block 5 ----
probs = [0.001] * 120                      # 120 words, each with probability 1/1000
product = 1.0
for p in probs:
    product *= p
log_sum = sum(math.log(p) for p in probs)
print("product of probabilities :", product)
print("sum of log-probabilities :", round(log_sum, 2))


# ---- block 6 ----
def classify_message(message, log_probs, log_prior):
    """MAP rule in log space. Returns 'spam' or 'ham'."""
    words = set(message.split())
    scores = [log_prior[c] + sum(log_probs[c][w] for w in words) for c in (0, 1)]
    return "spam" if scores[0] > scores[1] else "ham"

def accuracy(data, log_probs, log_prior):
    hits = sum(classify_message(m, log_probs, log_prior) == y for y, m in data)
    return hits / len(data)

for msg in ["urgent claim your cash prize now", "call me when you get home",
            "free phone for you text win now", "i won the game today see you at home"]:
    print(f"{classify_message(msg, log_probs, log_prior):4s} <- {msg}")
print("k=0  train accuracy:", accuracy(TRAIN, log_probs, log_prior),
      "  held-out accuracy:", round(accuracy(HELD_OUT, log_probs, log_prior), 3))


# ---- block 7 ----
def odds_ratios(log_probs, vocabulary, top=5):
    """Rank words by P(w|spam) / P(w|ham), computed as a difference of logs."""
    with np.errstate(invalid="ignore"):
        ratios = {w: math.exp(log_probs[0][w] - log_probs[1][w])
                  if log_probs[1][w] > -math.inf else math.inf for w in vocabulary}
    spammy = sorted(ratios.items(), key=lambda kv: -kv[1])[:top]
    hammy = sorted(ratios.items(), key=lambda kv: kv[1])[:top]
    return spammy, hammy

vocab = sorted(get_counts([m for _, m in TRAIN]))
for k in [0, 1]:
    lp, _ = learn_distributions([spam_train, ham_train], k)
    spammy, hammy = odds_ratios(lp, vocab)
    print(f"k={k}: spammiest  " + ", ".join(f"{w}:{r:.1f}" for w, r in spammy))
    print(f"     hammiest   " + ", ".join(f"{w}:{r:.2f}" for w, r in hammy))


# ---- block 8 ----
for k in [0.01, 1, 5]:
    lp, _ = learn_distributions([spam_train, ham_train], k)
    w = "zebra"                                   # in no training message at all
    print(f"k={k:<5}: unknown word odds ratio P(w|spam)/P(w|ham) = "
          f"{math.exp(lp[0][w] - lp[1][w]):.3f}")


# ---- block 9 ----
ks = [0, 0.001, 0.01, 0.1, 1, 5, 20, 100, 1000]
results = []
for k in ks:
    lp, prior_ = learn_distributions([spam_train, ham_train], k)
    results.append((k, accuracy(TRAIN, lp, prior_), accuracy(HELD_OUT, lp, prior_)))
    print(f"k = {k:<6}  train acc = {results[-1][1]:.3f}   held-out acc = {results[-1][2]:.3f}")

best_k = max(results, key=lambda r: (r[2], r[1]))[0]   # best held-out; tie-break on train
lp, prior_ = learn_distributions([spam_train, ham_train], best_k)
print(f"\nchosen k = {best_k}.  FINAL test accuracy (looked at once) = {accuracy(TEST, lp, prior_):.3f}")


# ---- block 10 ----
from fractions import Fraction as Fr

# Recitation 11: (X1 angle, X2 velocity, X3 distance) -> outcome
SHOTS = [(("+", "+", "+"), "success"), (("+", "+", "+"), "success"),
         (("+", "-", "+"), "success"), (("+", "+", "-"), "success"),
         (("+", "+", "+"), "fail"),    (("+", "-", "-"), "fail")]

def nb_tables(data, k=0, values=("+", "-")):
    """Exact (Fraction) Naive Bayes tables with Laplace-k smoothing on the features (prior unsmoothed)."""
    labels = sorted({y for _, y in data})
    prior = {y: Fr(sum(1 for _, t in data if t == y), len(data)) for y in labels}
    cond = {}                                   # cond[y][i][v] = P(X_i = v | Y = y)
    for y in labels:
        rows = [x for x, t in data if t == y]
        cond[y] = [{v: Fr(sum(1 for x in rows if x[i] == v) + k, len(rows) + k * len(values))
                    for v in values} for i in range(len(rows[0]))]
    return prior, cond

def nb_posterior(prior, cond, x):
    joint = {y: prior[y] * math.prod(cond[y][i][v] for i, v in enumerate(x)) for y in prior}
    total = sum(joint.values())
    return joint, ({y: joint[y] / total for y in joint} if total > 0 else None)

prior, cond = nb_tables(SHOTS)
print("(a) P(success) =", prior["success"], "  P(fail) =", prior["fail"],
      "  P(X1=+|success) =", cond["success"][0]["+"], "  P(X1=+|fail) =", cond["fail"][0]["+"])
for x in [("+", "+", "+"), ("-", "+", "+")]:
    joint, post = nb_posterior(prior, cond, x)
    print(f"x = {x}  joints: success {joint['success']}, fail {joint['fail']}  ->  posterior:",
          {y: f"{p} = {float(p):.4f}" for y, p in post.items()} if post else "UNDEFINED (0/0)")

prior1, cond1 = nb_tables(SHOTS, k=1)
print("\n(d) k=1:  P(X1=-|success) =", cond1["success"][0]["-"], "  P(X1=-|fail) =", cond1["fail"][0]["-"])
joint, post = nb_posterior(prior1, cond1, ("-", "+", "+"))
print("    x = (-,+,+) joints:", {y: str(j) for y, j in joint.items()},
      " P(success | x) =", post["success"], f"= {float(post['success']):.4f}")


# ---- block 11 ----
scores = {y: Fr(1, 32) * Fr(y, 46) * (1 - Fr(y, 62)) for y in range(1, 33)}   # P(y) P(x1=1|y) P(x2=0|y)
best_y = max(scores, key=scores.get)
print("argmax y =", best_y, "  score:", scores[best_y],
      "  neighbours:", {y: str(scores[y]) for y in (30, 32)})
print("the four options:", {y: f"{float(scores[y]):.5f}" for y in (16, 26, 31, 32)})
