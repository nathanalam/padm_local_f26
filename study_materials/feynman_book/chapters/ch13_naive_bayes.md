# Chapter 13 — Learning From Examples: Naive Bayes

Up to now in this course, somebody always handed us the model. The transition function $T(s,a,s')$ came
from the problem statement. The conditional probability tables of a Bayes net fell out of the sky. We were
very clever about *using* a model: searching it, planning in it, doing inference in it. But where do the
numbers come from?

That is the question of machine learning. And the first answer we are going to give is almost
embarrassingly simple: **you count.** Count how often things happen, divide, and you have a probability.
The surprise of this chapter is how far that gets you, and the second surprise is the one way it goes badly
wrong, and how a single extra number, $k$, rescues it.

## 13.1 What kind of problem is this?

Let me start with your phone. A text arrives: "URGENT you have won a 1000 cash prize call now". You know
instantly that it is junk. A friend texts "call me when you get home". You know that is real. How do you
know? You have never seen these exact messages before. You have seen *lots of other messages*, and you
picked up the pattern. The word "prize" smells like spam. The word "home" smells like a friend.

That is **supervised learning**: we get a pile of examples $x$, each with the correct answer $y$ already
attached by some patient human, and we want a rule that predicts $y$ for new $x$ we have never seen. When
$y$ is a discrete label (spam/ham, digit 0-9, disease A/B/C) the problem is called **classification**. When
$y$ is a real number (tomorrow's temperature, a house price) it is called **regression**. The course
contrasts this with **reinforcement learning**, which you already know from the MDP chapters: there nobody
tells you the right answer, you only get a reward signal. And **unsupervised learning** is "here is a pile of
data, make sense of it" with no labels at all.

Classification always runs through the same pipeline:

- an input $x$ (an email, an image),
- **feature extraction**: turn $x$ into a list of attributes $f_1, \dots, f_n$ that hopefully carry
  information about the label (does it contain "free"? is the sender in my contacts?),
- a learning algorithm that maps features to a predicted label $y$.

Here is our data. I wrote it to look like the SMS spam corpus used in Problem Set 10 (already lowercased,
punctuation stripped). It is tiny on purpose, so we can see every number.

```python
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
```

```text
train    : 20 messages (8 spam, 12 ham)
held-out :  6 messages (3 spam, 3 ham)
test     :  6 messages (3 spam, 3 ham)
```

Three piles, not two. Hold that thought; we will see in Section 13.6 exactly why the middle pile exists.

## 13.2 The Naive Bayes model, by hand first

Before learning anything, suppose somebody already gave us a model. The lecture's example has two
features: $F_1$ = "do I know the sender?" and $F_2$ = "how many times does the word *free* appear?". The
label $Y$ is spam or ham. The tables were "trained on a larger dataset":
$P(\text{spam}) = 0.4$, $P(F_1=\text{yes}\mid\text{spam}) = 0.1$, $P(F_2=1\mid\text{spam}) = 0.12$, and for
ham $0.6$, $0.7$, $0.07$.

A message arrives from a known sender: "Free food in Stata 262 today". So $F_1=\text{yes}$, $F_2=1$. Is it
spam?

Now here is the trick that makes the whole thing work. We are going to *pretend* that once you know the
label, the features have nothing to do with each other. Knowing that a spam message came from a stranger
tells you nothing more about how many times it says "free". That is almost certainly false in real life,
which is why the method is called **naive**. But it lets us write the joint probability as a simple product:

$$P(Y, F_1, \dots, F_n) = P(Y)\prod_{i=1}^n P(F_i \mid Y).$$

It is a Bayes net shaped like an umbrella: $Y$ at the top, an arrow down to every feature, and no arrows
between features. Let's just compute.

```python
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
```

```text
P(spam, F1=yes, F2=1) = 0.0048   ->   P(spam | evidence) = 0.14
P(ham , F1=yes, F2=1) = 0.0294   ->   P(ham  | evidence) = 0.86
```

### What just happened

Exactly the three steps of inference by enumeration from the Bayes net chapter:

1. For each label, compute the joint probability of that label and the evidence: $0.4 \times 0.1 \times
   0.12 = 0.0048$ for spam, $0.6\times 0.7\times 0.07 = 0.0294$ for ham.
2. Add them up to get $P(\text{evidence})$.
3. Divide.

So: 14% spam, 86% ham. And notice, if all you want is the label and not the probability, you can skip steps
2 and 3. $0.0294 > 0.0048$, so guess ham. The normalizer is the same for both labels; it can never change
which one is bigger.

Why is "naive" worth it? Count parameters. A full joint table over $n$ features with $|F|$ values each and
$|Y|$ labels needs $|Y|\cdot|F|^n$ entries, exponential in $n$. Naive Bayes needs $|Y|$ numbers for the
prior plus $n\cdot|F|\cdot|Y|$ for the feature tables: *linear* in $n$. For a vocabulary of 10,000 words, that
is the difference between impossible and trivial.

## 13.3 Where do the numbers come from? Counting, and why counting is right

Here's a jar of red and blue beans. You pull out three: red, red, blue. What fraction of the jar is red?
Everybody says $2/3$. But *why*? Is there a principle behind that, or is it just a gut feeling?

The principle is **maximum likelihood estimation** (MLE). Let $\theta$ be the true fraction of red. The
probability of seeing exactly what we saw is $\theta\cdot\theta\cdot(1-\theta)$. Choose the $\theta$ that
makes our observation as probable as possible. Let me just try every $\theta$ on a fine grid and see who
wins.

```python
def likelihood(theta, n_red, n_blue):
    # P(observed draws | theta): each red has prob theta, each blue has prob 1 - theta
    return theta ** n_red * (1 - theta) ** n_blue

thetas = np.linspace(0, 1, 100001)
for n_red, n_blue in [(2, 1), (7, 3), (1, 4)]:
    best = thetas[np.argmax(likelihood(thetas, n_red, n_blue))]
    print(f"saw {n_red} red, {n_blue} blue -> argmax theta = {best:.4f}   "
          f"count estimate = {n_red / (n_red + n_blue):.4f}")
```

```text
saw 2 red, 1 blue -> argmax theta = 0.6667   count estimate = 0.6667
saw 7 red, 3 blue -> argmax theta = 0.7000   count estimate = 0.7000
saw 1 red, 4 blue -> argmax theta = 0.2000   count estimate = 0.2000
```

The brute-force maximum lands exactly on the count, every time. The calculus shows why. Take the log
(the log is increasing, so it has the same argmax, and it turns products into sums):

$$\log P(D\mid\theta) = N_r\log\theta + N_b\log(1-\theta).$$

Set the derivative to zero: $\frac{N_r}{\theta} - \frac{N_b}{1-\theta} = 0$, which gives
$\theta = \frac{N_r}{N_r + N_b}$. Relative frequency *is* the maximum likelihood estimate. Learning a
Naive Bayes model is therefore just counting:

$$P(y) = \frac{\#\text{ training examples with label } y}{\#\text{ training examples}}, \qquad
P(f \mid y) = \frac{\#\text{ examples with feature } f \text{ and label } y}{\#\text{ examples with label } y}.$$

Keep that log trick in your pocket. It is going to reappear every chapter from here to the end of the book.

## 13.4 A spam filter in thirty lines

Now the real thing, mirroring Problem Set 10. Our features are binary word occurrences: for each word
$w_j$ in the vocabulary, $Y_j = 1$ if $w_j$ appears in the message. (In PS10's notation the class is $C$, the
probability that a spam message contains $w_j$ is $q_j$, for ham it is $p_j$, and the prior on spam is $s$.)
So the MLE for $q_j$ is "the fraction of spam messages that contain $w_j$". Three functions, same names as
the problem set:

- `get_counts`: for each word, in how many messages does it occur?
- `get_log_probabilities`: turn those counts into (smoothed, logged) fractions.
- `learn_distributions`: do that once per class, plus the log-prior.

I am putting the smoothing parameter $k$ in right away. Pretend for now it is zero (pure counting); we will
see in a moment why it is not.

```python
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
```

```text
free   P(w|spam) = 0.500   P(w|ham) = 0.083
now    P(w|spam) = 0.625   P(w|ham) = 0.083
you    P(w|spam) = 0.375   P(w|ham) = 0.667
home   P(w|spam) = 0.000   P(w|ham) = 0.250
prize  P(w|spam) = 0.500   P(w|ham) = 0.000
prior   P(spam) = 0.400   P(ham) = 0.600
```

Read these numbers like a detective. "free" is in 4 of the 8 spams and 1 of the 12 hams. "you" is common
everywhere, so it barely helps. "home" never appears in spam, and "prize" never appears in ham, so they get
probability exactly zero for that class. Remember those zeros. They are a bomb with a short fuse.

Classification uses the MAP rule: pick the class with the largest $\log P(c) + \sum_j \log P(w_j \mid c)$,
summing over the words in the message. Why logs? Try multiplying a few hundred probabilities.

```python
probs = [0.001] * 120                      # 120 words, each with probability 1/1000
product = 1.0
for p in probs:
    product *= p
log_sum = sum(math.log(p) for p in probs)
print("product of probabilities :", product)
print("sum of log-probabilities :", round(log_sum, 2))
```

```text
product of probabilities : 0.0
sum of log-probabilities : -828.93
```

The product is $10^{-360}$, which is smaller than the smallest positive double (about $10^{-308}$), so the
computer rounds it to zero. Now both classes score zero and you cannot compare them. This is **underflow**.
The sum of logs, $-828.93$, is a perfectly ordinary number. Since $\log$ is increasing, comparing log-scores
gives the same winner as comparing probabilities. Professionals essentially never multiply raw
probabilities.

```python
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
```

```text
spam <- urgent claim your cash prize now
ham  <- call me when you get home
ham  <- free phone for you text win now
ham  <- i won the game today see you at home
k=0  train accuracy: 1.0   held-out accuracy: 0.833
```

### What just happened

Training accuracy is perfect. Held-out accuracy is not. Look at "free phone for you text win now", which
is obviously spam, and which we called ham. The word "for" never appeared in a training spam, so
$\log P(\text{for}\mid\text{spam}) = -\infty$. But "text" and "win" never appeared in a training ham, so the ham
score is $-\infty$ too. Both scores are $-\infty$. The comparison `-inf > -inf` is False, so the code shrugs and
says "ham", for no reason at all.

Now look at "i won the game today see you at home". Same story: "won" was never in a ham, "home" was never
in a spam, both scores are $-\infty$, and the code says "ham". This time that happens to be right, but it is
right *by accident*, through exactly the same broken comparison. A single unseen word is a veto: it drives the
probability of a class to exactly zero, no matter how much other evidence there is. Three spammy words
cannot outvote one innocent "for".

This is **overfitting**. The model memorized the training set so faithfully that it believes "won" can
*never* occur in a real message from a friend, because in 12 examples it never did. The lecture shows the
same disease at full scale: rank words by the odds ratio $P(w\mid\text{ham})/P(w\mid\text{spam})$ and the
top of the list is a parade of `inf`: "south-west", "nation", "morally", "seriously". These are not
deeply hammy words. They just happened to show up once, in a ham message.

Fitting the training data closely but failing on new data is overfitting. Fitting even the training data
badly is **underfitting**. We want neither.

## 13.5 Laplace smoothing: pretend you saw everything once more

The fix comes from Laplace, who asked: what is the probability the sun rises tomorrow, given it rose every
day so far? Not 1. You should leave a little room for the unseen. His estimate: pretend you saw every outcome
one extra time.

$$P_{\mathrm{LAP}}(x) = \frac{c(x) + 1}{N + |X|}.$$

Generalize to "pretend you saw every outcome $k$ extra times":

$$P_{\mathrm{LAP},k}(x) = \frac{c(x) + k}{N + k|X|}, \qquad
P_{\mathrm{LAP},k}(x\mid y) = \frac{c(x,y) + k}{c(y) + k|X|}.$$

Our feature "word occurs / does not occur" has $|X| = 2$ outcomes, which is why the code above divides by
$n + 2k$. With $k=0$ you recover maximum likelihood. With $k\to\infty$ every word gets probability $1/2$
in both classes and the features stop mattering at all. So $k$ is a knob that slides you from "trust the data
completely" to "ignore the data completely"; it is the strength of a prior belief that everything is equally
likely. (Formally it is the posterior mode under a Dirichlet prior, but you do not need that for the exam.)

```python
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
```

```text
k=0: spammiest  09061:inf, 1000:inf, 80086:inf, 80488:inf, 87121:inf
     hammiest   am:0.00, are:0.00, at:0.00, birthday:0.00, can:0.00
k=1: spammiest  prize:7.0, cash:5.6, claim:5.6, text:5.6, won:5.6
     hammiest   the:0.28, home:0.35, i:0.35, am:0.47, at:0.47
```

With $k=0$ the spammiest words all have ratio `inf` and the hammiest all have ratio 0: the ranking is just
alphabetical among words seen in one class only. It carries no information about *how much* evidence each
word is. With $k=1$ the ratios become finite and meaningful. "prize" (in half the spams, no hams) tops the
list, followed by "cash", "claim", "text", "won"; on the ham side, "the", "home", "i". Phone-number
tokens like "80086" that appeared in a single spam drop down the list, because one sighting is weak
evidence once you have admitted you might have missed things. That is the same change the lecture shows,
where after smoothing the top spam words become "verdana", "Credit", "ORDER", "money", and they finally
make sense.

There is a subtle side effect worth seeing. A word that was *never seen in either class* still gets a
score. Its log-probability for class $c$ is $\log\frac{k}{N_c + 2k}$, which depends on $N_c$, the number of
training messages in that class. We have fewer spams than hams, so an unknown word looks slightly
*spammier*:

```python
for k in [0.01, 1, 5]:
    lp, _ = learn_distributions([spam_train, ham_train], k)
    w = "zebra"                                   # in no training message at all
    print(f"k={k:<5}: unknown word odds ratio P(w|spam)/P(w|ham) = "
          f"{math.exp(lp[0][w] - lp[1][w]):.3f}")
```

```text
k=0.01 : unknown word odds ratio P(w|spam)/P(w|ham) = 1.499
k=1    : unknown word odds ratio P(w|spam)/P(w|ham) = 1.400
k=5    : unknown word odds ratio P(w|spam)/P(w|ham) = 1.222
```

With 8 spams and 12 hams, the ratio $\frac{k/(8+2k)}{k/(12+2k)}$ tends to $12/8 = 1.5$ as $k\to 0$. That is
exactly the effect the PS10 discussion asks you to explain: with heavily imbalanced data, smoothing quietly
pushes every unknown word toward the smaller class. Larger $k$ shrinks the ratio toward 1.

<div class="algo" markdown="1">
**Algorithm card — Naive Bayes classifier (binary word features)**

1. Split labeled data into training / held-out / test.
2. For each candidate $k$: count on *training* data, compute smoothed log-probabilities, measure accuracy on *held-out*.
3. Keep the best $k$; report accuracy on *test* exactly once.
4. Classify: $\hat c = \arg\max_c \left[\log P(c) + \sum_{j \in \text{message}} \log P(w_j\mid c)\right]$.

$$P(Y, F_1,\dots,F_n) = P(Y)\prod_i P(F_i\mid Y)$$

$$\hat q_j = P(w_j \mid \text{spam}) = \frac{\#\text{spam msgs containing } w_j + k}{\#\text{spam msgs} + 2k}, \qquad \hat s = \frac{\#\text{spam}}{N}$$

$$\text{odds ratio}(w) = \frac{P(w\mid\text{spam})}{P(w\mid\text{ham})}$$

*Parameters:* $|Y| + n|F||Y|$ (linear in $n$, versus $|Y||F|^n$ for a full joint). *Training time:* one pass of counting, $O(\text{total words})$. *Prediction:* $O(|Y|\cdot\text{words in message})$. *MLE:* relative frequency ($k=0$). *Smoothing:* $k>0$, never a zero probability.
</div>

## 13.6 Tuning $k$: why we need three piles of data

Now there are two kinds of unknowns. The **parameters** are the probabilities $P(w\mid c)$ and $P(c)$; we
learn those from training data by counting. The **hyperparameter** $k$ is a setting of the learning
procedure itself. Where should we learn $k$?

Not on the training data. On training data, $k=0$ always wins: it is literally the setting that maximizes
the training likelihood. That is the overfitting we just diagnosed.

Not on the test data either. The test set is our honest estimate of how the filter will do on messages
nobody has seen. If you try twenty values of $k$ on the test set and keep the best, the test set has become
part of training, and the number you report is optimistic. It is like grading your own exam after looking at
the answer key.

So we carve out a third pile, the **held-out** (or validation) set. Train on training, tune on held-out, and
then, once, at the very end, test.

```python
ks = [0, 0.001, 0.01, 0.1, 1, 5, 20, 100, 1000]
results = []
for k in ks:
    lp, prior_ = learn_distributions([spam_train, ham_train], k)
    results.append((k, accuracy(TRAIN, lp, prior_), accuracy(HELD_OUT, lp, prior_)))
    print(f"k = {k:<6}  train acc = {results[-1][1]:.3f}   held-out acc = {results[-1][2]:.3f}")

best_k = max(results, key=lambda r: (r[2], r[1]))[0]   # best held-out; tie-break on train
lp, prior_ = learn_distributions([spam_train, ham_train], best_k)
print(f"\nchosen k = {best_k}.  FINAL test accuracy (looked at once) = {accuracy(TEST, lp, prior_):.3f}")
```

```text
k = 0       train acc = 1.000   held-out acc = 0.833
k = 0.001   train acc = 1.000   held-out acc = 1.000
k = 0.01    train acc = 1.000   held-out acc = 1.000
k = 0.1     train acc = 1.000   held-out acc = 1.000
k = 1       train acc = 1.000   held-out acc = 1.000
k = 5       train acc = 0.900   held-out acc = 1.000
k = 20      train acc = 0.950   held-out acc = 1.000
k = 100     train acc = 0.700   held-out acc = 0.500
k = 1000    train acc = 0.600   held-out acc = 0.500

chosen k = 0.001.  FINAL test accuracy (looked at once) = 1.000
```

### What just happened

Read both columns top to bottom. At $k=0$ the zero-probability vetoes cost us a held-out message. Any
small positive $k$ removes the vetoes and held-out accuracy jumps to perfect. Then notice the *training*
column: from $k=5$ on, it starts to slip, because the smoothing is now overruling real evidence. By
$k=100$ the damage reaches the held-out set too: every word's probability has been squashed toward $1/2$
in both classes, the words barely matter, and the prior (60% ham) wins nearly every vote. Held-out accuracy
falls to 50%, which is "call everything ham" (and at $k=1000$ training accuracy is 0.6, the ham fraction: it really is calling everything ham). That is underfitting. The sweet spot is in between, and we
found it *without touching the test set*.

Be honest about scale. A perfect score on six test messages should impress nobody. Six held-out messages is a toy; each one is worth 17 percentage points of accuracy,
and a whole range of $k$ ties (I broke the tie by taking the first). On the real 5,572-message SMS corpus
in PS10 the same experiment gives smooth curves, and small $k$ (like 0.01) does much better than $k=1$:
the reference table in the problem set shows weighted accuracy 0.837 at $k=1$ versus 0.974 at $k=0.01$.
Part of the reason is the class-imbalance effect we saw with "zebra".

<div class="world" markdown="1">
**Out in the world**

- **Email spam filtering** — Paul Graham's 2002 essay "A Plan for Spam" popularized Bayesian word-probability filters, and open-source filters such as SpamAssassin and Bogofilter include Bayesian components that learn from mail each user marks as spam.
- **Text categorization** — Multinomial and Bernoulli Naive Bayes are standard baselines in libraries such as scikit-learn for sorting news articles, routing support tickets and sentiment analysis, because they train in one counting pass and need little data.
- **Medical diagnosis** — The "symptoms are independent given the disease" assumption is exactly Naive Bayes; it shows up in early diagnostic decision-support systems and is still taught as the baseline probabilistic diagnoser.
- **Language identification** — Guessing which language a snippet is written in from character n-gram counts is a classic Naive Bayes application; smoothing matters because most n-grams are rare.
</div>

<div class="trap" markdown="1">
**Watch out (exam traps)**

- Naive Bayes assumes features are **conditionally independent given the label**, *not* independent outright. "free" and "prize" are correlated overall (both spammy); the model only assumes they are independent *once you know* the message is spam.
- MLE for Naive Bayes = relative frequencies (counting). Laplace with $k=0$ *is* MLE.
- Laplace-$k$ adds $k$ to every count and $k|X|$ to the denominator. For a binary feature $|X|=2$; for a class prior over $|Y|$ classes it is $k|Y|$.
- Larger $k$ = stronger prior = smoother, closer to uniform; too large underfits.
- Parameters are learned on **training** data, hyperparameters on **held-out** data, accuracy reported on **test** data. Never peek at test. Choosing $k$ on training data always picks the least smoothing.
- To pick the label you can compare unnormalized joints $P(y,f)$; you only normalize if you want probabilities.
- Work in log space: products of many small probabilities underflow to 0. Log is monotone, so the argmax is unchanged.
- PS10's classifier sums $\log P(w\mid c)$ only over words *present* in the message. A full Bernoulli model would also multiply in $1 - P(w\mid c)$ for every vocabulary word that is absent. Know which one a question means.
</div>

## 13.7 Recitation workout: Bayes-ketball

Exams do not hand you a spam corpus. They hand you a six-row table and ask you to do all of the above by
hand. So let's do Recitation 11's version with the computer looking over our shoulder, using exact fractions
so that the answers come out in the same form you would write on paper.

A basketball player is deciding whether to take the last shot. He has six past shots, each described by three
binary features, launch angle $X_1$, velocity $X_2$ and distance $X_3$ (each "+" or "−"), and an outcome
$Y$. Four were successes and two were failures. Questions: what are the Naive Bayes tables, what is
$P(Y=\text{success}\mid +,+,+)$, what goes wrong for the shot $(-,+,+)$, and how do we fix it?

```python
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
```

```text
(a) P(success) = 2/3   P(fail) = 1/3   P(X1=+|success) = 1   P(X1=+|fail) = 1
x = ('+', '+', '+')  joints: success 3/8, fail 1/12  ->  posterior: {'fail': '2/11 = 0.1818', 'success': '9/11 = 0.8182'}
x = ('-', '+', '+')  joints: success 0, fail 0  ->  posterior: UNDEFINED (0/0)

(d) k=1:  P(X1=-|success) = 1/6   P(X1=-|fail) = 1/4
    x = (-,+,+) joints: {'fail': '1/48', 'success': '4/81'}  P(success | x) = 64/91 = 0.7033
```

### What just happened

**(a)** Counting. Four of six shots succeeded: $P(\text{success}) = 2/3$. Every single shot had angle "+",
so $P(X_1=+\mid\text{success}) = P(X_1=+\mid\text{fail}) = 1$. (Notice that this feature is therefore
useless: it multiplies both classes by the same 1.)

**(b)** For the shot $(+,+,+)$ we also need $P(X_2=+\mid\text{success}) = 3/4$, $P(X_3=+\mid\text{success})
= 3/4$, and $1/2$, $1/2$ for fail. Multiply: success gets $\frac23\cdot1\cdot\frac34\cdot\frac34 = \frac38$,
fail gets $\frac13\cdot 1\cdot\frac12\cdot\frac12 = \frac1{12}$. Normalize: $P(\text{success}\mid x) =
\frac{3/8}{3/8 + 1/12} = \frac{9}{11}\approx 0.82$. Take the shot.

**(c)** For $(-,+,+)$, no training shot ever had angle "−", in *either* class. Both joints are exactly 0, and
the posterior is $0/0$: there is nothing to normalize. This is the zero-probability veto of Section 13.4, but
worse: it vetoes *every* class at once.

**(d)** Laplace with $k=1$: each feature has $|X| = 2$ values, so
$P(X_1 = -\mid\text{success}) = \frac{0 + 1}{4 + 2} = \frac16$ and $P(X_1=-\mid\text{fail}) = \frac{0+1}{2+2}
= \frac14$. Now every factor is positive and the answer is a perfectly sensible $64/91 \approx 0.70$. (The
official solution stops at the $1/6$; I smoothed *all* the feature tables, which is what "use Laplace
smoothing" means, and left the prior alone since no class count is zero.)

Three more short Naive Bayes questions from the same recitation, worth knowing cold:

- *Which counts do you need for $P(\text{Ring}=1\mid\text{Spam})$ if you do not know the class totals?* The
  MLE is $\frac{\#\text{spam with Ring}}{\#\text{spam}}$, so you need the number of spam emails **with** Ring
  and the number of spam emails **without** it (their sum is the denominator). Ham counts are irrelevant.
- *Which statement about Naive Bayes is false?* "Features are statistically dependent given the class." The
  model assumes the opposite. True statements: features can be nominal or numeric, and features are not
  "weighted" (there are no learned coefficients, only conditional probability tables).
- *A formula question:* $P(Y=y) = 1/32$ for $y = 1,\dots,32$, $P(x_1 = 1\mid y) = y/46$,
  $P(x_2 = 1\mid y) = y/62$. Which class wins for $x_1 = 1, x_2 = 0$? Do it by brute force:

```python
scores = {y: Fr(1, 32) * Fr(y, 46) * (1 - Fr(y, 62)) for y in range(1, 33)}   # P(y) P(x1=1|y) P(x2=0|y)
best_y = max(scores, key=scores.get)
print("argmax y =", best_y, "  score:", scores[best_y],
      "  neighbours:", {y: str(scores[y]) for y in (30, 32)})
print("the four options:", {y: f"{float(scores[y]):.5f}" for y in (16, 26, 31, 32)})
```

```text
argmax y = 31   score: 31/2944   neighbours: {30: '15/1426', 32: '15/1426'}
the four options: {16: '0.00806', 26: '0.01026', 31: '0.01053', 32: '0.01052'}
```

The constant $\frac{1}{32\cdot 46}$ does not depend on $y$, so the class maximizes $y(1 - y/62) = y -
y^2/62$, a downward parabola with its peak at $y = 31$. The table confirms 31, and shows how close the race
is: 30 and 32 tie just behind it, and option 32 loses to 31 only in the fifth decimal. Trust the algebra,
or exact fractions, not a sloppy calculator.

<div class="algo" markdown="1">
**Algorithm card — Naive Bayes by hand (exam recipe)**

1. Priors: $P(y) = \#y / N$.
2. One table per feature per class: $P(X_i = v\mid y) = \frac{\#(X_i = v, y) + k}{\#y + k|X_i|}$ ($k=0$ is MLE).
3. For the query $x$: joint$(y) = P(y)\prod_i P(X_i = x_i\mid y)$.
4. Label = argmax of the joints; probability = joint$(y)/\sum_{y'}$joint$(y')$.
5. If a value never appears with *any* class, all joints are 0 and the posterior is undefined: smooth.

*A feature whose table is identical in every class* (like $X_1$ here, always "+") multiplies every joint by the same number: it cannot change the decision.
</div>

## The whole chapter on one napkin

- Supervised learning: labeled examples in, a predictor out. Classification = discrete labels, regression = real-valued.
- Naive Bayes: $P(Y)\prod_i P(F_i\mid Y)$. Features are conditionally independent given the label. Parameters grow linearly in the number of features.
- Classification is Bayes-net inference: multiply prior and likelihoods, (optionally) normalize, take the argmax.
- Maximum likelihood says: choose parameters that make the data most probable. For counts that is just relative frequency, $N_r/(N_r+N_b)$. Take logs before differentiating.
- Unsmoothed counts overfit: any word unseen with a class gets probability 0 and vetoes that class (infinite odds ratios).
- Laplace smoothing: $(c + k)/(N + k|X|)$. $k$ is a hyperparameter; $k=0$ is MLE, $k\to\infty$ is uniform.
- Train on training, tune on held-out, test once on test.
- Always add log-probabilities instead of multiplying probabilities.
- By hand (Bayes-ketball): count priors and per-class tables, multiply to joints, normalize. A value never seen in any class makes every joint 0 (posterior 0/0); Laplace fixes it.
