"""Runnable code for ch21_exam_playbook of the PADM Feynman-style book.
All code blocks from the chapter, in order. Run: python ch21_exam_playbook.py"""
# ---- block 1 ----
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
