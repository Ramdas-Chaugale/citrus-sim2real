"""Scores for a grading model, in plain Python so they can be unit tested.

Every rate is reported with a 95% Wilson interval. With a test set of a few
hundred images, or thirty real fruit, the interval matters as much as the number.
"""

from __future__ import annotations

import math

from citrus.spec import GRADES


def wilson(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for a proportion."""
    if n == 0:
        return (0.0, 1.0)
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def confusion(
    truth: list[str], pred: list[str], classes: tuple[str, ...] = GRADES
) -> list[list[int]]:
    """Rows are the true grade, columns the predicted grade."""
    pos = {c: i for i, c in enumerate(classes)}
    m = [[0] * len(classes) for _ in classes]
    for t, p in zip(truth, pred, strict=True):
        m[pos[t]][pos[p]] += 1
    return m


def report(truth: list[str], pred: list[str], classes: tuple[str, ...] = GRADES) -> dict:
    """Accuracy, recall per grade, and the confusion matrix.

    Two numbers matter most on a packing line and are reported on their own:
    rejects that were passed as sellable fruit (the costly mistake), and good
    fruit that was thrown away.
    """
    n = len(truth)
    correct = sum(t == p for t, p in zip(truth, pred, strict=True))
    m = confusion(truth, pred, classes)
    per_class = {}
    for i, c in enumerate(classes):
        support = sum(m[i])
        per_class[c] = {
            "support": support,
            "recall": m[i][i] / support if support else None,
            "recall_95ci": wilson(m[i][i], support),
        }
    rejects = [p for t, p in zip(truth, pred, strict=True) if t == "reject"]
    sellable = [p for t, p in zip(truth, pred, strict=True) if t != "reject"]
    missed = sum(p != "reject" for p in rejects)
    wasted = sum(p == "reject" for p in sellable)
    return {
        "n": n,
        "accuracy": correct / n if n else None,
        "accuracy_95ci": wilson(correct, n),
        "per_class": per_class,
        "confusion": {"classes": list(classes), "rows_true_cols_pred": m},
        "rejects_passed": {
            "count": missed,
            "of": len(rejects),
            "rate_95ci": wilson(missed, len(rejects)),
        },
        "good_fruit_rejected": {
            "count": wasted,
            "of": len(sellable),
            "rate_95ci": wilson(wasted, len(sellable)),
        },
    }
