"""Evaluation metrics: classification, calibration, open-world, anytime."""

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)


def classification_metrics(y_true, y_pred, num_classes=None):
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    p, r, f1, support = precision_recall_fscore_support(
        y_true, y_pred, average=None, labels=list(range(num_classes)) if num_classes else None,
        zero_division=0,
    )
    macro = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision_macro": round(float(macro[0]), 4),
        "recall_macro": round(float(macro[1]), 4),
        "f1_macro": round(float(macro[2]), 4),
        "p_min": round(float(np.min(p)), 4),
        "per_class_precision": [round(float(v), 4) for v in p],
        "per_class_recall": [round(float(v), 4) for v in r],
        "per_class_f1": [round(float(v), 4) for v in f1],
        "support": [int(v) for v in support],
        "confusion": confusion_matrix(y_true, y_pred).tolist(),
    }


def expected_calibration_error(probs, y_true, bins=15):
    """ECE with equal-width confidence bins."""
    probs = np.asarray(probs)
    y_true = np.asarray(y_true).astype(int)
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    correct = (pred == y_true).astype(float)
    edges = np.linspace(0.0, 1.0, bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = (conf > lo) & (conf <= hi)
        if sel.sum() == 0:
            continue
        ece += sel.mean() * abs(correct[sel].mean() - conf[sel].mean())
    return round(float(ece), 4)


def r_precision(y_true, y_pred, open_label=None, base_r=20):
    """Open-world r-Precision, the standard WF metric.

    Misclassifying an unmonitored trace as a monitored site costs ``base_r``
    times more than a monitored/monitored confusion.
    """
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    if open_label is None:
        open_label = int(y_true.max())
    tp = {c: 0 for c in range(open_label + 1)}
    fp = {c: 0 for c in range(open_label + 1)}
    wp = {c: 0 for c in range(open_label + 1)}
    for t, p in zip(y_true, y_pred):
        if t == p:
            tp[p] += 1
        elif t == open_label:
            fp[p] += 1
        else:
            wp[p] += 1
    total = 0.0
    for c in range(open_label):
        denom = tp[c] + base_r * fp[c] + wp[c]
        if denom:
            total += tp[c] / denom
    return round(total / max(1, open_label), 4)


def tpr_at_fpr(scores_open, scores_monitored, fpr=0.01):
    """TPR of the open-world detector at a fixed false-positive rate."""
    scores_open = np.asarray(scores_open, dtype=float)
    scores_monitored = np.asarray(scores_monitored, dtype=float)
    if len(scores_open) == 0 or len(scores_monitored) == 0:
        return float("nan")
    thr = np.quantile(scores_open, fpr)  # lower score = more likely open
    return round(float((scores_monitored > thr).mean()), 4)


def choose_open_threshold(scores_open, scores_monitored, fpr=0.01):
    """Threshold on a 'monitoredness' score: below it -> open."""
    if len(scores_open) == 0:
        return 0.0
    return float(np.quantile(scores_open, 1.0 - fpr))


def anytime_policy(probs_by_p, y_true, ps, threshold=0.9):
    """Early-exit policy over increasing observation ratios.

    ``probs_by_p[i]`` holds ``[N, C]`` probabilities observed with ``ps[i]``
    percent of the trace. For each sample we take the first ``p`` whose max
    probability exceeds ``threshold``, else fall back to the last ``p``.
    """
    y_true = np.asarray(y_true).astype(int)
    n = len(y_true)
    chosen_p = np.full(n, ps[-1], dtype=int)
    chosen_pred = probs_by_p[-1].argmax(axis=1)
    decided = np.zeros(n, dtype=bool)
    for p, probs in zip(ps[:-1], probs_by_p[:-1]):
        conf = probs.max(axis=1)
        take = (~decided) & (conf >= threshold)
        chosen_p[take] = p
        chosen_pred[take] = probs[take].argmax(axis=1)
        decided |= take
    return {
        "threshold": threshold,
        "accuracy": round(float((chosen_pred == y_true).mean()), 4),
        "mean_observed_ratio": round(float(np.mean(chosen_p) / 100.0), 4),
        "early_exit_rate": round(float((chosen_p < ps[-1]).mean()), 4),
        "per_p_accuracy": [round(float((probs.argmax(axis=1) == y_true).mean()), 4) for probs in probs_by_p],
    }


def fit_temperature(logits, y_true, grid=None):
    """Temperature scaling for classifiers (single scalar, NLL-optimal)."""
    logits = torch.as_tensor(np.asarray(logits), dtype=torch.float32)
    y_true = torch.as_tensor(np.asarray(y_true), dtype=torch.long)
    grid = grid if grid is not None else np.arange(0.5, 3.01, 0.05)
    best_T, best_nll = 1.0, float("inf")
    for temperature in grid:
        nll = torch.nn.functional.cross_entropy(logits / float(temperature), y_true).item()
        if nll < best_nll:
            best_nll, best_T = nll, float(temperature)
    return best_T


def apply_temperature(logits, temperature):
    logits = np.asarray(logits, dtype=np.float64) / float(temperature)
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    return exp / exp.sum(axis=1, keepdims=True)
