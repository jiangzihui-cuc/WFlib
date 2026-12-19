"""Metrics, transcribed from WFlib/tools/evaluator.py (sklearn only)."""

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)


def precision_at_k(y_true, y_pred, k):
    top_k_preds = np.argsort(y_pred, axis=1)[:, -k:]
    precisions = []
    for i in range(y_true.shape[0]):
        true_positives = np.sum(y_true[i, top_k_preds[i]])
        precisions.append(true_positives / k)
    return np.mean(precisions)


def average_precision_at_k(y_true, y_pred, k):
    res = 0
    for i in range(k):
        res += precision_at_k(y_true, y_pred, i + 1)
    return res / k


def measurement(y_true, y_pred, eval_metrics, num_tabs=1):
    results = {}
    for eval_metric in eval_metrics:
        if eval_metric == "Accuracy":
            results[eval_metric] = round(float(accuracy_score(y_true, y_pred)), 4)
        elif eval_metric == "Precision":
            results[eval_metric] = round(
                float(precision_score(y_true, y_pred, average="macro", zero_division=0)), 4
            )
        elif eval_metric == "Recall":
            results[eval_metric] = round(
                float(recall_score(y_true, y_pred, average="macro", zero_division=0)), 4
            )
        elif eval_metric == "F1-score":
            results[eval_metric] = round(
                float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4
            )
        elif eval_metric == "P@min":
            results[eval_metric] = round(
                float(np.min(precision_score(y_true, y_pred, average=None, zero_division=0))), 4
            )
        elif eval_metric == "r-Precision":
            results[eval_metric] = round(cal_r_precision(y_true, y_pred), 4)
        elif eval_metric == "AUC":
            results[eval_metric] = round(float(roc_auc_score(y_true, y_pred, average="macro")), 4)
        elif eval_metric.startswith("P@"):
            results[eval_metric] = round(precision_at_k(y_true, y_pred, int(eval_metric[-1])), 4)
        elif eval_metric.startswith("AP@"):
            results[eval_metric] = round(average_precision_at_k(y_true, y_pred, int(eval_metric[-1])), 4)
        else:
            raise ValueError(f"Metric {eval_metric} is not matched.")
    return results


def cal_r_precision(y_true, y_pred, base_r=20):
    """Open-world r-Precision: misclassifying the open class costs ``base_r``."""
    open_class = int(np.max(y_true))
    web2tp, web2fp, web2wp = {}, {}, {}
    for web in range(open_class + 1):
        web2tp[web] = 0
        web2fp[web] = 0
        web2wp[web] = 0
    for index in range(len(y_true)):
        cur_true = int(y_true[index])
        cur_pred = int(y_pred[index])
        if cur_true == cur_pred:
            web2tp[cur_pred] += 1
        else:
            if cur_true == open_class:
                web2fp[cur_pred] += 1
            else:
                web2wp[cur_pred] += 1
    res = 0.0
    for web in range(open_class):
        denominator = web2tp[web] + base_r * web2fp[web] + web2wp[web]
        if denominator == 0:
            continue
        res += web2tp[web] / denominator
    return res / open_class


def median_absolute_deviation(data):
    median = np.median(data)
    deviations = np.abs(data - median)
    return np.median(deviations)
