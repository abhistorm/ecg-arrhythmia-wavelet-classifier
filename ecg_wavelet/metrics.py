"""Classification metrics implemented from scratch with NumPy.

Accuracy, per-class precision / recall / F1, macro-F1, confusion
matrix and one-vs-rest ROC AUC (rank-based Mann-Whitney formulation,
with tie handling).  No scikit-learn is used.
"""

from __future__ import annotations

import numpy as np


def _check(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    y_true = np.asarray(y_true, dtype=int).ravel()
    y_pred = np.asarray(y_pred, dtype=int).ravel()
    if y_true.shape != y_pred.shape or y_true.size == 0:
        raise ValueError("y_true and y_pred must be non-empty and equal length")
    return y_true, y_pred


def accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Fraction of exactly correct predictions."""
    y_true, y_pred = _check(y_true, y_pred)
    return float(np.mean(y_true == y_pred))


def confusion_matrix(
    y_true: np.ndarray, y_pred: np.ndarray, n_classes: int
) -> np.ndarray:
    """Confusion matrix with rows = true class, columns = predicted."""
    y_true, y_pred = _check(y_true, y_pred)
    cm = np.zeros((n_classes, n_classes), dtype=int)
    np.add.at(cm, (y_true, y_pred), 1)
    return cm


def per_class_precision_recall_f1(
    y_true: np.ndarray, y_pred: np.ndarray, n_classes: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (precision, recall, f1, support) arrays per class.

    Precision/recall are defined as 0 when their denominator is 0.
    """
    cm = confusion_matrix(y_true, y_pred, n_classes).astype(np.float64)
    tp = np.diag(cm)
    predicted = cm.sum(axis=0)
    support = cm.sum(axis=1)
    precision = np.divide(tp, predicted, out=np.zeros_like(tp), where=predicted > 0)
    recall = np.divide(tp, support, out=np.zeros_like(tp), where=support > 0)
    denom = precision + recall
    f1 = np.divide(
        2 * precision * recall, denom, out=np.zeros_like(tp), where=denom > 0
    )
    return precision, recall, f1, support.astype(int)


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> float:
    """Unweighted mean of per-class F1 scores."""
    _, _, f1, _ = per_class_precision_recall_f1(y_true, y_pred, n_classes)
    return float(np.mean(f1))


def weighted_f1(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> float:
    """Support-weighted mean of per-class F1 scores."""
    _, _, f1, support = per_class_precision_recall_f1(y_true, y_pred, n_classes)
    if support.sum() == 0:
        return 0.0
    return float(np.average(f1, weights=support))


def binary_auc(y_binary: np.ndarray, scores: np.ndarray) -> float:
    """ROC AUC via the Mann-Whitney U statistic with tie correction.

    AUC = P(score of a random positive > score of a random negative),
    counting ties as one half.  Returns 0.5 if a class is absent.
    """
    y_binary = np.asarray(y_binary, dtype=int).ravel()
    scores = np.asarray(scores, dtype=np.float64).ravel()
    if y_binary.shape != scores.shape:
        raise ValueError("y_binary and scores must have equal length")
    n_pos = int(np.sum(y_binary == 1))
    n_neg = int(np.sum(y_binary == 0))
    if n_pos == 0 or n_neg == 0:
        return 0.5
    # Average ranks (1-based), ties sharing the mean rank.
    order = np.argsort(scores, kind="mergesort")
    sorted_scores = scores[order]
    ranks = np.empty(len(scores), dtype=np.float64)
    i = 0
    while i < len(scores):
        j = i
        while j + 1 < len(scores) and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        ranks[order[i:j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    rank_sum_pos = float(np.sum(ranks[y_binary == 1]))
    u_stat = rank_sum_pos - n_pos * (n_pos + 1) / 2.0
    return float(u_stat / (n_pos * n_neg))


def one_vs_rest_auc(
    y_true: np.ndarray, probs: np.ndarray, n_classes: int
) -> tuple[np.ndarray, float]:
    """Per-class one-vs-rest AUC and its macro average."""
    y_true = np.asarray(y_true, dtype=int).ravel()
    probs = np.asarray(probs, dtype=np.float64)
    if probs.shape != (len(y_true), n_classes):
        raise ValueError("probs must have shape (n, n_classes)")
    aucs = np.array(
        [binary_auc((y_true == c).astype(int), probs[:, c]) for c in range(n_classes)]
    )
    return aucs, float(np.mean(aucs))


def classification_report_dict(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: list[str],
    probs: np.ndarray | None = None,
) -> dict:
    """Bundle all headline metrics into a JSON-serialisable dict."""
    n_classes = len(class_names)
    precision, recall, f1, support = per_class_precision_recall_f1(
        y_true, y_pred, n_classes
    )
    report: dict = {
        "accuracy": accuracy(y_true, y_pred),
        "macro_f1": macro_f1(y_true, y_pred, n_classes),
        "weighted_f1": weighted_f1(y_true, y_pred, n_classes),
        "per_class": {
            class_names[c]: {
                "precision": float(precision[c]),
                "recall": float(recall[c]),
                "f1": float(f1[c]),
                "support": int(support[c]),
            }
            for c in range(n_classes)
        },
        "confusion_matrix": confusion_matrix(
            y_true, y_pred, n_classes
        ).tolist(),
    }
    if probs is not None:
        aucs, macro_auc = one_vs_rest_auc(y_true, probs, n_classes)
        report["macro_auc_ovr"] = macro_auc
        for c in range(n_classes):
            report["per_class"][class_names[c]]["auc_ovr"] = float(aucs[c])
    return report
