"""Shared pure-NumPy metrics (Lecture 20 definitions)."""
import random
import numpy as np

RANDOM_STATE = 42
trap = getattr(np, "trapezoid", None) or np.trapz   # NumPy 2.x / 1.x


def set_seed(seed=RANDOM_STATE):
    random.seed(seed)
    np.random.seed(seed)


def confusion_counts(y_true, y_pred):
    """Return (tn, fp, fn, tp)."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    return tn, fp, fn, tp


def roc_curve_np(y_true, y_prob):
    """Sweep sorted probability thresholds; return (fpr, tpr, auc)."""
    y_true, y_prob = np.asarray(y_true), np.asarray(y_prob)
    order = np.argsort(-y_prob, kind="mergesort")
    y, p = y_true[order], y_prob[order]
    tps, fps = np.cumsum(y), np.cumsum(1 - y)
    keep = np.r_[np.where(np.diff(p))[0], len(p) - 1]   # last index of each distinct threshold
    tpr = np.r_[0.0, tps[keep] / tps[-1]]
    fpr = np.r_[0.0, fps[keep] / fps[-1]]
    return fpr, tpr, float(trap(tpr, fpr))


def classification_metrics(y_true, y_prob, threshold=0.5):
    """Accuracy, precision, recall, F1 and ROC-AUC from probabilities."""
    y_pred = (np.asarray(y_prob) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_counts(y_true, y_pred)
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"accuracy": (tp + tn) / len(y_true), "precision": prec, "recall": rec,
            "f1": f1, "roc_auc": roc_curve_np(y_true, y_prob)[2]}
