"""Reproducible binary metrics and validation-only multi-target selection."""
from __future__ import annotations

import numpy as np

TARGETS = {"balanced_accuracy": .85, "precision": .85, "recall": .90, "f1": .85}


def classification_report(labels, scores, threshold=.5):
    y, s = np.asarray(labels).reshape(-1), np.asarray(scores, dtype=float).reshape(-1)
    if not len(y) or len(y) != len(s) or not np.isin(y, [0, 1]).all():
        raise ValueError("Nonempty matching binary labels and scores required")
    if not np.isfinite(s).all() or not ((0 <= s) & (s <= 1)).all() or not 0 < threshold < 1:
        raise ValueError("Finite probability-like scores and threshold in range required")
    p = s >= threshold
    tn = int(((y == 0) & ~p).sum()); fp = int(((y == 0) & p).sum())
    fn = int(((y == 1) & ~p).sum()); tp = int(((y == 1) & p).sum())
    precision = tp / (tp + fp) if tp + fp else 0.
    recall = tp / (tp + fn) if tp + fn else 0.
    specificity = tn / (tn + fp) if tn + fp else 0.
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.
    auc = ap = None
    if (y == 1).any() and (y == 0).any():
        order = np.argsort(-s, kind="stable")
        sy, ss = y[order], s[order]
        ends = np.r_[np.flatnonzero(np.diff(ss)), len(ss)-1]
        tps = np.cumsum(sy)[ends]; fps = ends + 1 - tps
        tpr, fpr = tps / (y == 1).sum(), fps / (y == 0).sum()
        auc = float(np.trapezoid(np.r_[0., tpr], np.r_[0., fpr]))
        pr = tps / (tps + fps)
        ap = float(np.sum(np.diff(np.r_[0., tpr]) * pr))
    return dict(confusion_matrix=[[tn, fp], [fn, tp]], accuracy=(tn+tp)/len(y),
        balanced_accuracy=(recall+specificity)/2, precision=precision, recall=recall,
        f1=f1, specificity=specificity, false_positives=fp, false_negatives=fn,
        support={"0":tn+fp,"1":tp+fn}, threshold=float(threshold),
        roc_auc=auc, pr_auc=ap, pr_auc_method="average_precision_step_integral",
        calibrated=False)


def goal_key(report, targets=None):
    targets = targets or TARGETS
    ratios = [report[k] / value for k, value in targets.items()]
    return (min(ratios) >= 1., min(ratios), report["balanced_accuracy"], report["f1"])


def validation_threshold(labels, scores, targets=None):
    if set(np.unique(labels)) != {0, 1}:
        raise ValueError("Both validation classes required")
    reports = [classification_report(labels, scores, float(t)) for t in np.linspace(.05, .95, 181)]
    selected = max(reports, key=lambda r: (*goal_key(r, targets), -abs(r["threshold"]-.5)))
    return selected["threshold"], selected, reports
