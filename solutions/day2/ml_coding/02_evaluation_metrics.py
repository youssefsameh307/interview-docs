"""
Day 2 — Solution: Evaluation Metrics from Scratch

All metrics reduce to counting TP, FP, FN, TN and combining them.

For multi-class:
- Macro: compute per-class F1 (treat each class as binary one-vs-rest),
  then average. Every class counts equally.
- Micro: pool all TP/FP/FN across classes, compute a single F1.
  Dominated by the majority class.
"""

import numpy as np


def confusion_matrix(y_true, y_pred):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    return tp, fp, fn, tn


def precision_score(y_true, y_pred):
    tp, fp, fn, tn = confusion_matrix(y_true, y_pred)
    if tp + fp == 0:
        return 0.0
    return tp / (tp + fp)


def recall_score(y_true, y_pred):
    tp, fp, fn, tn = confusion_matrix(y_true, y_pred)
    if tp + fn == 0:
        return 0.0
    return tp / (tp + fn)


def f1_score(y_true, y_pred):
    p = precision_score(y_true, y_pred)
    r = recall_score(y_true, y_pred)
    if p + r == 0:
        return 0.0
    return 2 * p * r / (p + r)


def macro_f1(y_true, y_pred):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    classes = np.unique(y_true)
    f1s = []
    for c in classes:
        # One-vs-rest: class c is "positive", everything else is "negative"
        y_true_bin = (y_true == c).astype(int)
        y_pred_bin = (y_pred == c).astype(int)
        f1s.append(f1_score(y_true_bin, y_pred_bin))
    return np.mean(f1s)


def micro_f1(y_true, y_pred):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    classes = np.unique(y_true)
    total_tp = total_fp = total_fn = 0
    for c in classes:
        y_true_bin = (y_true == c).astype(int)
        y_pred_bin = (y_pred == c).astype(int)
        tp, fp, fn, tn = confusion_matrix(y_true_bin, y_pred_bin)
        total_tp += tp
        total_fp += fp
        total_fn += fn

    if total_tp + total_fp == 0 or total_tp + total_fn == 0:
        return 0.0
    p = total_tp / (total_tp + total_fp)
    r = total_tp / (total_tp + total_fn)
    if p + r == 0:
        return 0.0
    return 2 * p * r / (p + r)


# ─── Tests ───────────────────────────────────────────────────────────────────

def test_confusion_matrix_basic():
    y_true = np.array([1, 1, 0, 0, 1, 0])
    y_pred = np.array([1, 0, 0, 1, 1, 0])
    tp, fp, fn, tn = confusion_matrix(y_true, y_pred)
    assert (tp, fp, fn, tn) == (2, 1, 1, 2)


def test_perfect_predictions():
    y_true = np.array([1, 0, 1, 0])
    y_pred = np.array([1, 0, 1, 0])
    assert precision_score(y_true, y_pred) == 1.0
    assert recall_score(y_true, y_pred) == 1.0
    assert f1_score(y_true, y_pred) == 1.0


def test_all_wrong():
    y_true = np.array([1, 1, 1])
    y_pred = np.array([0, 0, 0])
    assert precision_score(y_true, y_pred) == 0.0
    assert recall_score(y_true, y_pred) == 0.0
    assert f1_score(y_true, y_pred) == 0.0


def test_precision_recall_tradeoff():
    y_true = np.array([1, 1, 1, 0, 0, 0, 0, 0, 0, 0])
    y_pred = np.array([1, 0, 0, 0, 0, 0, 0, 0, 0, 0])
    assert precision_score(y_true, y_pred) == 1.0
    assert abs(recall_score(y_true, y_pred) - 1/3) < 1e-9


def test_macro_f1_multiclass():
    y_true = np.array([0, 0, 1, 1, 2, 2])
    y_pred = np.array([0, 0, 1, 2, 2, 1])
    result = macro_f1(y_true, y_pred)
    assert abs(result - 2/3) < 1e-9


def test_micro_f1_multiclass():
    y_true = np.array([0, 0, 1, 1, 2, 2])
    y_pred = np.array([0, 0, 1, 2, 2, 1])
    result = micro_f1(y_true, y_pred)
    assert abs(result - 4/6) < 1e-9


def test_never_predicted_positive():
    y_true = np.array([0, 0, 1])
    y_pred = np.array([0, 0, 0])
    assert precision_score(y_true, y_pred) == 0.0
    assert recall_score(y_true, y_pred) == 0.0


if __name__ == "__main__":
    tests = [test_confusion_matrix_basic, test_perfect_predictions, test_all_wrong,
             test_precision_recall_tradeoff, test_macro_f1_multiclass,
             test_micro_f1_multiclass, test_never_predicted_positive]
    for t in tests:
        try:
            t()
            print(f"  PASS  {t.__name__}")
        except Exception as e:
            print(f"  FAIL  {t.__name__}: {e}")
    print("Done.")
