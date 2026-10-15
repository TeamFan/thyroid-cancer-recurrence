"""Common evaluation protocol for the three classifiers.

For a model and a feature set:

1. fit on the training split (287 patients) and predict the test split (96);
2. 5-fold stratified cross-validation on the training split gives the CV AUC
   and out-of-fold (OOF) probabilities for every training patient;
3. the decision threshold maximizing F1 on the OOF probabilities is selected
   (training data only), and the test set is evaluated both at 0.5 and at that
   threshold. The test set is never used to choose anything.
"""

from __future__ import annotations

from typing import Callable

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve

from common import (
    class_report_rows,
    cv,
    metrics,
    plot_confusion,
    plot_threshold_curve,
    save,
    select_threshold,
    threshold_curve,
)

# fit_predict(X_fit, y_fit, X_list) -> list of positive-class probabilities for each X in X_list
FitPredict = Callable


def bootstrap_ci(y, p, threshold: float, n: int = 2000, seed: int = 0) -> dict:
    """Percentile 95% confidence intervals over bootstrap resamples of the test set."""
    rng = np.random.default_rng(seed)
    y, p = np.asarray(y), np.asarray(p)
    stats = {"auc": [], "accuracy": [], "f1": []}
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        if y[idx].min() == y[idx].max():
            continue
        m = metrics(y[idx], p[idx], threshold)
        for k in stats:
            stats[k].append(m[k])
    return {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in stats.items()}


def oof_probabilities(fit_predict: FitPredict, X, y) -> tuple[np.ndarray, list[float]]:
    oof = np.zeros(len(y))
    fold_auc = []
    for tr, va in cv().split(X, y):
        (p,) = fit_predict(X.iloc[tr], y[tr], [X.iloc[va]])
        oof[va] = p
        fold_auc.append(float(roc_auc_score(y[va], p)))
    return oof, fold_auc


def evaluate(name: str, tag: str, fit_predict: FitPredict, X_train, y_train, X_test, y_test,
             extra: dict | None = None) -> dict:
    p_train, p_test = fit_predict(X_train, y_train, [X_train, X_test])
    oof, fold_auc = oof_probabilities(fit_predict, X_train, y_train)
    thr = select_threshold(y_train, oof)
    curve = threshold_curve(y_train, oof)

    result = {
        "model": name,
        "features": list(X_train.columns),
        "n_features": int(X_train.shape[1]),
        "cv_auc_mean": float(np.mean(fold_auc)),
        "cv_auc_std": float(np.std(fold_auc)),
        "cv_auc_folds": fold_auc,
        "oof_auc": float(roc_auc_score(y_train, oof)),
        "selected_threshold": thr,
        "train_default": metrics(y_train, p_train, 0.5),
        "test_default": metrics(y_test, p_test, 0.5),
        "test_selected": metrics(y_test, p_test, thr),
        "test_default_ci": bootstrap_ci(y_test, p_test, 0.5),
        "test_selected_ci": bootstrap_ci(y_test, p_test, thr),
        "oof_selected": metrics(y_train, oof, thr),
        "report_default": class_report_rows(y_test, p_test, 0.5),
        "report_selected": class_report_rows(y_test, p_test, thr),
        "threshold_curve_oof": curve.to_dict(orient="list"),
        "test_probabilities": [float(v) for v in p_test],
    }
    if extra:
        result.update(extra)

    # Figures: confusion matrices, ROC (train / test), OOF threshold curve
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    plot_confusion(axes[0], result["test_default"], "Test set, threshold 0.50")
    plot_confusion(axes[1], result["test_selected"], f"Test set, threshold {thr:.2f}")
    fig.suptitle(name)
    save(fig, f"{tag}_confusion.png")

    fig, ax = plt.subplots(figsize=(5.5, 5))
    for y_, p_, label, color in ((y_train, p_train, "Training", "#DD8452"), (y_test, p_test, "Test", "#4C72B0")):
        fpr, tpr, _ = roc_curve(y_, p_)
        ax.plot(fpr, tpr, color=color, lw=2, label=f"{label} (AUC = {roc_auc_score(y_, p_):.4f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Chance")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title(f"ROC curve: {name}")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    save(fig, f"{tag}_roc.png")

    fig, ax = plt.subplots(figsize=(7, 4.2))
    plot_threshold_curve(ax, curve, thr, f"Threshold selection: {name}")
    save(fig, f"{tag}_threshold.png")

    td, ts = result["test_default"], result["test_selected"]
    print(f"[{name}] CV AUC {result['cv_auc_mean']:.4f} ± {result['cv_auc_std']:.4f} | "
          f"test AUC {td['auc']:.4f} | @0.5 acc {td['accuracy']:.4f} F1 {td['f1']:.4f} | "
          f"@{thr:.2f} acc {ts['accuracy']:.4f} F1 {ts['f1']:.4f}")
    return result
