"""Support vector machine: kernel comparison, grid search and evaluation."""

from __future__ import annotations

import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

from common import SEED, TABLES, cv, features_and_target, load_data, preprocessor, read_json, save, split, write_json
from evaluation import evaluate

KERNELS = ["linear", "poly", "rbf", "sigmoid"]
GRIDS = {
    "linear": {"clf__C": [0.001, 0.01, 0.1, 1, 10, 100, 1000]},
    "poly": {"clf__C": [0.1, 1, 10, 100], "clf__degree": [2, 3, 4],
             "clf__gamma": ["scale", "auto", 0.01, 0.1, 1], "clf__coef0": [0.0, 0.1, 0.5, 1.0]},
    "rbf": {"clf__C": [0.1, 1, 10, 100, 1000], "clf__gamma": ["scale", "auto", 0.001, 0.01, 0.1, 1]},
    "sigmoid": {"clf__C": [0.1, 1, 10, 100], "clf__gamma": ["scale", "auto", 0.01, 0.1, 1],
                "clf__coef0": [0.0, 0.1, 0.5, 1.0]},
}


def pipeline(features, kernel: str, **params) -> Pipeline:
    return Pipeline([("pre", preprocessor(features, scale_numeric=True)),
                     ("clf", SVC(kernel=kernel, class_weight="balanced", probability=True, random_state=SEED,
                                 **params))])


def main() -> None:
    X, y = features_and_target(load_data())
    X_train, X_test, y_train, y_test = split(X, y)
    sets = {"all": list(X.columns), "selected": read_json("feature_selection.json")["selected"]}

    rows = []
    for set_name, feats in sets.items():
        for k in KERNELS:
            s = cross_val_score(pipeline(feats, k), X_train[feats], y_train, cv=cv(), scoring="roc_auc")
            rows.append({"features": set_name, "kernel": k, "auc_mean": float(s.mean()), "auc_std": float(s.std())})
    kern = pd.DataFrame(rows)
    kern.to_csv(TABLES / "svm_kernel_comparison.csv", index=False)
    print(kern.to_string(index=False))

    fig, ax = plt.subplots(figsize=(8, 4.5))
    x = np.arange(len(KERNELS))
    for i, (set_name, label) in enumerate((("all", "All features"), ("selected", "Selected features"))):
        sub = kern[kern.features == set_name].set_index("kernel").loc[KERNELS]
        ax.bar(x + (i - 0.5) * 0.38, sub.auc_mean, 0.38, yerr=sub.auc_std, capsize=5, label=label, alpha=0.85)
    ax.set_xticks(x, KERNELS)
    ax.set_ylim(0.8, 1.0)
    ax.set_ylabel("Mean CV AUC (5-fold, training set)")
    ax.set_title("SVM kernel comparison")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    save(fig, "svm_kernel_comparison.png")

    best = kern.loc[kern.auc_mean.idxmax()]
    set_name = best.features
    feats = sets[set_name]
    top2 = kern[kern.features == set_name].sort_values("auc_mean", ascending=False).kernel.head(2).tolist()
    tuned = {}
    for k in top2:
        t0 = time.time()
        gs = GridSearchCV(pipeline(feats, k), GRIDS[k], cv=cv(), scoring="roc_auc", n_jobs=-1)
        gs.fit(X_train[feats], y_train)
        tuned[k] = {"best_params": {p.replace("clf__", ""): v for p, v in gs.best_params_.items()},
                    "best_cv_auc": float(gs.best_score_), "seconds": time.time() - t0, "estimator": gs.best_estimator_}
        print(f"{k}: {tuned[k]['best_params']} CV AUC {gs.best_score_:.4f}")
    best_kernel = max(tuned, key=lambda k: tuned[k]["best_cv_auc"])
    final = tuned[best_kernel]["estimator"]

    def fit_predict(Xf, yf, Xs):
        m = clone(final).fit(Xf, yf)
        return [m.predict_proba(Xp)[:, 1] for Xp in Xs]

    res = evaluate(f"SVM ({best_kernel} kernel, {set_name} features)", "svm", fit_predict,
                   X_train[feats], y_train, X_test[feats], y_test,
                   extra={"kernel": best_kernel, "feature_set": set_name,
                          "params": tuned[best_kernel]["best_params"],
                          "tuning": {k: {kk: vv for kk, vv in v.items() if kk != "estimator"} for k, v in tuned.items()},
                          "kernel_comparison": rows})
    write_json("svm.json", res)


if __name__ == "__main__":
    main()
