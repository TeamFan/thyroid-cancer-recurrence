"""Bootstrap-stabilized L1-regularized logistic regression and random-forest importances.

Selection is carried out on the training split only, so that the held-out test
set never influences which variables the models use.

For every bootstrap resample of the training set, LogisticRegressionCV (L1
penalty, liblinear, stratified 5-fold CV over 10 values of C, ROC-AUC) is fitted
on one-hot encoded categorical variables and standardized age. A clinical
variable counts as selected in that resample when at least one of its
coefficients is non-zero; its selection probability is the fraction of
resamples in which it is selected. Variables with probability above TAU form
the selected subset.
"""

from __future__ import annotations

import argparse
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegressionCV
from sklearn.preprocessing import StandardScaler
from sklearn.utils import resample

from common import LABELS, SEED, TABLES, features_and_target, load_data, preprocessor, save, split, write_json

TAU = 0.7


def design(X: pd.DataFrame) -> tuple[np.ndarray, list[str], dict]:
    pre = preprocessor(list(X.columns), scale_numeric=True)
    Z = pre.fit_transform(X)
    names = list(pre.get_feature_names_out())
    groups = {}
    for i, n in enumerate(names):
        kind, rest = n.split("__", 1)
        var = rest if kind == "num" else next(v for v in X.columns if rest.startswith(v + "_"))
        groups.setdefault(var, []).append(i)
    # Standardize dummies too, so that the L1 penalty treats every column alike.
    Z = StandardScaler().fit_transform(Z)
    return Z, names, groups




def one_bootstrap(Z, y, groups, b: int) -> np.ndarray:
    warnings.filterwarnings("ignore", category=FutureWarning)
    # The weakest penalties (largest C) can stop at the iteration cap on nearly
    # separable resamples; raising the cap tenfold leaves every probability unchanged.
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    Zb, yb = resample(Z, y, random_state=b, stratify=y)
    model = LogisticRegressionCV(Cs=10, cv=5, penalty="l1", solver="liblinear", scoring="roc_auc",
                                 max_iter=2000, tol=1e-4, random_state=SEED)
    model.fit(Zb, yb)
    coef = model.coef_[0]
    return np.array([np.any(coef[idx] != 0) for idx in groups.values()], dtype=float)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n-bootstrap", type=int, default=1000)
    parser.add_argument("--n-jobs", type=int, default=-1)
    args = parser.parse_args()

    X, y = features_and_target(load_data())
    X_train, X_test, y_train, y_test = split(X, y)
    Z, names, groups = design(X_train)

    hits = Parallel(n_jobs=args.n_jobs)(delayed(one_bootstrap)(Z, y_train, groups, b) for b in range(args.n_bootstrap))
    prob = pd.Series(np.mean(hits, axis=0), index=list(groups)).sort_values(ascending=False)
    selected = [v for v, p in prob.items() if p > TAU]
    se = np.sqrt(prob * (1 - prob) / args.n_bootstrap)
    pd.DataFrame({"variable": prob.index, "selection_probability": prob.values, "mc_std_error": se.values}).to_csv(
        TABLES / "bootstrap_selection_probability.csv", index=False)
    print(prob.round(3).to_string())
    print(f"Selected ({len(selected)} of {len(prob)}, tau = {TAU}):", selected)

    fig, ax = plt.subplots(figsize=(8, 6))
    order = prob.sort_values()
    colors = ["#DD8452" if p > TAU else "#8C8C8C" for p in order]
    ax.barh([LABELS[v] for v in order.index], order.values, color=colors)
    ax.axvline(TAU, color="red", ls="--", label=f"threshold τ = {TAU}")
    ax.set_xlabel("Selection probability")
    ax.set_title(f"L1-logistic selection probability ({args.n_bootstrap} bootstrap resamples)")
    ax.set_xlim(0, 1.05)
    ax.legend(loc="lower right")
    save(fig, "bootstrap_selection_probability.png")

    # Preliminary random-forest importances (one-hot levels, training split)
    pre = preprocessor(list(X_train.columns), scale_numeric=False)
    Zr = pre.fit_transform(X_train)
    rnames = [n.split("__", 1)[1] for n in pre.get_feature_names_out()]
    rf = RandomForestClassifier(n_estimators=50, max_depth=3, min_samples_split=15, min_samples_leaf=10,
                                max_features="sqrt", ccp_alpha=0.02, class_weight="balanced", random_state=SEED)
    rf.fit(Zr, y_train)
    imp = pd.Series(rf.feature_importances_, index=rnames).sort_values(ascending=False)
    imp.to_csv(TABLES / "rf_feature_importance.csv", header=["importance"])
    fig, ax = plt.subplots(figsize=(8, 5))
    top = imp.head(10).sort_values()
    ax.barh(top.index, top.values, color="#4C72B0")
    ax.set_xlabel("Mean decrease in Gini impurity")
    ax.set_title("Random forest feature importance (top 10, training set)")
    save(fig, "rf_feature_importance.png")

    write_json("feature_selection.json", {
        "n_bootstrap": args.n_bootstrap,
        "tau": TAU,
        "selection_probability": prob.to_dict(),
        "selected": selected,
        "rf_importance_top10": imp.head(10).to_dict(),
        "rf_importance_by_variable": {v: float(imp[[n for n in imp.index if n == v or n.startswith(v + "_")]].sum())
                                      for v in X.columns},
    })


if __name__ == "__main__":
    main()
