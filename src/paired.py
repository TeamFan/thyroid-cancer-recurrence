"""Paired comparisons on the shared held-out rows, conditional on fitted scores."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ablation import auc_kernel, tuned_scores
from profiles import folds, choose_weight, rates, WEIGHTS, profiles

ROOT = Path(__file__).resolve().parents[1]


def deletion_range(kernel):
    """Range of the empirical AUC after dropping each test record in turn."""
    n_pos, n_neg = kernel.shape
    if min(n_pos, n_neg) < 2:
        raise ValueError("each class needs at least two records")
    total = kernel.sum()
    values = np.r_[(total-kernel.sum(1))/((n_pos-1)*n_neg),
                   (total-kernel.sum(0))/(n_pos*(n_neg-1))]
    return [float(values.min()), float(values.max())]


def compare(data, train, test, draws=10000):
    fit, hold = data.iloc[train], data.iloc[test]
    y = hold.Recurred.eq("Yes").to_numpy()
    cols = data.columns.drop("Recurred")
    unseen = ~pd.MultiIndex.from_frame(hold[cols]).isin(pd.MultiIndex.from_frame(fit[cols]))
    group = profiles(data)
    unseen15 = ~group.iloc[test].isin(group.iloc[train]).to_numpy()
    assert np.all(~unseen15 | unseen)
    rate = rates(fit, hold)
    opt = choose_weight(fit, folds(fit,[264,0,0]))
    scores = {"Response": rate[:,-1], "ResponseRisk": rate[:,opt]}
    results = ROOT / "results"
    for key, name in [("svm", "SVM"), ("random_forest", "RF"), ("ann", "ANN")]:
        obj = json.loads((results / f"{key}.json").read_text())
        for label, record in ([(name, obj)] if key == "svm" else
                              [(name+"16", obj["all"]), (name+"7", obj["selected"])]):
            p = np.asarray(record["test_probabilities"])
            for field in ("test_default", "test_selected"):
                m = record[field]
                pred = p >= m["threshold"]
                for k, count in dict(tp=sum(pred & y), tn=sum(~pred & ~y),
                                     fp=sum(pred & ~y), fn=sum(~pred & y)).items():
                    if m[k] != count:
                        raise ValueError(f"{label}: mismatch in {field} {k}")
            np.testing.assert_allclose(auc_kernel(p, y).mean(), record["test_default"]["auc"])
            scores[label] = p
    tuning = {}
    for name, drop in [("Ridge16", []), ("Ridge15", ["Response"])]:
        scores[name], tuning[name] = tuned_scores(fit.drop(columns=drop),
                                                 hold.drop(columns=drop))
    rng = np.random.default_rng(42)
    # Independent within-class resampling, shared across all models.
    def counts(n):
        return rng.multinomial(n, np.full(n, 1/n), size=draws)/n
    pos, neg = counts(y.sum()), counts((~y).sum())
    response = hold.Response.to_numpy()
    same = response[y,None]==response[~y]
    rows, boot = {}, {}
    for name, p in scores.items():
        if not np.isfinite(p).all():
            raise ValueError("missing score or response category absent in training")
        kernel = auc_kernel(p, y)
        boot[name] = ((pos @ kernel)*neg).sum(1)
        rows[name] = dict(auc=kernel.mean(), brier=((p-y)**2).mean(),
                          same_count=int(same.sum()), same_credit=kernel[same].sum(),
                          different_credit=kernel[~same].sum(),
                          auc_unseen=auc_kernel(p[unseen], y[unseen]).mean(),
                          auc_unseen15=auc_kernel(p[unseen15], y[unseen15]).mean(),
                          deletion_range=deletion_range(kernel))
    contrasts = {}
    for a, b in [(k, "Response") for k in scores if k != "Response"] + [
            ("RF16", "RF7"), ("ANN16", "ANN7"), ("RF16", "SVM"), ("Ridge16", "Ridge15"), ("ResponseRisk", "RF16"), ("ResponseRisk", "Ridge16")]:
        contrasts[a+"-"+b] = dict(delta=rows[a]["auc"]-rows[b]["auc"],
                                    interval=np.quantile(boot[a]-boot[b], [.025, .975]).tolist())
    return dict(n=len(y), unseen=int(unseen.sum()), unseen_events=int(y[unseen].sum()),
                unseen15=int(unseen15.sum()), unseen15_events=int(y[unseen15].sum()),
                scores=rows, contrasts=contrasts, ridge=tuning,
                risk_weight=float(WEIGHTS[opt]) if np.isfinite(WEIGHTS[opt]) else "pooled")


if __name__ == "__main__":
    from common import features_and_target, load_data, split
    data = load_data()
    train, test, _, _ = split(*features_and_target(data))
    out = compare(data, train.index, test.index)
    (ROOT / "results" / "paired.json").write_text(json.dumps(out, indent=2)+"\n")
