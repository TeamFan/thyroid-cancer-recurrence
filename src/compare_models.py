"""Summary table and ROC comparison of the final models on the test set."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

from common import TABLES, features_and_target, load_data, read_json, save, split, write_json


def main() -> None:
    X, y = features_and_target(load_data())
    _, _, _, y_test = split(X, y)
    svm = read_json("svm.json")
    rf = read_json("random_forest.json")
    ann = read_json("ann.json")
    models = {
        f"SVM ({svm['kernel']}, {svm['feature_set']})": svm,
        "RF (all)": rf["all"], "RF (selected)": rf["selected"],
        "ANN (all)": ann["all"], "ANN (selected)": ann["selected"],
    }
    rows = []
    for name, r in models.items():
        d, s, ci = r["test_default"], r["test_selected"], r["test_default_ci"]
        rows.append({
            "model": name, "n_features": r["n_features"],
            "cv_auc": f"{r['cv_auc_mean']:.4f} ± {r['cv_auc_std']:.4f}",
            "test_auc": d["auc"], "auc_ci": ci["auc"],
            "acc_0.5": d["accuracy"], "f1_0.5": d["f1"], "f1_ci_0.5": ci["f1"],
            "threshold": r["selected_threshold"], "acc_thr": s["accuracy"], "f1_thr": s["f1"],
            "sens_thr": s["recall"], "spec_thr": s["specificity"],
        })
    table = pd.DataFrame(rows)
    table.to_csv(TABLES / "model_comparison.csv", index=False)
    pd.set_option("display.width", 220)
    print(table.to_string(index=False))

    fig, ax = plt.subplots(figsize=(6, 5.5))
    for name, r in models.items():
        fpr, tpr, _ = roc_curve(y_test, np.asarray(r["test_probabilities"]))
        ax.plot(fpr, tpr, lw=1.8, label=f"{name}: AUC {r['test_default']['auc']:.4f}")
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_xlim(-0.01, 0.4)
    ax.set_ylim(0.6, 1.01)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("Test-set ROC curves (zoomed)")
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(alpha=0.3)
    save(fig, "roc_comparison.png")
    write_json("model_comparison.json", {"rows": rows})


if __name__ == "__main__":
    main()
