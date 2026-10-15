"""Shared data handling, preprocessing and evaluation utilities."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "Thyroid_Diff.csv"
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"
TABLES = RESULTS / "tables"

SEED = 42
TEST_SIZE = 0.25          # 287 training / 96 test patients
CV_FOLDS = 5
TARGET = "Recurred"
NUMERIC = ["Age"]

# Ordered categories; every other categorical variable is nominal.
ORDINAL_LEVELS = {
    "Risk": ["Low", "Intermediate", "High"],
    "T": ["T1a", "T1b", "T2", "T3a", "T3b", "T4a", "T4b"],
    "N": ["N0", "N1a", "N1b"],
    "M": ["M0", "M1"],
    "Stage": ["I", "II", "III", "IVA", "IVB"],
}

# Readable names used in figures and tables.
LABELS = {
    "Age": "Age",
    "Gender": "Gender",
    "Smoking": "Smoking",
    "Hx Smoking": "Smoking history",
    "Hx Radiothreapy": "Radiotherapy history",
    "Thyroid Function": "Thyroid function",
    "Physical Examination": "Physical examination",
    "Adenopathy": "Adenopathy",
    "Pathology": "Pathology",
    "Focality": "Focality",
    "Risk": "ATA risk",
    "T": "T stage",
    "N": "N stage",
    "M": "M stage",
    "Stage": "Clinical stage",
    "Response": "Treatment response",
    "Recurred": "Recurrence",
}

plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 300, "font.size": 11, "axes.titlesize": 12})


def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATA)
    for col in df.columns:
        if col not in NUMERIC:
            df[col] = df[col].astype(str)
    return df


def features_and_target(df: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    X = df.drop(columns=TARGET)
    y = (df[TARGET] == "Yes").astype(int).to_numpy()
    return X, y


def categorical_columns(X: pd.DataFrame) -> list[str]:
    return [c for c in X.columns if c not in NUMERIC]


def split(X: pd.DataFrame, y: np.ndarray):
    """Stratified 75/25 train-test split shared by every model."""
    return train_test_split(X, y, test_size=TEST_SIZE, random_state=SEED, stratify=y)


def cv() -> StratifiedKFold:
    return StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=SEED)


def preprocessor(features: list[str], scale_numeric: bool = True) -> ColumnTransformer:
    """One-hot encode the categorical features and (optionally) standardize Age."""
    cats = [f for f in features if f not in NUMERIC]
    nums = [f for f in features if f in NUMERIC]
    transformers = [("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cats)]
    if nums:
        transformers.append(("num", StandardScaler() if scale_numeric else "passthrough", nums))
    return ColumnTransformer(transformers)


def ordinal_frame(X: pd.DataFrame) -> pd.DataFrame:
    """Numeric coding with one column per variable (used for correlations).

    Ordered variables keep their clinical order; binary variables are 0/1
    ("Yes", "M" and the non-reference level coded 1); nominal variables with
    more than two levels are coded by frequency rank and must be read with care.
    """
    out = pd.DataFrame(index=X.index)
    for col in X.columns:
        if col in NUMERIC:
            out[col] = X[col].astype(float)
        elif col in ORDINAL_LEVELS:
            out[col] = X[col].map({v: i for i, v in enumerate(ORDINAL_LEVELS[col])}).astype(float)
        elif col == "Gender":
            out[col] = (X[col] == "M").astype(float)
        elif set(X[col].unique()) <= {"Yes", "No"}:
            out[col] = (X[col] == "Yes").astype(float)
        else:
            order = X[col].value_counts().index.tolist()
            out[col] = X[col].map({v: i for i, v in enumerate(order)}).astype(float)
    return out


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

THRESHOLDS = np.round(np.arange(0.10, 0.91, 0.05), 2)


def metrics(y_true, proba, threshold: float = 0.5) -> dict:
    pred = (np.asarray(proba) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "auc": float(roc_auc_score(y_true, proba)),
        "accuracy": float(accuracy_score(y_true, pred)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "specificity": float(tn / (tn + fp)) if (tn + fp) else 0.0,
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def threshold_curve(y_true, proba) -> pd.DataFrame:
    return pd.DataFrame([metrics(y_true, proba, t) for t in THRESHOLDS])


def select_threshold(y_train, oof_proba) -> float:
    """F1-maximizing threshold chosen on out-of-fold training predictions only.

    Ties are broken toward 0.5 so that the default is kept when it is optimal.
    """
    curve = threshold_curve(y_train, oof_proba)
    best = curve["f1"].max()
    candidates = curve.loc[np.isclose(curve["f1"], best), "threshold"].to_numpy()
    return float(candidates[np.argmin(np.abs(candidates - 0.5))])


def class_report_rows(y_true, proba, threshold: float) -> dict:
    """Per-class precision / recall / F1 / support (No = 0, Yes = 1)."""
    pred = (np.asarray(proba) >= threshold).astype(int)
    rows = {}
    for label, cls in (("No", 0), ("Yes", 1)):
        rows[label] = {
            "precision": float(precision_score(y_true, pred, pos_label=cls, zero_division=0)),
            "recall": float(recall_score(y_true, pred, pos_label=cls, zero_division=0)),
            "f1": float(f1_score(y_true, pred, pos_label=cls, zero_division=0)),
            "support": int(np.sum(np.asarray(y_true) == cls)),
        }
    return rows


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_confusion(ax, m: dict, title: str) -> None:
    cm = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
    ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=14)
    ax.set_xticks([0, 1], ["No", "Yes"])
    ax.set_yticks([0, 1], ["No", "Yes"])
    ax.set_xlabel("Predicted recurrence")
    ax.set_ylabel("Actual recurrence")
    ax.set_title(title)


def plot_threshold_curve(ax, curve: pd.DataFrame, chosen: float, title: str) -> None:
    for col, label in (("f1", "F1 score"), ("recall", "Sensitivity"),
                       ("specificity", "Specificity"), ("accuracy", "Accuracy")):
        ax.plot(curve["threshold"], curve[col], "o-", ms=3, label=label)
    ax.axvline(chosen, color="red", ls="--", label=f"Selected threshold = {chosen:.2f}")
    ax.set_xlabel("Decision threshold")
    ax.set_ylabel("Metric value (out-of-fold, training set)")
    ax.set_title(title)
    ax.set_ylim(0, 1.02)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="lower left")


def save(fig, name: str) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIGURES / name, bbox_inches="tight")
    plt.close(fig)


def write_json(name: str, payload: dict) -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    with open(RESULTS / name, "w") as f:
        json.dump(payload, f, indent=2)


def read_json(name: str) -> dict:
    with open(RESULTS / name) as f:
        return json.load(f)
