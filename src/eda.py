"""Exploratory data analysis: descriptive statistics and distribution figures."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import LABELS, ORDINAL_LEVELS, TABLES, TARGET, load_data, save, write_json


def level_order(df: pd.DataFrame, col: str) -> list[str]:
    if col in ORDINAL_LEVELS:
        return ORDINAL_LEVELS[col]
    return df[col].value_counts().index.tolist()


def descriptive_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for col in df.columns:
        if col == "Age":
            rows.append({"variable": LABELS[col], "mode": "-", "count": "-", "mean": round(df[col].mean(), 2),
                         "std": round(df[col].std(), 2), "levels": "-"})
        else:
            vc = df[col].value_counts()
            rows.append({"variable": LABELS[col], "mode": vc.index[0], "count": int(vc.iloc[0]), "mean": "-",
                         "std": "-", "levels": len(vc)})
    return pd.DataFrame(rows)


def grouped_bar(df: pd.DataFrame, col: str, ax) -> None:
    """Counts of each level split by recurrence, with the count printed on every bar."""
    order = level_order(df, col)
    table = pd.crosstab(df[col], df[TARGET]).reindex(order).fillna(0).astype(int)
    x = np.arange(len(order))
    width = 0.38
    for k, (label, color) in enumerate((("No", "#4C72B0"), ("Yes", "#DD8452"))):
        bars = ax.bar(x + (k - 0.5) * width, table[label], width, label=f"Recurrence: {label}", color=color)
        ax.bar_label(bars, fontsize=8)
    ax.set_xticks(x, order, rotation=30 if max(len(o) for o in order) > 8 else 0, ha="right" if max(len(o) for o in order) > 8 else "center")
    ax.set_ylabel("Number of patients")
    ax.set_title(f"{LABELS[col]} and recurrence")
    ax.margins(y=0.12)
    ax.legend(fontsize=8)


def main() -> None:
    df = load_data()
    TABLES.mkdir(parents=True, exist_ok=True)

    desc = descriptive_table(df)
    desc.to_csv(TABLES / "descriptive_statistics.csv", index=False)
    missing = df.isna().sum()
    print(desc.to_string(index=False))
    print("missing values:", int(missing.sum()))

    # Age distribution and age by recurrence
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    ax1.hist(df["Age"], bins=np.arange(10, 90, 5), color="#4C72B0", edgecolor="white")
    ax1.set_xlabel("Age (years)")
    ax1.set_ylabel("Number of patients")
    ax1.set_title("Age distribution")
    groups = [df.loc[df[TARGET] == v, "Age"] for v in ("No", "Yes")]
    ax2.boxplot(groups, tick_labels=["No", "Yes"])
    ax2.set_xlabel("Recurrence")
    ax2.set_ylabel("Age (years)")
    ax2.set_title("Age by recurrence status")
    save(fig, "age_distribution.png")

    # Gender and recurrence counts
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 3.6))
    for ax, col in ((ax1, "Gender"), (ax2, TARGET)):
        vc = df[col].value_counts()
        bars = ax.bar(vc.index, vc.values, color=["#4C72B0", "#DD8452"])
        ax.bar_label(bars, labels=[f"{v} ({100 * v / len(df):.1f}%)" for v in vc.values], fontsize=9)
        ax.set_title(f"{LABELS[col]} distribution")
        ax.margins(y=0.12)
        ax.set_ylabel("Number of patients")
    save(fig, "gender_recurrence_counts.png")

    # Each categorical factor against recurrence
    factors = ["Gender", "Smoking", "Thyroid Function", "Pathology", "Risk", "Stage", "Response", "Adenopathy"]
    for col in factors:
        fig, ax = plt.subplots(figsize=(7, 4))
        grouped_bar(df, col, ax)
        save(fig, f"recurrence_by_{col.lower().replace(' ', '_')}.png")

    crosstabs = {}
    for col in [c for c in df.columns if c not in ("Age", TARGET)]:
        tab = pd.crosstab(df[col], df[TARGET]).reindex(level_order(df, col)).fillna(0).astype(int)
        crosstabs[col] = {lvl: {"No": int(r["No"]), "Yes": int(r["Yes"])} for lvl, r in tab.iterrows()}

    write_json("eda.json", {
        "n_patients": int(len(df)),
        "n_duplicate_rows": int(df.duplicated().sum()),
        "missing_values": int(missing.sum()),
        "age": {"mean": float(df["Age"].mean()), "std": float(df["Age"].std()),
                "q1": float(df["Age"].quantile(0.25)), "median": float(df["Age"].median()),
                "q3": float(df["Age"].quantile(0.75)), "min": int(df["Age"].min()), "max": int(df["Age"].max()),
                "under_20": int((df["Age"] < 20).sum()), "80_plus": int((df["Age"] >= 80).sum())},
        "recurrence_rate": float((df[TARGET] == "Yes").mean()),
        "crosstabs": crosstabs,
    })


if __name__ == "__main__":
    main()
