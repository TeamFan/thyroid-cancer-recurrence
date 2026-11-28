"""Univariate tests, interaction analysis, association matrix and multicollinearity diagnostics."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import chi2_contingency, levene, mannwhitneyu, pointbiserialr, shapiro, ttest_ind

from common import LABELS, TABLES, TARGET, features_and_target, load_data, ordinal_frame, save, write_json


def compare_age(df: pd.DataFrame, group: str, a: str, b: str) -> dict:
    """Shapiro-Wilk and Levene checks, then Student/Welch t-test or Mann-Whitney U."""
    x = df.loc[df[group] == a, "Age"]
    y = df.loc[df[group] == b, "Age"]
    p_norm = (shapiro(x).pvalue, shapiro(y).pvalue)
    p_levene = levene(x, y).pvalue
    normal = min(p_norm) > 0.05
    if normal:
        res = ttest_ind(x, y, equal_var=p_levene > 0.05)
        test = "Student t-test" if p_levene > 0.05 else "Welch t-test"
    else:
        res = mannwhitneyu(x, y, alternative="two-sided")
        test = "Mann-Whitney U test"
    return {"groups": [a, b], "means": [float(x.mean()), float(y.mean())],
            "medians": [float(x.median()), float(y.median())], "shapiro_p": [float(p) for p in p_norm],
            "levene_p": float(p_levene), "test": test, "statistic": float(res.statistic), "p": float(res.pvalue)}


def cramers_v(a: pd.Series, b: pd.Series) -> float:
    """Bias-corrected Cramer's V (Bergsma, 2013)."""
    table = pd.crosstab(a, b)
    chi2 = chi2_contingency(table, correction=False)[0]
    n = table.to_numpy().sum()
    r, k = table.shape
    phi2 = max(0.0, chi2 / n - (k - 1) * (r - 1) / (n - 1))
    rc, kc = r - (r - 1) ** 2 / (n - 1), k - (k - 1) ** 2 / (n - 1)
    denom = min(rc - 1, kc - 1)
    return float(np.sqrt(phi2 / denom)) if denom > 0 else 0.0


def gvif(X: pd.DataFrame) -> pd.DataFrame:
    """Generalized VIF (Fox & Monette, 1992) for each original variable.

    Categorical variables enter as dummy blocks (reference level dropped).
    GVIF = det(R_jj) det(R_-j,-j) / det(R); GVIF^(1/(2 df)) is comparable
    across variables, and its square plays the role of an ordinary VIF.
    """
    blocks, cols = {}, []
    design = []
    for var in X.columns:
        if var == "Age":
            block = X[[var]].astype(float)
        else:
            block = pd.get_dummies(X[var], prefix=var, drop_first=True, dtype=float)
            block = block.loc[:, block.std() > 0]
        blocks[var] = list(block.columns)
        design.append(block)
        cols += list(block.columns)
    D = pd.concat(design, axis=1)
    R = np.corrcoef(D.to_numpy(), rowvar=False)
    sign_all, logdet_all = np.linalg.slogdet(R)
    if sign_all <= 0:
        raise ValueError("Correlation matrix R is not positive definite")
    rows = []
    for var, bcols in blocks.items():
        idx = [cols.index(c) for c in bcols]
        rest = [i for i in range(len(cols)) if i not in idx]
        sign_a, ld_a = np.linalg.slogdet(R[np.ix_(idx, idx)])
        sign_b, ld_b = np.linalg.slogdet(R[np.ix_(rest, rest)])
        if sign_a <= 0 or sign_b <= 0:
            raise ValueError(f"Principal submatrix for {var} is not positive definite")
        g = float(np.exp(ld_a + ld_b - logdet_all))
        df_ = len(idx)
        adj = g ** (1.0 / (2 * df_))
        rows.append({"variable": var, "df": df_, "GVIF": g, "GVIF_adj": adj, "VIF_equivalent": adj ** 2})
    return pd.DataFrame(rows).sort_values("VIF_equivalent", ascending=False)


def main() -> None:
    df = load_data()
    X, y = features_and_target(df)
    TABLES.mkdir(parents=True, exist_ok=True)

    age_gender = compare_age(df, "Gender", "F", "M")
    age_recurrence = compare_age(df, TARGET, "No", "Yes")
    pb = pointbiserialr(y, df["Age"])
    print("Age by gender:", age_gender)
    print("Age by recurrence:", age_recurrence, "point-biserial r =", pb.statistic)

    chi = []
    for var in [c for c in X.columns if c != "Age"]:
        table = pd.crosstab(df[var], df[TARGET])
        chi2, p, dof, expected = chi2_contingency(table)
        chi.append({"variable": var, "chi2": float(chi2), "dof": int(dof), "p": float(p),
                    "cramers_v": cramers_v(df[var], df[TARGET]),
                    "min_expected": float(expected.min()),
                    "share_expected_lt5": float((expected < 5).mean())})
    chi_df = pd.DataFrame(chi).sort_values("p")
    chi_df.to_csv(TABLES / "chi_square_tests.csv", index=False)
    print(chi_df.to_string(index=False))

    # Smoking x gender interaction in a logistic model
    data = pd.DataFrame({"recurred": y, "male": (df["Gender"] == "M").astype(int),
                         "smoking": (df["Smoking"] == "Yes").astype(int)})
    fit = smf.logit("recurred ~ male * smoking", data=data).fit(disp=False)
    interaction = pd.DataFrame({"coef": fit.params, "std_err": fit.bse, "z": fit.tvalues, "p": fit.pvalues})
    interaction.to_csv(TABLES / "gender_smoking_interaction.csv")
    print(interaction)

    # Pairwise associations: bias-corrected Cramer's V (age in 10-year bands)
    cat = df.copy()
    cat["Age"] = pd.cut(df["Age"], bins=[0, 20, 30, 40, 50, 60, 70, 120], right=False).astype(str)
    names = list(df.columns)
    assoc = pd.DataFrame([[cramers_v(cat[a], cat[b]) if a != b else 1.0 for b in names] for a in names],
                         index=[LABELS[n] for n in names], columns=[LABELS[n] for n in names])
    assoc.to_csv(TABLES / "association_matrix.csv")
    fig, ax = plt.subplots(figsize=(11, 9))
    im = ax.imshow(assoc.to_numpy(), cmap="YlGnBu", vmin=0, vmax=1)
    ax.set_xticks(range(len(names)), assoc.columns, rotation=60, ha="right")
    ax.set_yticks(range(len(names)), assoc.index)
    for i in range(len(names)):
        for j in range(len(names)):
            ax.text(j, i, f"{assoc.iat[i, j]:.2f}", ha="center", va="center", fontsize=6.5,
                    color="white" if assoc.iat[i, j] > 0.6 else "black")
    fig.colorbar(im, ax=ax, fraction=0.04, label="Bias-corrected Cramér's V")
    ax.set_title("Pairwise association between variables")
    save(fig, "association_matrix.png")

    # Spearman correlation on the ordinal coding (for comparison with the usual heatmap)
    spearman = ordinal_frame(df).corr(method="spearman")
    spearman.index = spearman.columns = [LABELS[c] for c in spearman.columns]
    spearman.to_csv(TABLES / "spearman_correlation.csv")

    vif = gvif(X)
    vif.to_csv(TABLES / "gvif.csv", index=False)
    print(vif.to_string(index=False))

    write_json("statistical_tests.json", {
        "age_by_gender": age_gender,
        "age_by_recurrence": age_recurrence,
        "age_recurrence_point_biserial": {"r": float(pb.statistic), "p": float(pb.pvalue)},
        "chi_square": chi_df.to_dict(orient="records"),
        "interaction": {k: {c: float(v) for c, v in row.items()} for k, row in interaction.iterrows()},
        "gvif": vif.to_dict(orient="records"),
        "top_associations": sorted(
            [{"a": a, "b": b, "v": float(assoc.loc[a, b])} for i, a in enumerate(assoc.index)
             for b in assoc.columns[i + 1:]], key=lambda r: -r["v"])[:15],
    })


if __name__ == "__main__":
    main()
