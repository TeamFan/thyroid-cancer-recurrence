"""Random forest with a conservative, strongly regularized configuration."""

from __future__ import annotations

from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

from common import SEED, features_and_target, load_data, preprocessor, read_json, split, write_json
from evaluation import evaluate

RF_PARAMS = dict(n_estimators=50, max_depth=3, min_samples_split=15, min_samples_leaf=10, max_features="sqrt",
                 ccp_alpha=0.02, class_weight="balanced", oob_score=True, random_state=SEED)


def pipeline(features) -> Pipeline:
    return Pipeline([("pre", preprocessor(features, scale_numeric=False)),
                     ("clf", RandomForestClassifier(**RF_PARAMS))])


def main() -> None:
    X, y = features_and_target(load_data())
    X_train, X_test, y_train, y_test = split(X, y)
    sets = {"all": list(X.columns), "selected": read_json("feature_selection.json")["selected"]}
    out = {}
    for set_name, feats in sets.items():
        model = pipeline(feats)

        def fit_predict(Xf, yf, Xs, model=model):
            m = clone(model).fit(Xf, yf)
            return [m.predict_proba(Xp)[:, 1] for Xp in Xs]

        oob = float(clone(model).fit(X_train[feats], y_train).named_steps["clf"].oob_score_)
        out[set_name] = evaluate(f"Random forest ({set_name} features)", f"rf_{set_name}", fit_predict,
                                 X_train[feats], y_train, X_test[feats], y_test,
                                 extra={"feature_set": set_name, "oob_accuracy": oob,
                                        "params": {k: v for k, v in RF_PARAMS.items()}})
        print(f"  OOB accuracy: {oob:.4f}")
    write_json("random_forest.json", out)


if __name__ == "__main__":
    main()
