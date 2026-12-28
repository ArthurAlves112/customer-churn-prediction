"""Train, compare, select and evaluate the churn models.

Order matters, because it is what keeps the final numbers honest:
  1. Set the test customers aside.
  2. Tune every candidate with cross-validation on the training customers.
  3. Pick the winner and its decision threshold, still on training customers only.
  4. Score the test customers, and only report the result.
"""

from __future__ import annotations

import json
import platform
import warnings
from datetime import UTC, datetime

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import recall_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict

from churn import config
from churn.data import load_customers, split_customers, target
from churn.evaluate import best_f1_threshold, bootstrap_interval, score_predictions
from churn.features import TREE_NUMERIC_FEATURES, make_pipeline
from churn.model import FEATURE_LABELS, ChurnModel, save_model

SEED = config.RANDOM_STATE

# Ordered from simplest to most complex. The order is used by select_model().
CANDIDATES = {
    "Logistic Regression": (
        make_pipeline(LogisticRegression(max_iter=5000)),
        {"model__alpha": [0.1, 0.3, 1, 3, 10, 30], "model__l1_ratio": [0, 0.5, 1]},
    ),
    "Random Forest": (
        make_pipeline(
            RandomForestClassifier(n_estimators=300, random_state=SEED), TREE_NUMERIC_FEATURES
        ),
        {"model__min_samples_leaf": [5, 10, 20], "model__max_features": [3, 5, 8]},
    ),
    "Extra Trees": (
        make_pipeline(
            ExtraTreesClassifier(n_estimators=300, random_state=SEED), TREE_NUMERIC_FEATURES
        ),
        {"model__min_samples_leaf": [3, 5, 10], "model__max_features": [5, 10, None]},
    ),
    "Gradient Boosting": (
        make_pipeline(
            HistGradientBoostingClassifier(max_iter=150, random_state=SEED), TREE_NUMERIC_FEATURES
        ),
        {
            "model__learning_rate": [0.03, 0.06],
            "model__max_leaf_nodes": [4, 8, 16],
            "model__l2_regularization": [0, 10],
        },
    ),
}


def select_model(cv_results: dict[str, dict]) -> str:
    """One-standard-error rule: the simplest model that is statistically level with the best.

    Fold scores vary by chance, so a tiny lead is not evidence of a better model.
    """
    best = max(cv_results.values(), key=lambda r: r["cv_roc_auc"])
    cutoff = best["cv_roc_auc"] - best["cv_standard_error"]
    return next(name for name, r in cv_results.items() if r["cv_roc_auc"] >= cutoff)


def _subgroups(test: pd.DataFrame, actual, probability, threshold: float) -> list[dict]:
    """Does the model work equally well for different groups of people?"""
    groups = {
        "Women": test["gender"] == "Female",
        "Men": test["gender"] == "Male",
        "Senior citizens": test["SeniorCitizen"] == 1,
        "Not senior": test["SeniorCitizen"] == 0,
    }
    rows = []
    for name, mask in groups.items():
        mask = mask.to_numpy()
        scores = score_predictions(actual[mask], probability[mask], threshold)
        rows.append(
            {
                "Group": name,
                "Customers": int(mask.sum()),
                "Actual churn": float(actual[mask].mean()),
                "Flagged": float((probability[mask] >= threshold).mean()),
                "Recall": scores["recall"],
                "Precision": scores["precision"],
                "ROC-AUC": scores["roc_auc"],
            }
        )
    return rows


def main() -> dict:
    customers = load_customers()
    train, test = split_customers(customers)
    y_train, y_test = target(train), target(test).to_numpy()
    folds = StratifiedKFold(config.CV_FOLDS, shuffle=True, random_state=SEED)
    print(f"Training on {len(train):,} customers; {len(test):,} held out for the final test.\n")

    results: dict[str, dict] = {}
    fitted = {}
    test_scores = pd.DataFrame({config.ID_COLUMN: test[config.ID_COLUMN], "Churned": y_test})
    for name, (pipeline, grid) in CANDIDATES.items():
        search = GridSearchCV(pipeline, grid, scoring="roc_auc", cv=folds, n_jobs=-1)
        search.fit(train, y_train)
        best = search.best_index_
        # Out-of-fold: every training customer is scored by a model that never saw them.
        out_of_fold = cross_val_predict(
            clone(search.best_estimator_), train, y_train,
            cv=folds, method="predict_proba", n_jobs=-1,
        )[:, 1]  # fmt: skip
        threshold = round(best_f1_threshold(y_train, out_of_fold), 2)
        results[name] = {
            "cv_roc_auc": float(search.cv_results_["mean_test_score"][best]),
            "cv_standard_error": float(
                search.cv_results_["std_test_score"][best] / np.sqrt(config.CV_FOLDS)
            ),
            "parameters": {k.removeprefix("model__"): v for k, v in search.best_params_.items()},
            "threshold": threshold,
        }
        fitted[name] = (search.best_estimator_, out_of_fold)
        cv = results[name]
        print(f"{name:20} CV ROC-AUC {cv['cv_roc_auc']:.4f} ± {cv['cv_standard_error']:.4f}")

    winner = select_model(results)
    pipeline, out_of_fold = fitted[winner]
    threshold = results[winner]["threshold"]
    print(f"\nSelected on training data: {winner}, threshold {threshold:.2f}\n")
    model = ChurnModel.build(pipeline, threshold, train)
    save_model(model)

    # ---- Everything above used training data only. Now open the test set. ----
    for name, (candidate, _) in fitted.items():
        test_scores[name] = candidate.predict_proba(test)[:, 1]
        cutoff = results[name]["threshold"]
        results[name]["test"] = score_predictions(y_test, test_scores[name], cutoff)
        results[name]["test_at_half"] = score_predictions(y_test, test_scores[name], 0.5)

    probability = test_scores[winner].to_numpy()
    baseline = None
    if config.BASELINE_MODEL_PATH.exists():
        original = joblib.load(config.BASELINE_MODEL_PATH)
        test_scores["Original model"] = original.predict_proba(test)[:, 1]
        old = test_scores["Original model"].to_numpy()

        def auc_gain(actual, new_p, old_p):
            return roc_auc_score(actual, new_p) - roc_auc_score(actual, old_p)

        baseline = {
            "test": score_predictions(y_test, old, 0.5),
            "test_at_new_threshold": score_predictions(y_test, old, threshold),
            "auc_gain": float(auc_gain(y_test, probability, old)),
            "auc_gain_interval": bootstrap_interval(y_test, auc_gain, probability, old),
        }

    importance = permutation_importance(
        pipeline, test[config.INPUT_COLUMNS], y_test,
        scoring="roc_auc", n_repeats=20, random_state=SEED,
    )  # fmt: skip
    labels = {**FEATURE_LABELS, "tenure": "Tenure"}
    importance_rows = [
        {"Feature": labels[column], "AUC drop": float(mean), "Spread": float(std)}
        for column, mean, std in zip(
            config.INPUT_COLUMNS, importance.importances_mean, importance.importances_std,
            strict=True,
        )
        if column in labels
    ]  # fmt: skip

    report = {
        "trained_at": datetime.now(UTC).strftime("%Y-%m-%d"),
        "versions": {"python": platform.python_version(), "scikit-learn": sklearn.__version__},
        "train_customers": len(train),
        "test_customers": len(test),
        "train_churn_rate": float(y_train.mean()),
        "selected": winner,
        "threshold": threshold,
        "candidates": results,
        "original_model": baseline,
        "always_stays_accuracy": float(1 - y_test.mean()),
        "test_intervals": {
            "roc_auc": bootstrap_interval(y_test, roc_auc_score, probability),
            "recall": bootstrap_interval(
                y_test, lambda a, p: recall_score(a, p >= threshold), probability
            ),
        },
        "subgroups": _subgroups(test, y_test, probability, threshold),
        "importance": sorted(importance_rows, key=lambda r: -r["AUC drop"]),
    }
    config.METRICS_PATH.write_text(json.dumps(report, indent=2) + "\n")

    # Save one honest score per customer: nobody is scored by a model that trained on them.
    scores = pd.concat(
        [
            pd.DataFrame(
                {config.ID_COLUMN: train[config.ID_COLUMN], "Split": "train", winner: out_of_fold}
            ),
            test_scores.drop(columns="Churned").assign(Split="test"),
        ]
    ).rename(columns={winner: "Probability"})
    order = [config.ID_COLUMN, "Split", "Probability"]
    scores = scores[order + [c for c in scores if c not in order]]
    scores.round(5).to_csv(config.SCORES_PATH, index=False)

    final = results[winner]["test"]
    print(f"TEST RESULTS ({winner}, threshold {threshold:.2f})")
    for metric in ("accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc", "brier"):
        print(f"  {metric:10} {final[metric]:.4f}")
    print(f"  confusion  {final['confusion']}")
    print(f"\nSaved {config.MODEL_PATH.relative_to(config.ROOT)}")
    return report


if __name__ == "__main__":
    warnings.simplefilter("default")
    main()
