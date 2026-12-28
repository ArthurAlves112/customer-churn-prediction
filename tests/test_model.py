import json

import numpy as np
import pandas as pd
import pytest

from churn import config
from churn.data import target
from churn.evaluate import best_f1_threshold, campaign_value, score_predictions
from churn.model import FEATURE_LABELS, load_model
from churn.train import select_model


def test_saved_model_reproduces_the_published_test_results(model, split):
    """If this fails, the model, data and metrics.json are out of step: retrain."""
    report = json.loads(config.METRICS_PATH.read_text())
    test = split[1]
    scores = score_predictions(target(test), model.predict(test), model.threshold)
    published = report["candidates"][report["selected"]]["test"]
    assert scores["confusion"] == published["confusion"]
    assert scores["roc_auc"] == pytest.approx(published["roc_auc"], abs=1e-6)


def test_explanations_add_up_to_the_prediction(model, split):
    rows = split[1].head(50)
    log_odds = np.log(model.predict(rows) / (1 - model.predict(rows)))
    average = float(model.reference @ model.coefficients()) + model.pipeline[-1].intercept_[0]
    np.testing.assert_allclose(model.explain(rows).sum(axis=1) + average, log_odds, atol=1e-8)
    assert set(model.explain(rows).columns) == set(FEATURE_LABELS.values())


def test_gender_and_total_charges_cannot_change_a_prediction(model, split):
    rows = split[1].head(20)
    changed = rows.assign(gender="Other", TotalCharges=99999)
    np.testing.assert_array_equal(model.predict(rows), model.predict(changed))


def test_risk_levels_meet_at_the_boundaries(model):
    points = [0, model.threshold - 0.001, model.threshold, 0.599, 0.6, 1]
    levels = model.risk_level(points).tolist()
    assert levels == ["Low", "Low", "Medium", "Medium", "High", "High"]


def test_every_customer_has_one_out_of_sample_score(customers, split, model):
    scores = pd.read_csv(config.SCORES_PATH)
    assert sorted(scores["customerID"]) == sorted(customers["customerID"])
    test_scores = scores[scores["Split"] == "test"].set_index("customerID")["Probability"]
    expected = model.predict(split[1])
    np.testing.assert_allclose(test_scores.loc[split[1]["customerID"]], expected, atol=1e-5)


def test_one_standard_error_rule_prefers_simple_models():
    def result(auc):
        return {"cv_roc_auc": auc, "cv_standard_error": 0.005}

    assert select_model({"simple": result(0.846), "complex": result(0.850)}) == "simple"
    assert select_model({"simple": result(0.840), "complex": result(0.850)}) == "complex"


def test_metric_helpers():
    actual, probability = [0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8]
    assert best_f1_threshold(actual, probability) == 0.35
    scores = score_predictions(actual, probability, 0.35)
    assert scores["confusion"] == {"tn": 1, "fp": 1, "fn": 0, "tp": 2}
    value = campaign_value(actual, probability, [0.35], 10, 100, 0.5).iloc[0]
    assert value["Net value"] == 2 * 0.5 * 100 - 3 * 10
    assert score_predictions([1, 1], [0.2, 0.9], 0.5)["roc_auc"] is None


def test_missing_model_says_how_to_create_it(tmp_path):
    with pytest.raises(FileNotFoundError, match="python train_model.py"):
        load_model(tmp_path / "missing.joblib")
