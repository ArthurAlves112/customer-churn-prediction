import pandas as pd
import pytest

from churn.monitoring import drift_report, population_stability_index, simulate_shift
from churn.reports import customer_report, score_customers, to_csv
from churn.retention import business_findings, retention_ideas
from churn.segments import SEGMENT_PLAYS, assign_segments


def test_retention_ideas_fit_the_customer(model, customers):
    risky = customers[
        (customers["Contract"] == "Month-to-month")
        & (customers["InternetService"] == "Fiber optic")
        & (customers["TechSupport"] == "No")
    ].head(1)
    current = model.predict(risky)[0]
    simulated = [i for i in retention_ideas(model, risky) if i.new_probability is not None]
    assert "Offer a one-year contract" in [idea.title for idea in simulated]
    assert all(idea.new_probability < current for idea in simulated)

    phone_only = customers[customers["InternetService"] == "No"].head(1)
    titles = [idea.title for idea in retention_ideas(model, phone_only)]
    assert "Include tech support" not in titles


def test_findings_come_from_the_data(customers):
    contract = business_findings(customers)[1]["finding"]
    assert contract.startswith("43% of month-to-month")


def test_segments_cover_everyone_with_known_names(customers):
    segments = assign_segments(customers)
    assert set(segments) == set(SEGMENT_PLAYS)
    assert segments.notna().all()


def test_psi_is_zero_for_same_data_and_large_for_different():
    before = pd.Series(range(1000))
    assert population_stability_index(before, before) == pytest.approx(0)
    assert population_stability_index(before, before + 500) > 0.25
    assert population_stability_index(pd.Series(["a", "b"] * 50), pd.Series(["c"] * 100)) > 0.25


def test_drift_is_detected_only_when_present(split):
    train, test = split
    assert (drift_report(train, test)["Status"] == "Stable").all()
    assert (drift_report(train, simulate_shift(test))["Status"] == "Shifted").any()


def test_batch_results_are_sorted_and_explained(model, customers):
    scored = score_customers(model, customers.head(100))
    assert len(scored) == 100
    assert scored["ChurnProbability"].is_monotonic_decreasing
    assert scored.iloc[0]["MainRiskFactors"]


def test_csv_export_neutralises_formulas_but_keeps_numbers():
    df = pd.DataFrame({"customerID": ["=1+1", "ok", None], "Change": [-1.5, 2, 3]})
    lines = to_csv(df).decode().split()
    assert lines == ["customerID,Change", "'=1+1,-1.5", "ok,2.0", ",3.0"]


def test_html_report_escapes_user_text(model, customers):
    row = customers.head(1).assign(customerID="<script>alert(1)</script>")
    html = customer_report(
        row, 0.5, "Medium", model.explain(row).iloc[0], retention_ideas(model, row)
    )
    assert "<script>" not in html
    assert "50%" in html
