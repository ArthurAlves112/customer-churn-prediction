import pandas as pd
import pytest

from churn import config
from churn.data import validate_customers


def test_new_customers_are_kept_with_zero_total(customers):
    new = customers[customers["tenure"] == 0]
    assert len(customers) == 7043
    assert len(new) == 11
    assert (new["TotalCharges"] == 0).all()


def test_split_has_no_overlap_and_similar_churn(split):
    train, test = split
    assert set(train["customerID"]).isdisjoint(test["customerID"])
    assert len(train) + len(test) == 7043
    rates = [(part["Churn"] == "Yes").mean() for part in split]
    assert rates[0] == pytest.approx(rates[1], abs=0.01)


def test_real_customers_all_pass_validation(customers):
    valid, problems = validate_customers(customers)
    assert problems.empty
    assert len(valid) == len(customers)


def test_validation_tidies_case_and_spaces(customers):
    row = customers.head(1).assign(Contract="  month-to-MONTH ", tenure="5")
    valid, problems = validate_customers(row)
    assert problems.empty
    assert valid.iloc[0]["Contract"] == "Month-to-month"
    assert valid.iloc[0]["tenure"] == 5


@pytest.mark.parametrize(
    ("column", "value"),
    [
        ("Contract", "Three year"),
        ("Contract", None),
        ("tenure", -1),
        ("tenure", 2.5),
        ("tenure", "abc"),
        ("MonthlyCharges", None),
        ("MonthlyCharges", float("inf")),
        ("SeniorCitizen", 2),
    ],
)
def test_bad_values_are_reported_with_their_row(customers, column, value):
    rows = customers.head(3).astype(object)
    rows.iloc[1, rows.columns.get_loc(column)] = value
    valid, problems = validate_customers(rows)
    assert len(valid) == 2
    assert problems[["Row", "Column"]].values.tolist() == [[3, column]]


def test_impossible_service_combinations_are_rejected(customers):
    no_internet = customers[customers["InternetService"] == "No"].head(1)
    _, problems = validate_customers(no_internet.assign(StreamingTV="Yes"))
    assert problems["Column"].tolist() == ["StreamingTV"]
    no_phone = customers[customers["PhoneService"] == "No"].head(1)
    _, problems = validate_customers(no_phone.assign(MultipleLines="Yes"))
    assert problems["Column"].tolist() == ["MultipleLines"]


def test_unusable_files_raise_clear_errors(customers):
    with pytest.raises(ValueError, match="Missing required columns: Contract"):
        validate_customers(customers.drop(columns="Contract"))
    with pytest.raises(ValueError, match="no customers"):
        validate_customers(customers.head(0))
    doubled = pd.concat([customers, customers[["Contract"]]], axis=1)
    with pytest.raises(ValueError, match="Duplicate column"):
        validate_customers(doubled)


def test_gender_and_total_charges_are_optional(customers):
    valid, problems = validate_customers(customers[config.INPUT_COLUMNS].head(5))
    assert problems.empty
    assert len(valid) == 5
