"""Run every dashboard page the way Streamlit does and use its main controls."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from churn.reports import to_csv

ROOT = Path(__file__).resolve().parent.parent
PAGES = sorted(path.name for path in (ROOT / "views").glob("*.py"))


def open_page(name: str) -> AppTest:
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    app.switch_page(f"views/{name}").run()
    assert not app.exception
    return app


@pytest.mark.parametrize("page", PAGES)
def test_page_loads(page):
    assert open_page(page).title


def test_filters_that_match_nobody_show_a_message():
    app = open_page("patterns.py")
    app.multiselect[1].set_value(["No"])
    app.multiselect[2].set_value(["New, high spend"]).run()
    assert not app.exception
    assert "No customers match" in app.info[0].value


def test_prediction_changes_with_contract_and_handles_no_internet():
    app = open_page("predict.py")
    before = app.metric[0].value
    app.selectbox(key="customer-Contract").set_value("Two year").run()
    assert app.metric[0].value != before
    app.selectbox(key="customer-InternetService").set_value("No").run()
    assert not app.exception
    assert not app.error
    assert app.selectbox(key="customer-StreamingTV").disabled


def test_batch_upload_scores_good_rows_and_reports_bad_ones(customers):
    rows = customers.head(20).astype({"Contract": object})
    rows.loc[rows.index[0], "Contract"] = "Forever"
    app = open_page("batch.py")
    app.file_uploader[0].upload("customers.csv", to_csv(rows), "text/csv").run()
    assert not app.exception
    assert "1 of 20 rows were skipped" in app.warning[0].value
    assert app.metric[0].value == "19"


@pytest.mark.parametrize("content", [b"", b"a,b\n1,2\n", b"\xff\xfe\x00bad"])
def test_batch_rejects_unreadable_files(content):
    app = open_page("batch.py")
    app.file_uploader[0].upload("bad.csv", content, "text/csv").run()
    assert not app.exception
    assert app.error


def test_monitoring_flags_the_simulated_shift():
    app = open_page("monitoring.py")
    assert app.success
    app.segmented_control[0].set_value("Simulated shift").run()
    assert not app.exception
    assert app.error
