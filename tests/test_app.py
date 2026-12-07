"""Tests for the weeks 11-12 dashboard.  Run:  python -m pytest tests"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "app"))
import dashboard_data as dd  # noqa: E402

APP = str(ROOT / "app" / "streamlit_app.py")


def test_scores_match_saved_final_predictions():
    artifact = dd.load_artifact()
    scored = dd.score(dd.load_school_features(), artifact)
    saved = pd.read_csv(ROOT / "data" / "processed" / "student_risk_final.csv")
    merged = scored.merge(saved, on="student_code", suffixes=("", "_saved"))
    assert len(merged) == 240
    assert (merged["risk"] == merged["predicted_risk"]).all()
    assert np.allclose(merged["p_high"], merged["p_high_saved"], atol=1e-3)


def test_threshold_changes_number_of_high_alerts():
    artifact, features = dd.load_artifact(), dd.load_school_features()
    strict = (dd.score(features, artifact, 0.9)["risk"] == "High").sum()
    loose = (dd.score(features, artifact, 0.2)["risk"] == "High").sum()
    assert loose > strict


def test_upload_roundtrip_csv_and_excel():
    template = dd.template_frame(20)
    for name, data in [("t.csv", template.to_csv(index=False).encode()), ("t.xlsx", dd.to_excel_bytes(template))]:
        frame = dd.read_upload(name, data)
        assert dd.validate_upload(frame) == []
        assert len(dd.score(frame, dd.load_artifact())) == 20


def test_validation_reports_problems():
    template = dd.template_frame(5)
    assert any("Missing columns" in p for p in dd.validate_upload(template.drop(columns=["q3_pct"])))
    broken = template.copy()
    broken.loc[0, "avg_pct_q1q3"] = np.nan
    assert any("Empty values" in p for p in dd.validate_upload(broken))
    assert any("Duplicate" in p for p in dd.validate_upload(pd.concat([template, template.head(1)])))


def test_app_runs_with_database_and_filters():
    at = AppTest.from_file(APP, default_timeout=120).run()
    assert not at.exception
    assert at.metric[0].value == "240"
    at.sidebar.multiselect[0].set_value(["7A"]).run()          # class filter
    assert at.metric[0].value == "30"
    at.sidebar.selectbox[0].set_value("Mathematics").run()      # subject filter
    at.sidebar.multiselect[1].set_value(["High"]).run()         # risk filter
    assert not at.exception
    assert at.metric[1].value.startswith(at.metric[0].value + " ")  # only High students left


def test_app_upload_mode_waits_for_file():
    at = AppTest.from_file(APP, default_timeout=120).run()
    at.sidebar.radio[0].set_value("Upload CSV / Excel").run()
    assert not at.exception
    assert at.title[0].value == "Upload student data"
