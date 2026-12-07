"""Weeks 13-15: end-to-end test of the whole pipeline on a fresh copy of the project.

A fresh clone has no db/school.db (it is git-ignored). The test copies the
project without the database, starts the Streamlit app in a separate Python
process and checks that it:
  1. builds the SQL database from data/raw/*.csv on first start,
  2. builds the quarter 1-3 features in SQL and scores them with the saved model,
  3. renders every tab without errors, with the same predictions that were saved
     in weeks 9-10 (data/processed/student_risk_final.csv).
"""
import shutil
import sqlite3
import subprocess
import sys
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
COPY_ITEMS = ["app", "scripts", "sql", "models", "data", ".streamlit"]

CHECK_APP = textwrap.dedent("""
    import sys
    import pandas as pd
    from pathlib import Path
    from streamlit.testing.v1 import AppTest

    root = Path.cwd()
    at = AppTest.from_file(str(root / "app" / "streamlit_app.py"), default_timeout=300).run()
    assert not at.exception, at.exception
    assert (root / "db" / "school.db").exists(), "database was not built"
    assert at.metric[0].value == "240", at.metric[0].value
    assert [t.label for t in at.tabs] == ["📊 Overview", "📋 Students", "👤 Student profile", "🤖 Model"]

    sys.path.insert(0, str(root / "app"))
    import dashboard_data as dd
    scored = dd.score(dd.load_school_features(), dd.load_artifact())
    saved = pd.read_csv(root / "data" / "processed" / "student_risk_final.csv")
    merged = scored.merge(saved, on="student_code")
    assert len(merged) == 240
    assert (merged["risk"] == merged["predicted_risk"]).all()
    print("E2E OK", dict(scored["risk"].value_counts()))
""")


def test_fresh_clone_builds_database_and_serves_predictions(tmp_path):
    for item in COPY_ITEMS:
        shutil.copytree(ROOT / item, tmp_path / item,
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    assert not (tmp_path / "db" / "school.db").exists()

    result = subprocess.run([sys.executable, "-c", CHECK_APP], cwd=tmp_path,
                            capture_output=True, text=True, timeout=600)
    assert result.returncode == 0, result.stdout[-2000:] + result.stderr[-3000:]
    assert "E2E OK" in result.stdout

    with sqlite3.connect(tmp_path / "db" / "school.db") as conn:
        counts = {table: conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
                  for table in ("students", "marks", "attendance", "student_analytics")}
        fk_violations = conn.execute("PRAGMA foreign_key_check").fetchall()
    assert counts["students"] == 240 and counts["student_analytics"] == 240
    assert counts["marks"] > 0 and counts["attendance"] > 0
    assert fk_violations == []
