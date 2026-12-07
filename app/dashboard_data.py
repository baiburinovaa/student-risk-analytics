"""Weeks 11-12: data and model layer of the Streamlit dashboard.

Kept free of Streamlit calls so it can be tested and reused: loads the saved
model artifact and the SQL data, reads uploaded CSV / Excel files, and turns a
quarter 1-3 feature table into risk predictions.
"""
import io
import sqlite3
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import risk_model as rm  # noqa: E402

MODEL_PATH = ROOT / "models" / "risk_model_final.joblib"
DB_PATH = ROOT / "db" / "school.db"

RISK_ORDER = ["High", "Medium", "Low"]
RISK_COLORS = {"High": "#D64533", "Medium": "#E0952B", "Low": "#3C9D5D"}
RISK_ICONS = {"High": "🔴", "Medium": "🟠", "Low": "🟢"}

# Columns an uploaded file must have: the per-student quarter 1-3 table that
# sql/04_early_warning_features.sql produces (final_pct is optional).
ID_COLUMNS = ["student_code", "class_name", "grade_level"]
REQUIRED_COLUMNS = ID_COLUMNS + [
    "is_transfer", "lessons_q1q3", "unexcused_q1q3", "excused_q1q3", "late_q1q3",
    "q1_attendance", "q2_attendance", "q3_attendance", "q1_pct", "q2_pct", "q3_pct",
    "avg_pct_q1q3", "formative_q1q3", "weakest_subject_q1q3", "failing_subjects_q1q3",
    "missed_assessments_q1q3", "assessments_q1q3", "lms_logins_q1q3", "avg_lms_minutes_q1q3",
    "homework_on_time_q1q3", "homework_missing_q1q3", "q1_homework_on_time", "q3_homework_on_time",
    "extracurricular_q1q3", "positive_q1q3", "negative_q1q3",
]
# Gaps that are expected: quarters a mid-year transfer student did not attend
OPTIONAL_GAPS = ["q1_attendance", "q2_attendance", "q1_pct", "q2_pct", "q1_homework_on_time"]

SUBJECT_SCORES_SQL = """
WITH subject_quarter AS (
    SELECT student_id, subject_id, quarter,
           AVG(CASE WHEN assessment_type = 'SOR'  THEN 100.0 * score / max_score END) AS sor_pct,
           AVG(CASE WHEN assessment_type = 'SOCH' THEN 100.0 * score / max_score END) AS soch_pct
    FROM marks
    WHERE score IS NOT NULL AND quarter <= 3
    GROUP BY student_id, subject_id, quarter
)
SELECT st.student_code,
       sub.name AS subject,
       ROUND(AVG(CASE WHEN sor_pct IS NOT NULL AND soch_pct IS NOT NULL
                      THEN 0.5 * sor_pct + 0.5 * soch_pct
                      ELSE COALESCE(soch_pct, sor_pct) END), 1) AS subject_pct
FROM subject_quarter sq
JOIN students st ON st.student_id = sq.student_id
JOIN subjects sub ON sub.subject_id = sq.subject_id
GROUP BY st.student_code, sub.name
"""


def ensure_database(db_path=DB_PATH):
    """Build db/school.db from data/raw/*.csv if it is missing (fresh clone or cloud deployment).

    Returns True when the database had to be built."""
    if Path(db_path).exists():
        return False
    import build_analytics
    import import_data
    import setup_db
    setup_db.main()
    import_data.main()
    build_analytics.main()
    return True


def load_artifact(path=MODEL_PATH):
    return joblib.load(path)


def load_school_features(db_path=DB_PATH):
    """Quarter 1-3 feature table for every student, built by the weeks 7-8 SQL query."""
    raw = rm.load_raw_features(db_path)
    return raw.drop(columns=["student_id", "final_grade"])


def load_subject_scores(db_path=DB_PATH):
    """Long table: student_code, subject, Q1-Q3 subject score in %."""
    with sqlite3.connect(db_path) as conn:
        return pd.read_sql(SUBJECT_SCORES_SQL, conn)


def read_upload(name, data):
    """Read an uploaded CSV or Excel file into a DataFrame."""
    suffix = Path(name).suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(io.BytesIO(data))
    if suffix in (".xlsx", ".xls"):
        return pd.read_excel(io.BytesIO(data))
    raise ValueError(f"Unsupported file type '{suffix}'. Upload a .csv or .xlsx file.")


def validate_upload(frame):
    """Return a list of problems; an empty list means the file can be scored."""
    problems = []
    missing = [c for c in REQUIRED_COLUMNS if c not in frame.columns]
    if missing:
        problems.append("Missing columns: " + ", ".join(missing))
        return problems
    if frame.empty:
        problems.append("The file has no rows.")
    if frame["student_code"].duplicated().any():
        problems.append("Duplicate student_code values: "
                        + ", ".join(frame.loc[frame["student_code"].duplicated(), "student_code"].astype(str)[:5]))
    numeric = [c for c in REQUIRED_COLUMNS if c not in ("student_code", "class_name")]
    bad = [c for c in numeric if not pd.api.types.is_numeric_dtype(frame[c])]
    if bad:
        problems.append("Columns must be numeric: " + ", ".join(bad))
    must_fill = [c for c in numeric if c not in OPTIONAL_GAPS and c not in bad and frame[c].isna().any()]
    if must_fill:
        problems.append("Empty values in: " + ", ".join(must_fill))
    if not bad and (frame["lessons_q1q3"] <= 0).any():
        problems.append("lessons_q1q3 must be greater than 0 for every student.")
    return problems


def template_frame(n=5):
    """A few real rows from the school database, used as the downloadable upload template."""
    return load_school_features()[REQUIRED_COLUMNS + ["final_pct"]].head(n)


def to_excel_bytes(frame):
    buffer = io.BytesIO()
    frame.to_excel(buffer, index=False)
    return buffer.getvalue()


def score(features, artifact, high_threshold=None):
    """Engineer the features, run the model and attach risk labels and probabilities."""
    threshold = artifact["high_threshold"] if high_threshold is None else high_threshold
    df = rm.engineer_features(features)
    proba = artifact["model"].predict_proba(df[artifact["features"]])
    high = artifact["labels"].index("High")
    lower = proba[:, :high].argmax(axis=1)
    pred = np.where(proba[:, high] >= threshold, high, lower)
    df["p_low"], df["p_medium"], df["p_high"] = proba.T
    df["risk"] = np.array(artifact["labels"])[pred]
    df["risk_badge"] = df["risk"].map(lambda r: f"{RISK_ICONS[r]} {r}")
    if "risk_group" in df:
        df["actual_risk"] = np.array(rm.RISK_LABELS)[df["risk_group"]]
    return df


def warning_signals(student, cohort):
    """Plain-language reasons why a student looks at risk, compared with the cohort median."""
    checks = [
        ("avg_pct_q1q3", "Average score Q1–Q3", "{:.1f} %", lambda v, m: v < m - 10),
        ("score_slope", "Score trend per quarter", "{:+.1f} pts", lambda v, m: v < -2),
        ("attendance_q1q3", "Attendance", "{:.1%}", lambda v, m: v < m - 0.03),
        ("unexcused_per100", "Unexcused absences per 100 lessons", "{:.1f}", lambda v, m: v > m + 1.5),
        ("homework_missing_q1q3", "Homework missing", "{:.1%}", lambda v, m: v > m + 0.05),
        ("negative_per100", "Negative behavior remarks per 100 lessons", "{:.2f}", lambda v, m: v > m + 0.3),
        ("failing_subjects_q1q3", "Failing subjects (< 40 %)", "{:.0f}", lambda v, m: v >= 1),
    ]
    rows = []
    for column, label, fmt, is_warning in checks:
        value, median = student[column], cohort[column].median()
        rows.append({"": "⚠️" if is_warning(value, median) else "✓", "signal": label,
                     "student": fmt.format(value), "school median": fmt.format(median)})
    return pd.DataFrame(rows)
