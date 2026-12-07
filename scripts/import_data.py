"""Weeks 3-4: load the raw CSV exports from data/raw/ into the SQL database.

Only structural problems are fixed here (duplicate rows, inconsistent
spelling, values that violate the schema). Genuinely missing values are kept
as NULL and handled later in the EDA notebook.
"""
import sqlite3
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
DB_PATH = ROOT / "db" / "school.db"

# Parent tables first so foreign keys resolve.
LOAD_ORDER = ["classes", "subjects", "students", "marks", "attendance",
              "activity_logs", "behavior_records"]

# Natural keys of the tables whose export can repeat a record. Event logs have
# no natural key (two identical LMS sessions on one day are legitimate).
NATURAL_KEYS = {
    "students": ["student_code"],
    "marks": ["student_id", "subject_id", "assessed_on", "assessment_type"],
    "attendance": ["student_id", "subject_id", "lesson_date"],
}


def clean_students(frame, report):
    frame["gender"] = frame["gender"].str.strip().str.upper()
    return frame


def clean_marks(frame, report):
    impossible = frame["score"] > frame["max_score"]
    frame.loc[impossible, "score"] = None
    report["scores above max_score set to NULL"] = int(impossible.sum())
    return frame


def clean_attendance(frame, report):
    normalized = frame["status"].str.strip().str.lower()
    report["status values normalized"] = int((normalized != frame["status"]).sum())
    frame["status"] = normalized
    return frame


CLEANERS = {"students": clean_students, "marks": clean_marks, "attendance": clean_attendance}


def load_table(conn, name):
    frame = pd.read_csv(RAW_DIR / f"{name}.csv")
    report = {"rows read": len(frame)}

    if name in NATURAL_KEYS:
        deduplicated = frame.drop_duplicates(subset=NATURAL_KEYS[name])
        report["duplicate rows dropped"] = len(frame) - len(deduplicated)
        frame = deduplicated.copy()

    if name in CLEANERS:
        frame = CLEANERS[name](frame, report)

    frame = frame.astype(object).where(frame.notna(), None)
    columns = ", ".join(frame.columns)
    placeholders = ", ".join("?" for _ in frame.columns)
    conn.executemany(f"INSERT INTO {name} ({columns}) VALUES ({placeholders})",
                     frame.itertuples(index=False, name=None))
    report["rows inserted"] = conn.execute(f"SELECT COUNT(*) FROM {name}").fetchone()[0]
    return report


def main():
    if not DB_PATH.exists():
        raise SystemExit("Database not found - run scripts/setup_db.py first.")
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("PRAGMA foreign_keys = ON")
        for name in reversed(LOAD_ORDER):
            conn.execute(f"DELETE FROM {name}")
        for name in LOAD_ORDER:
            report = load_table(conn, name)
            details = ", ".join(f"{key}: {value}" for key, value in report.items())
            print(f"{name:<17} {details}")
        violations = conn.execute("PRAGMA foreign_key_check").fetchall()
    print(f"Foreign key violations: {len(violations)}")


if __name__ == "__main__":
    main()
