"""Weeks 3-4: build the unified student_analytics table and export it to CSV."""
import sqlite3
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DB_PATH = ROOT / "db" / "school.db"
QUERY_PATH = ROOT / "sql" / "03_student_analytics.sql"
OUT_PATH = ROOT / "data" / "processed" / "student_analytics.csv"


def main():
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(DB_PATH) as conn:
        conn.executescript(QUERY_PATH.read_text(encoding="utf-8"))
        frame = pd.read_sql("SELECT * FROM student_analytics", conn)
    frame.to_csv(OUT_PATH, index=False)
    print(f"student_analytics: {frame.shape[0]} students x {frame.shape[1]} columns")
    print(f"Exported to {OUT_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
