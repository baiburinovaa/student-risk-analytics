"""Weeks 1-2: create the SQLite database from sql/01_schema.sql."""
import sqlite3
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DB_PATH = ROOT / "db" / "school.db"
SCHEMA_PATH = ROOT / "sql" / "01_schema.sql"


def main():
    DB_PATH.parent.mkdir(exist_ok=True)
    with sqlite3.connect(DB_PATH) as conn:
        conn.executescript(SCHEMA_PATH.read_text(encoding="utf-8"))
        tables = [row[0] for row in conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' ORDER BY name")]
    print(f"Database created: {DB_PATH}")
    print("Tables:", ", ".join(tables))


if __name__ == "__main__":
    main()
