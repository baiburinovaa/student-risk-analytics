"""Show one student's profile from the database.

Usage:
    python scripts/student_profile.py S0005     # a specific student
    python scripts/student_profile.py           # a random student
    python scripts/student_profile.py --list    # all student codes with class and final grade
"""
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DB_PATH = ROOT / "db" / "school.db"

SUBJECT_QUERY = """
SELECT sub.name,
       ROUND(AVG(100.0 * m.score / m.max_score), 1) AS avg_pct,
       SUM(CASE WHEN m.score IS NULL THEN 1 ELSE 0 END) AS missed
FROM marks m
JOIN subjects sub ON sub.subject_id = m.subject_id
JOIN students s   ON s.student_id = m.student_id
WHERE s.student_code = ?
GROUP BY sub.subject_id
ORDER BY sub.name
"""


def fmt(value, suffix=""):
    return "-" if value is None else f"{value}{suffix}"


def list_students(conn):
    rows = conn.execute("SELECT student_code, class_name, final_pct, final_grade "
                        "FROM student_analytics ORDER BY student_code")
    for row in rows:
        print(f"{row['student_code']}  {row['class_name']:<4} "
              f"final {row['final_pct']:>5.1f} %  grade {row['final_grade']}")


def show_student(conn, code):
    if code is None:
        row = conn.execute("SELECT * FROM student_analytics ORDER BY RANDOM() LIMIT 1").fetchone()
    else:
        row = conn.execute("SELECT * FROM student_analytics WHERE student_code = ?",
                           (code.upper(),)).fetchone()
    if row is None:
        raise SystemExit(f"Student {code} not found. Use --list to see all codes.")

    print(f"Student {row['student_code']}  |  class {row['class_name']}  |  "
          f"gender {fmt(row['gender'])}  |  born {fmt(row['birth_year'])}  |  "
          f"enrolled {row['enrolled_on']}")
    print("-" * 78)
    print(f"Final score : {row['final_pct']} %  ->  grade {row['final_grade']}")
    print("Quarters    : " + "   ".join(
        f"Q{q} {fmt(row[f'q{q}_pct'], ' %')}" for q in range(1, 5)))
    print(f"Attendance  : {100 * row['attendance_rate']:.1f} % of {row['lessons_total']} lessons  "
          f"(unexcused {row['unexcused_absences']}, excused {row['excused_absences']}, "
          f"late {row['late_count']})")
    print(f"Homework    : {100 * row['homework_on_time_rate']:.1f} % on time  "
          f"(late {row['homework_late']}, missing {row['homework_missing']} "
          f"of {row['homework_assigned']})")
    print(f"LMS         : {row['lms_logins']} logins, {fmt(row['avg_lms_minutes'])} min on average")
    print(f"Behavior    : {row['positive_remarks']} positive, {row['negative_remarks']} negative remarks; "
          f"{row['extracurricular_count']} extracurricular activities")
    print(f"Assessments : {row['missed_assessments']} missed")
    print("\nAverage mark by subject:")
    for subject in conn.execute(SUBJECT_QUERY, (row["student_code"],)):
        bar = "#" * int((subject["avg_pct"] or 0) / 4)
        print(f"  {subject['name']:<16} {fmt(subject['avg_pct']):>5} %  {bar}")


def main():
    if not DB_PATH.exists():
        raise SystemExit("Database not found - run setup_db.py, import_data.py, build_analytics.py.")
    argument = sys.argv[1] if len(sys.argv) > 1 else None
    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        if argument == "--list":
            list_students(conn)
        else:
            show_student(conn, argument)


if __name__ == "__main__":
    main()
