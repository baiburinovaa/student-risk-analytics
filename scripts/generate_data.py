"""Generate a synthetic, anonymized school dataset into data/raw/*.csv.

Stands in for the real school export until the mentor provides it. The files
are deliberately a little messy (missing values, duplicate rows, inconsistent
status spelling, a few impossible scores) so that the import and EDA steps
have something realistic to clean.
"""
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"

SEED = 42
ACADEMIC_YEAR = "2025-2026"
GRADE_LEVELS = [7, 8, 9, 10]
SECTIONS = ["A", "B"]
CLASS_SIZE = 30
SUBJECTS = ["Mathematics", "Kazakh Language", "English", "Physics", "History", "Informatics"]
LESSONS_PER_DAY = 4
HOMEWORK_PER_WEEK = 3
N_TRANSFERS = 6  # students who joined at the start of quarter 3

QUARTERS = {
    1: (date(2025, 9, 1), date(2025, 10, 24)),
    2: (date(2025, 11, 3), date(2025, 12, 26)),
    3: (date(2026, 1, 8), date(2026, 3, 20)),
    4: (date(2026, 3, 30), date(2026, 5, 25)),
}
HOLIDAYS = {date(2025, 12, 16), date(2026, 5, 1), date(2026, 5, 7)}

ASSESSMENTS = [("FA", 4, 10), ("SOR", 2, 20), ("SOCH", 1, 40)]  # type, per quarter, max score
NOISE_SD = {"FA": 8.0, "SOR": 6.5, "SOCH": 5.5}

NEGATIVE_CATEGORIES = ["disruption", "no_uniform", "phone_use", "conflict", "unprepared"]
POSITIVE_CATEGORIES = ["olympiad", "helping_peers", "active_in_class", "volunteering"]

rng = np.random.default_rng(SEED)


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def school_days(start, end):
    days = []
    day = start
    while day <= end:
        if day.weekday() < 5 and day not in HOLIDAYS:
            days.append(day)
        day += timedelta(days=1)
    return days


def build_classes_and_students():
    classes, students = [], []
    student_id = 0
    for grade in GRADE_LEVELS:
        for section in SECTIONS:
            class_id = len(classes) + 1
            classes.append((class_id, grade, section, ACADEMIC_YEAR))
            for _ in range(CLASS_SIZE):
                student_id += 1
                students.append({
                    "student_id": student_id,
                    "student_code": f"S{student_id:04d}",
                    "gender": rng.choice(["F", "M"]),
                    "birth_year": 2025 - grade - 6 + int(rng.choice([-1, 0, 0, 0, 1])),
                    "class_id": class_id,
                    "enrolled_on": QUARTERS[1][0].isoformat(),
                })
    classes = pd.DataFrame(classes, columns=["class_id", "grade_level", "section", "academic_year"])
    students = pd.DataFrame(students)
    transfers = rng.choice(students.index, size=N_TRANSFERS, replace=False)
    students.loc[transfers, "enrolled_on"] = QUARTERS[3][0].isoformat()
    return classes, students


def main():
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    classes, students = build_classes_and_students()
    n = len(students)
    subjects = pd.DataFrame({"subject_id": range(1, len(SUBJECTS) + 1), "name": SUBJECTS})

    # Hidden traits that drive every observable metric.
    ability = rng.normal(0, 1, n)
    diligence = 0.5 * ability + np.sqrt(0.75) * rng.normal(0, 1, n)
    trend = rng.normal(0, 0.2, n)                       # change per quarter
    trend[rng.random(n) < 0.08] -= 0.55                 # students who slip during the year
    class_effect = rng.normal(0, 0.2, len(classes))[students["class_id"].to_numpy() - 1]
    affinity = rng.normal(0, 0.45, (n, len(SUBJECTS)))  # per-subject strength
    first_quarter = np.where(students["enrolled_on"] == QUARTERS[3][0].isoformat(), 3, 1)
    student_ids = students["student_id"].to_numpy()
    class_ids = students["class_id"].to_numpy()

    # ---- attendance -------------------------------------------------------
    attendance_parts = []
    absence_rate = np.zeros((n, 5))
    lesson_counter = 0
    days_by_quarter = {q: school_days(*span) for q, span in QUARTERS.items()}
    for quarter, days in days_by_quarter.items():
        active = first_quarter <= quarter
        drift = trend * (quarter - 1)
        p_day_absent = np.minimum(sigmoid(-3.3 - 0.75 * diligence - 0.7 * drift), 0.3)
        p_skip = sigmoid(-4.6 - 0.8 * diligence - 0.7 * drift)
        p_late = sigmoid(-3.4 - 0.6 * diligence)
        p_unexcused = sigmoid(-0.4 - 0.9 * diligence)
        missed = np.zeros(n)
        for day in days:
            day_absent = rng.random(n) < p_day_absent
            day_unexcused = rng.random(n) < p_unexcused
            for _ in range(LESSONS_PER_DAY):
                subject_id = lesson_counter % len(SUBJECTS) + 1
                lesson_counter += 1
                skipped = rng.random(n) < p_skip
                status = np.where(rng.random(n) < p_late, "late", "present").astype(object)
                status[day_absent] = np.where(day_unexcused[day_absent],
                                              "absent_unexcused", "absent_excused")
                status[skipped & ~day_absent] = "absent_unexcused"
                missed += day_absent | skipped
                attendance_parts.append(pd.DataFrame({
                    "student_id": student_ids[active],
                    "subject_id": subject_id,
                    "lesson_date": day.isoformat(),
                    "quarter": quarter,
                    "status": status[active],
                }))
            lesson_counter += 1  # shift the timetable so subjects rotate over weekdays
        absence_rate[:, quarter] = missed / (len(days) * LESSONS_PER_DAY)
    attendance = pd.concat(attendance_parts, ignore_index=True)

    # ---- marks ------------------------------------------------------------
    mark_parts = []
    for quarter, days in days_by_quarter.items():
        active = first_quarter <= quarter
        base = (66 + 12 * ability + 5 * diligence + 6 * class_effect
                + 6 * trend * (quarter - 1) - 70 * (absence_rate[:, quarter] - 0.05))
        p_missed = np.clip(0.008 + 0.25 * absence_rate[:, quarter], 0, 0.3)
        for subject_idx in range(len(SUBJECTS)):
            for kind, count, max_score in ASSESSMENTS:
                pool = days[-8:] if kind == "SOCH" else days[5:-8]
                # distinct dates, so (student, subject, date, type) identifies a mark
                for day_idx in rng.choice(len(pool), size=count, replace=False):
                    assessed_on = pool[day_idx]
                    pct = base + 9 * affinity[:, subject_idx] + rng.normal(0, NOISE_SD[kind], n)
                    score = np.round(np.clip(pct, 0, 100) / 100 * max_score)
                    score[rng.random(n) < p_missed] = np.nan
                    mark_parts.append(pd.DataFrame({
                        "student_id": student_ids[active],
                        "subject_id": subject_idx + 1,
                        "assessed_on": assessed_on.isoformat(),
                        "quarter": quarter,
                        "assessment_type": kind,
                        "score": score[active],
                        "max_score": max_score,
                    }))
    marks = pd.concat(mark_parts, ignore_index=True)

    # ---- activity logs ----------------------------------------------------
    activity_parts = []
    homework_counter = 0
    for quarter, days in days_by_quarter.items():
        active = first_quarter <= quarter
        drift = trend * (quarter - 1)
        weeks = sorted({d - timedelta(days=d.weekday()) for d in days})
        for week_start in weeks:
            week_days = [d for d in days if d - timedelta(days=d.weekday()) == week_start]

            logins = rng.poisson(np.exp(0.9 + 0.4 * diligence + 0.3 * drift))
            logins[~active] = 0
            who = np.repeat(np.arange(n), logins)
            activity_parts.append(pd.DataFrame({
                "student_id": student_ids[who],
                "subject_id": np.nan,
                "activity_date": [week_days[i].isoformat()
                                  for i in rng.integers(len(week_days), size=len(who))],
                "quarter": quarter,
                "activity_type": "lms_login",
                "duration_min": np.round(rng.lognormal(3.0 + 0.2 * diligence[who], 0.5), 0),
            }))

            for _ in range(HOMEWORK_PER_WEEK):
                subject_id = homework_counter % len(SUBJECTS) + 1
                homework_counter += 1
                due = week_days[rng.integers(len(week_days))]
                p_on_time = sigmoid(1.5 + 1.0 * diligence + 0.8 * drift)
                roll = rng.random(n)
                status = np.where(roll < p_on_time, "homework_on_time",
                                  np.where(roll < p_on_time + (1 - p_on_time) * 0.4,
                                           "homework_late", "homework_missing"))
                activity_parts.append(pd.DataFrame({
                    "student_id": student_ids[active],
                    "subject_id": subject_id,
                    "activity_date": due.isoformat(),
                    "quarter": quarter,
                    "activity_type": status[active],
                    "duration_min": np.nan,
                }))

        clubs = rng.poisson(np.exp(0.2 + 0.35 * diligence))
        clubs[~active] = 0
        who = np.repeat(np.arange(n), clubs)
        activity_parts.append(pd.DataFrame({
            "student_id": student_ids[who],
            "subject_id": np.nan,
            "activity_date": [days[i].isoformat() for i in rng.integers(len(days), size=len(who))],
            "quarter": quarter,
            "activity_type": "extracurricular",
            "duration_min": rng.choice([45, 60, 90, 120], size=len(who)).astype(float),
        }))
    activity = pd.concat(activity_parts, ignore_index=True)

    # ---- behavior records -------------------------------------------------
    behavior_parts = []
    for quarter, days in days_by_quarter.items():
        active = first_quarter <= quarter
        drift = trend * (quarter - 1)
        for kind, categories, rate in [
            ("negative", NEGATIVE_CATEGORIES, np.exp(-0.9 - 0.75 * diligence - 0.8 * drift)),
            ("positive", POSITIVE_CATEGORIES, np.exp(-0.8 + 0.4 * diligence + 0.25 * ability)),
        ]:
            counts = rng.poisson(rate)
            counts[~active] = 0
            who = np.repeat(np.arange(n), counts)
            behavior_parts.append(pd.DataFrame({
                "student_id": student_ids[who],
                "record_date": [days[i].isoformat()
                                for i in rng.integers(len(days), size=len(who))],
                "quarter": quarter,
                "kind": kind,
                "category": rng.choice(categories, size=len(who)),
            }))
    behavior = pd.concat(behavior_parts, ignore_index=True)

    # ---- make the raw export imperfect ------------------------------------
    students.loc[rng.random(n) < 0.03, "gender"] = np.nan
    students["birth_year"] = students["birth_year"].astype("Int64")
    students.loc[rng.random(n) < 0.015, "birth_year"] = pd.NA

    messy = rng.random(len(attendance)) < 0.01
    variants = {"present": "Present", "late": " late", "absent_excused": "Absent_Excused",
                "absent_unexcused": "ABSENT_UNEXCUSED "}
    attendance.loc[messy, "status"] = attendance.loc[messy, "status"].map(variants)
    attendance = pd.concat([attendance, attendance.sample(frac=0.003, random_state=SEED)],
                           ignore_index=True)

    impossible = marks.sample(n=25, random_state=SEED).index
    marks.loc[impossible, "score"] = marks.loc[impossible, "max_score"] + 5
    marks = pd.concat([marks, marks.sample(frac=0.003, random_state=SEED + 1)], ignore_index=True)

    login_rows = activity.index[activity["activity_type"] == "lms_login"]
    lost = rng.choice(login_rows, size=int(len(login_rows) * 0.08), replace=False)
    activity.loc[lost, "duration_min"] = np.nan
    activity["subject_id"] = activity["subject_id"].astype("Int64")

    tables = {
        "classes": classes,
        "subjects": subjects,
        "students": students,
        "marks": marks,
        "attendance": attendance,
        "activity_logs": activity,
        "behavior_records": behavior,
    }
    for name, frame in tables.items():
        frame.to_csv(RAW_DIR / f"{name}.csv", index=False)
        print(f"{name:<17} {len(frame):>7} rows -> data/raw/{name}.csv")


if __name__ == "__main__":
    main()
