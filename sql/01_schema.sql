-- Weeks 1-2: relational schema for the student academic-risk project.
-- Written in portable SQL: runs on SQLite as-is and on PostgreSQL after
-- replacing "INTEGER PRIMARY KEY" with "SERIAL PRIMARY KEY" where auto-ids are wanted.
--
-- Target metrics agreed with the school mentor:
--   grades      -> marks
--   attendance  -> attendance
--   engagement  -> activity_logs, behavior_records
--
-- Students are anonymized: no names, only a generated student_code.

PRAGMA foreign_keys = ON;

DROP TABLE IF EXISTS student_analytics;
DROP TABLE IF EXISTS behavior_records;
DROP TABLE IF EXISTS activity_logs;
DROP TABLE IF EXISTS attendance;
DROP TABLE IF EXISTS marks;
DROP TABLE IF EXISTS students;
DROP TABLE IF EXISTS subjects;
DROP TABLE IF EXISTS classes;

CREATE TABLE classes (
    class_id      INTEGER PRIMARY KEY,
    grade_level   INTEGER NOT NULL CHECK (grade_level BETWEEN 1 AND 11),
    section       TEXT    NOT NULL,
    academic_year TEXT    NOT NULL,
    UNIQUE (grade_level, section, academic_year)
);

CREATE TABLE subjects (
    subject_id INTEGER PRIMARY KEY,
    name       TEXT NOT NULL UNIQUE
);

CREATE TABLE students (
    student_id   INTEGER PRIMARY KEY,
    student_code TEXT    NOT NULL UNIQUE,          -- anonymized identifier
    gender       TEXT    CHECK (gender IN ('F', 'M')),
    birth_year   INTEGER CHECK (birth_year BETWEEN 2000 AND 2025),
    class_id     INTEGER NOT NULL REFERENCES classes (class_id),
    enrolled_on  DATE    NOT NULL
);

-- assessment_type: FA = formative assessment, SOR = summative for a unit,
-- SOCH = summative for the quarter. A NULL score means the assessment was missed.
CREATE TABLE marks (
    mark_id         INTEGER PRIMARY KEY,
    student_id      INTEGER NOT NULL REFERENCES students (student_id),
    subject_id      INTEGER NOT NULL REFERENCES subjects (subject_id),
    assessed_on     DATE    NOT NULL,
    quarter         INTEGER NOT NULL CHECK (quarter BETWEEN 1 AND 4),
    assessment_type TEXT    NOT NULL CHECK (assessment_type IN ('FA', 'SOR', 'SOCH')),
    score           REAL    CHECK (score >= 0),
    max_score       REAL    NOT NULL CHECK (max_score > 0),
    CHECK (score IS NULL OR score <= max_score)
);

CREATE TABLE attendance (
    attendance_id INTEGER PRIMARY KEY,
    student_id    INTEGER NOT NULL REFERENCES students (student_id),
    subject_id    INTEGER NOT NULL REFERENCES subjects (subject_id),
    lesson_date   DATE    NOT NULL,
    quarter       INTEGER NOT NULL CHECK (quarter BETWEEN 1 AND 4),
    status        TEXT    NOT NULL
                  CHECK (status IN ('present', 'late', 'absent_excused', 'absent_unexcused')),
    UNIQUE (student_id, subject_id, lesson_date)
);

-- Engagement events. subject_id is filled for homework, duration_min for
-- LMS sessions and extracurricular activities.
CREATE TABLE activity_logs (
    log_id        INTEGER PRIMARY KEY,
    student_id    INTEGER NOT NULL REFERENCES students (student_id),
    subject_id    INTEGER REFERENCES subjects (subject_id),
    activity_date DATE    NOT NULL,
    quarter       INTEGER NOT NULL CHECK (quarter BETWEEN 1 AND 4),
    activity_type TEXT    NOT NULL
                  CHECK (activity_type IN ('lms_login', 'homework_on_time', 'homework_late',
                                           'homework_missing', 'extracurricular')),
    duration_min  REAL    CHECK (duration_min >= 0)
);

CREATE TABLE behavior_records (
    record_id   INTEGER PRIMARY KEY,
    student_id  INTEGER NOT NULL REFERENCES students (student_id),
    record_date DATE    NOT NULL,
    quarter     INTEGER NOT NULL CHECK (quarter BETWEEN 1 AND 4),
    kind        TEXT    NOT NULL CHECK (kind IN ('positive', 'negative')),
    category    TEXT    NOT NULL
);

CREATE INDEX idx_students_class      ON students (class_id);
CREATE INDEX idx_marks_student       ON marks (student_id, subject_id, quarter);
CREATE INDEX idx_attendance_student  ON attendance (student_id, quarter);
CREATE INDEX idx_activity_student    ON activity_logs (student_id, activity_type);
CREATE INDEX idx_behavior_student    ON behavior_records (student_id, kind);
