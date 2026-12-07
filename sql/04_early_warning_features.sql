-- Weeks 7-8: early-warning feature table for the ML models.
--
-- The model has to warn about a student BEFORE the end of the year, so every
-- predictor here is computed on quarters 1-3 only. Quarter-level columns
-- (q1_*, q2_*, q3_*) let Python build trend indicators. The target (final
-- score / grade) comes from student_analytics and is joined in Python.

DROP TABLE IF EXISTS student_features_q1q3;

CREATE TABLE student_features_q1q3 AS
WITH att AS (
    SELECT student_id,
           COUNT(*) AS lessons_q1q3,
           SUM(CASE WHEN status = 'absent_unexcused' THEN 1 ELSE 0 END) AS unexcused_q1q3,
           SUM(CASE WHEN status = 'absent_excused'   THEN 1 ELSE 0 END) AS excused_q1q3,
           SUM(CASE WHEN status = 'late'             THEN 1 ELSE 0 END) AS late_q1q3,
           1.0 * SUM(CASE WHEN quarter = 1 AND status IN ('present', 'late') THEN 1 ELSE 0 END)
               / NULLIF(SUM(CASE WHEN quarter = 1 THEN 1 ELSE 0 END), 0) AS q1_attendance,
           1.0 * SUM(CASE WHEN quarter = 2 AND status IN ('present', 'late') THEN 1 ELSE 0 END)
               / NULLIF(SUM(CASE WHEN quarter = 2 THEN 1 ELSE 0 END), 0) AS q2_attendance,
           1.0 * SUM(CASE WHEN quarter = 3 AND status IN ('present', 'late') THEN 1 ELSE 0 END)
               / NULLIF(SUM(CASE WHEN quarter = 3 THEN 1 ELSE 0 END), 0) AS q3_attendance
    FROM attendance
    WHERE quarter <= 3
    GROUP BY student_id
),
subject_quarter AS (
    SELECT student_id,
           subject_id,
           quarter,
           AVG(CASE WHEN assessment_type = 'FA'   THEN 100.0 * score / max_score END) AS fa_pct,
           AVG(CASE WHEN assessment_type = 'SOR'  THEN 100.0 * score / max_score END) AS sor_pct,
           AVG(CASE WHEN assessment_type = 'SOCH' THEN 100.0 * score / max_score END) AS soch_pct
    FROM marks
    WHERE score IS NOT NULL AND quarter <= 3
    GROUP BY student_id, subject_id, quarter
),
quarter_score AS (
    SELECT student_id,
           subject_id,
           quarter,
           fa_pct,
           CASE
               WHEN sor_pct IS NOT NULL AND soch_pct IS NOT NULL
                   THEN 0.5 * sor_pct + 0.5 * soch_pct
               ELSE COALESCE(soch_pct, sor_pct)
           END AS quarter_pct
    FROM subject_quarter
),
subject_q1q3 AS (
    SELECT student_id, subject_id, AVG(quarter_pct) AS subject_pct
    FROM quarter_score
    GROUP BY student_id, subject_id
),
grades AS (
    SELECT student_id,
           AVG(subject_pct) AS avg_pct_q1q3,
           MIN(subject_pct) AS weakest_subject_q1q3,
           SUM(CASE WHEN subject_pct < 40 THEN 1 ELSE 0 END) AS failing_subjects_q1q3
    FROM subject_q1q3
    GROUP BY student_id
),
quarters AS (
    SELECT student_id,
           AVG(CASE WHEN quarter = 1 THEN quarter_pct END) AS q1_pct,
           AVG(CASE WHEN quarter = 2 THEN quarter_pct END) AS q2_pct,
           AVG(CASE WHEN quarter = 3 THEN quarter_pct END) AS q3_pct,
           AVG(fa_pct) AS formative_q1q3
    FROM quarter_score
    GROUP BY student_id
),
missed AS (
    SELECT student_id,
           SUM(CASE WHEN score IS NULL THEN 1 ELSE 0 END) AS missed_assessments_q1q3,
           COUNT(*) AS assessments_q1q3
    FROM marks
    WHERE quarter <= 3
    GROUP BY student_id
),
activity AS (
    SELECT student_id,
           SUM(CASE WHEN activity_type = 'lms_login' THEN 1 ELSE 0 END) AS lms_logins_q1q3,
           AVG(CASE WHEN activity_type = 'lms_login' THEN duration_min END) AS avg_lms_minutes_q1q3,
           1.0 * SUM(CASE WHEN activity_type = 'homework_on_time' THEN 1 ELSE 0 END)
               / NULLIF(SUM(CASE WHEN activity_type LIKE 'homework%' THEN 1 ELSE 0 END), 0)
               AS homework_on_time_q1q3,
           1.0 * SUM(CASE WHEN activity_type = 'homework_missing' THEN 1 ELSE 0 END)
               / NULLIF(SUM(CASE WHEN activity_type LIKE 'homework%' THEN 1 ELSE 0 END), 0)
               AS homework_missing_q1q3,
           1.0 * SUM(CASE WHEN quarter = 1 AND activity_type = 'homework_on_time' THEN 1 ELSE 0 END)
               / NULLIF(SUM(CASE WHEN quarter = 1 AND activity_type LIKE 'homework%' THEN 1 ELSE 0 END), 0)
               AS q1_homework_on_time,
           1.0 * SUM(CASE WHEN quarter = 3 AND activity_type = 'homework_on_time' THEN 1 ELSE 0 END)
               / NULLIF(SUM(CASE WHEN quarter = 3 AND activity_type LIKE 'homework%' THEN 1 ELSE 0 END), 0)
               AS q3_homework_on_time,
           SUM(CASE WHEN activity_type = 'extracurricular' THEN 1 ELSE 0 END) AS extracurricular_q1q3
    FROM activity_logs
    WHERE quarter <= 3
    GROUP BY student_id
),
behavior AS (
    SELECT student_id,
           SUM(CASE WHEN kind = 'positive' THEN 1 ELSE 0 END) AS positive_q1q3,
           SUM(CASE WHEN kind = 'negative' THEN 1 ELSE 0 END) AS negative_q1q3
    FROM behavior_records
    WHERE quarter <= 3
    GROUP BY student_id
)
SELECT s.student_id,
       s.student_code,
       c.grade_level,
       c.grade_level || c.section                  AS class_name,
       CASE WHEN s.enrolled_on > '2025-12-31' THEN 1 ELSE 0 END AS is_transfer,
       -- attendance
       a.lessons_q1q3,
       a.unexcused_q1q3,
       a.excused_q1q3,
       a.late_q1q3,
       ROUND(a.q1_attendance, 4)                   AS q1_attendance,
       ROUND(a.q2_attendance, 4)                   AS q2_attendance,
       ROUND(a.q3_attendance, 4)                   AS q3_attendance,
       -- grades
       ROUND(q.q1_pct, 2)                          AS q1_pct,
       ROUND(q.q2_pct, 2)                          AS q2_pct,
       ROUND(q.q3_pct, 2)                          AS q3_pct,
       ROUND(g.avg_pct_q1q3, 2)                    AS avg_pct_q1q3,
       ROUND(q.formative_q1q3, 2)                  AS formative_q1q3,
       ROUND(g.weakest_subject_q1q3, 2)            AS weakest_subject_q1q3,
       g.failing_subjects_q1q3,
       COALESCE(m.missed_assessments_q1q3, 0)      AS missed_assessments_q1q3,
       m.assessments_q1q3,
       -- engagement
       COALESCE(act.lms_logins_q1q3, 0)            AS lms_logins_q1q3,
       ROUND(act.avg_lms_minutes_q1q3, 1)          AS avg_lms_minutes_q1q3,
       ROUND(act.homework_on_time_q1q3, 4)         AS homework_on_time_q1q3,
       ROUND(act.homework_missing_q1q3, 4)         AS homework_missing_q1q3,
       ROUND(act.q1_homework_on_time, 4)           AS q1_homework_on_time,
       ROUND(act.q3_homework_on_time, 4)           AS q3_homework_on_time,
       COALESCE(act.extracurricular_q1q3, 0)       AS extracurricular_q1q3,
       COALESCE(b.positive_q1q3, 0)                AS positive_q1q3,
       COALESCE(b.negative_q1q3, 0)                AS negative_q1q3
FROM students s
JOIN classes c         ON c.class_id = s.class_id
LEFT JOIN att a        ON a.student_id = s.student_id
LEFT JOIN grades g     ON g.student_id = s.student_id
LEFT JOIN quarters q   ON q.student_id = s.student_id
LEFT JOIN missed m     ON m.student_id = s.student_id
LEFT JOIN activity act ON act.student_id = s.student_id
LEFT JOIN behavior b   ON b.student_id = s.student_id
ORDER BY s.student_id;
