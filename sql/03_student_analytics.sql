-- Weeks 3-4: aggregate grades, attendance and engagement into ONE row per student.
-- The result (student_analytics) is the table exported to Python for EDA and ML.
--
-- Quarter score of a subject = 50% average SOR + 50% SOCH (formative marks are
-- reported separately). Columns suffixed _q1q3 use only quarters 1-3, so they
-- can later be used as predictors of the quarter-4 / final result without
-- leaking the target.

DROP TABLE IF EXISTS student_analytics;

CREATE TABLE student_analytics AS
WITH att AS (
    SELECT student_id,
           COUNT(*) AS lessons_total,
           1.0 * SUM(CASE WHEN status IN ('present', 'late') THEN 1 ELSE 0 END)
               / COUNT(*) AS attendance_rate,
           1.0 * SUM(CASE WHEN quarter <= 3 AND status IN ('present', 'late') THEN 1 ELSE 0 END)
               / NULLIF(SUM(CASE WHEN quarter <= 3 THEN 1 ELSE 0 END), 0) AS attendance_rate_q1q3,
           SUM(CASE WHEN status = 'absent_unexcused' THEN 1 ELSE 0 END) AS unexcused_absences,
           SUM(CASE WHEN status = 'absent_excused'   THEN 1 ELSE 0 END) AS excused_absences,
           SUM(CASE WHEN status = 'late'             THEN 1 ELSE 0 END) AS late_count
    FROM attendance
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
    WHERE score IS NOT NULL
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
subject_year AS (
    SELECT student_id,
           subject_id,
           AVG(quarter_pct) AS year_pct
    FROM quarter_score
    GROUP BY student_id, subject_id
),
grades AS (
    SELECT student_id,
           AVG(year_pct) AS final_pct,
           MIN(year_pct) AS weakest_subject_pct,
           SUM(CASE WHEN year_pct < 40 THEN 1 ELSE 0 END) AS failing_subjects
    FROM subject_year
    GROUP BY student_id
),
quarters AS (
    SELECT student_id,
           AVG(CASE WHEN quarter = 1 THEN quarter_pct END) AS q1_pct,
           AVG(CASE WHEN quarter = 2 THEN quarter_pct END) AS q2_pct,
           AVG(CASE WHEN quarter = 3 THEN quarter_pct END) AS q3_pct,
           AVG(CASE WHEN quarter = 4 THEN quarter_pct END) AS q4_pct,
           AVG(CASE WHEN quarter <= 3 THEN quarter_pct END) AS avg_pct_q1q3,
           AVG(fa_pct) AS formative_avg_pct
    FROM quarter_score
    GROUP BY student_id
),
missed AS (
    SELECT student_id,
           SUM(CASE WHEN score IS NULL THEN 1 ELSE 0 END) AS missed_assessments
    FROM marks
    GROUP BY student_id
),
activity AS (
    SELECT student_id,
           SUM(CASE WHEN activity_type = 'lms_login' THEN 1 ELSE 0 END) AS lms_logins,
           AVG(CASE WHEN activity_type = 'lms_login' THEN duration_min END) AS avg_lms_minutes,
           SUM(CASE WHEN activity_type LIKE 'homework%' THEN 1 ELSE 0 END) AS homework_assigned,
           SUM(CASE WHEN activity_type = 'homework_late'    THEN 1 ELSE 0 END) AS homework_late,
           SUM(CASE WHEN activity_type = 'homework_missing' THEN 1 ELSE 0 END) AS homework_missing,
           1.0 * SUM(CASE WHEN activity_type = 'homework_on_time' THEN 1 ELSE 0 END)
               / NULLIF(SUM(CASE WHEN activity_type LIKE 'homework%' THEN 1 ELSE 0 END), 0)
               AS homework_on_time_rate,
           SUM(CASE WHEN activity_type = 'extracurricular' THEN 1 ELSE 0 END) AS extracurricular_count
    FROM activity_logs
    GROUP BY student_id
),
behavior AS (
    SELECT student_id,
           SUM(CASE WHEN kind = 'positive' THEN 1 ELSE 0 END) AS positive_remarks,
           SUM(CASE WHEN kind = 'negative' THEN 1 ELSE 0 END) AS negative_remarks
    FROM behavior_records
    GROUP BY student_id
)
SELECT s.student_id,
       s.student_code,
       c.grade_level,
       c.grade_level || c.section            AS class_name,
       s.gender,
       s.birth_year,
       s.enrolled_on,
       -- attendance
       a.lessons_total,
       ROUND(a.attendance_rate, 4)           AS attendance_rate,
       ROUND(a.attendance_rate_q1q3, 4)      AS attendance_rate_q1q3,
       a.unexcused_absences,
       a.excused_absences,
       a.late_count,
       -- grades
       ROUND(q.q1_pct, 2)                    AS q1_pct,
       ROUND(q.q2_pct, 2)                    AS q2_pct,
       ROUND(q.q3_pct, 2)                    AS q3_pct,
       ROUND(q.q4_pct, 2)                    AS q4_pct,
       ROUND(q.avg_pct_q1q3, 2)              AS avg_pct_q1q3,
       ROUND(q.q3_pct - q.q1_pct, 2)         AS score_trend_q1q3,
       ROUND(q.formative_avg_pct, 2)         AS formative_avg_pct,
       ROUND(g.weakest_subject_pct, 2)       AS weakest_subject_pct,
       g.failing_subjects,
       COALESCE(m.missed_assessments, 0)     AS missed_assessments,
       -- engagement
       COALESCE(act.lms_logins, 0)           AS lms_logins,
       ROUND(act.avg_lms_minutes, 1)         AS avg_lms_minutes,
       COALESCE(act.homework_assigned, 0)    AS homework_assigned,
       COALESCE(act.homework_late, 0)        AS homework_late,
       COALESCE(act.homework_missing, 0)     AS homework_missing,
       ROUND(act.homework_on_time_rate, 4)   AS homework_on_time_rate,
       COALESCE(act.extracurricular_count, 0) AS extracurricular_count,
       COALESCE(b.positive_remarks, 0)       AS positive_remarks,
       COALESCE(b.negative_remarks, 0)       AS negative_remarks,
       -- outcome
       ROUND(g.final_pct, 2)                 AS final_pct,
       CASE
           WHEN g.final_pct >= 85 THEN 5
           WHEN g.final_pct >= 65 THEN 4
           WHEN g.final_pct >= 40 THEN 3
           ELSE 2
       END                                   AS final_grade
FROM students s
JOIN classes c            ON c.class_id = s.class_id
LEFT JOIN att a           ON a.student_id = s.student_id
LEFT JOIN grades g        ON g.student_id = s.student_id
LEFT JOIN quarters q      ON q.student_id = s.student_id
LEFT JOIN missed m        ON m.student_id = s.student_id
LEFT JOIN activity act    ON act.student_id = s.student_id
LEFT JOIN behavior b      ON b.student_id = s.student_id
ORDER BY s.student_id;
