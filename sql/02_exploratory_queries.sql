-- Weeks 3-4: exploratory SQL queries over the school database.
-- Run with:  sqlite3 -header -column db/school.db < sql/02_exploratory_queries.sql

-- 1. Size of each class (JOIN + GROUP BY)
SELECT c.grade_level || c.section AS class,
       COUNT(s.student_id)       AS students
FROM classes c
JOIN students s ON s.class_id = c.class_id
GROUP BY c.class_id
ORDER BY c.grade_level, c.section;

-- 2. Attendance rate per class and quarter
SELECT c.grade_level || c.section AS class,
       a.quarter,
       ROUND(100.0 * SUM(CASE WHEN a.status IN ('present', 'late') THEN 1 ELSE 0 END)
             / COUNT(*), 1)       AS attendance_rate_pct
FROM attendance a
JOIN students s ON s.student_id = a.student_id
JOIN classes  c ON c.class_id = s.class_id
GROUP BY c.class_id, a.quarter
ORDER BY c.grade_level, c.section, a.quarter;

-- 3. Average score per subject and assessment type
SELECT sub.name                                         AS subject,
       m.assessment_type,
       COUNT(m.score)                                   AS graded,
       COUNT(*) - COUNT(m.score)                        AS missed,
       ROUND(AVG(100.0 * m.score / m.max_score), 1)     AS avg_score_pct
FROM marks m
JOIN subjects sub ON sub.subject_id = m.subject_id
GROUP BY sub.subject_id, m.assessment_type
ORDER BY sub.name, m.assessment_type;

-- 4. Ten students with the most unexcused absences (CTE + JOIN)
WITH unexcused AS (
    SELECT student_id, COUNT(*) AS unexcused_lessons
    FROM attendance
    WHERE status = 'absent_unexcused'
    GROUP BY student_id
)
SELECT s.student_code,
       c.grade_level || c.section AS class,
       u.unexcused_lessons
FROM unexcused u
JOIN students s ON s.student_id = u.student_id
JOIN classes  c ON c.class_id = s.class_id
ORDER BY u.unexcused_lessons DESC
LIMIT 10;

-- 5. Weakest three students of every class by yearly average (CTEs + window function)
WITH student_avg AS (
    SELECT student_id,
           AVG(100.0 * score / max_score) AS avg_score_pct
    FROM marks
    WHERE score IS NOT NULL
    GROUP BY student_id
),
ranked AS (
    SELECT s.student_code,
           c.grade_level || c.section AS class,
           ROUND(sa.avg_score_pct, 1) AS avg_score_pct,
           RANK() OVER (PARTITION BY s.class_id ORDER BY sa.avg_score_pct) AS rank_in_class
    FROM student_avg sa
    JOIN students s ON s.student_id = sa.student_id
    JOIN classes  c ON c.class_id = s.class_id
)
SELECT *
FROM ranked
WHERE rank_in_class <= 3
ORDER BY class, rank_in_class;

-- 6. Homework discipline per class
SELECT c.grade_level || c.section AS class,
       ROUND(100.0 * SUM(CASE WHEN l.activity_type = 'homework_on_time' THEN 1 ELSE 0 END)
             / COUNT(*), 1)       AS on_time_pct,
       ROUND(100.0 * SUM(CASE WHEN l.activity_type = 'homework_missing' THEN 1 ELSE 0 END)
             / COUNT(*), 1)       AS missing_pct
FROM activity_logs l
JOIN students s ON s.student_id = l.student_id
JOIN classes  c ON c.class_id = s.class_id
WHERE l.activity_type LIKE 'homework%'
GROUP BY c.class_id
ORDER BY on_time_pct DESC;

-- 7. Do students with behavior remarks score lower? (LEFT JOIN + CASE buckets)
WITH negatives AS (
    SELECT student_id, COUNT(*) AS negative_remarks
    FROM behavior_records
    WHERE kind = 'negative'
    GROUP BY student_id
),
student_avg AS (
    SELECT student_id, AVG(100.0 * score / max_score) AS avg_score_pct
    FROM marks
    WHERE score IS NOT NULL
    GROUP BY student_id
)
SELECT CASE
           WHEN COALESCE(n.negative_remarks, 0) = 0  THEN '0'
           WHEN n.negative_remarks BETWEEN 1 AND 2   THEN '1-2'
           WHEN n.negative_remarks BETWEEN 3 AND 5   THEN '3-5'
           ELSE '6+'
       END                          AS negative_remarks,
       COUNT(*)                     AS students,
       ROUND(AVG(sa.avg_score_pct), 1) AS avg_score_pct
FROM student_avg sa
LEFT JOIN negatives n ON n.student_id = sa.student_id
GROUP BY 1
ORDER BY 1;
