# Testing plan (weeks 13–15)

Two levels of testing:

1. **Automated tests** — run by the developer before every release (`python -m pytest tests`).
2. **End-to-end acceptance testing with the school mentor** — the mentor uses the dashboard on real
   scenarios and fills in the result column below.

## 1. Automated tests

| # | Test | What it checks | File |
|---|---|---|---|
| A1 | `test_scores_match_saved_final_predictions` | the dashboard gives the same risk group and p(High) for all 240 students as the model saved in weeks 9–10 | `tests/test_app.py` |
| A2 | `test_threshold_changes_number_of_high_alerts` | lowering the alarm threshold flags more students as High | `tests/test_app.py` |
| A3 | `test_upload_roundtrip_csv_and_excel` | a CSV and an Excel file in the template format are read, validated and scored | `tests/test_app.py` |
| A4 | `test_validation_reports_problems` | missing columns, empty values and duplicate students are reported instead of crashing | `tests/test_app.py` |
| A5 | `test_app_runs_with_database_and_filters` | the app starts; class, subject and risk filters change the numbers correctly | `tests/test_app.py` |
| A6 | `test_app_upload_mode_waits_for_file` | upload mode shows instructions until a file is uploaded | `tests/test_app.py` |
| A7 | `test_fresh_clone_builds_database_and_serves_predictions` | **end-to-end**: on a fresh copy without a database the app builds SQL from `data/raw/*.csv`, builds the features, scores all students with the saved model, renders all four tabs, and the database has no foreign-key violations | `tests/test_e2e.py` |

Latest run: **7 passed** (Python 3.13.5, see `requirements.txt` for library versions).

The end-to-end test found one real defect, which was fixed: the app could only find its helper module when it was
started with `streamlit run` from the project folder; it now finds it from any working directory.

## 2. Acceptance testing with the school mentor

Start the app (`start_dashboard.command` or `streamlit run app/streamlit_app.py`) and go through the scenarios.
Mark **Pass / Fail** and write any comment.

| # | Scenario (what the mentor does) | Expected result | Pass / Fail | Comment |
|---|---|---|---|---|
| M1 | Open the dashboard | Overview shows 240 students and the number of High / Medium / Low students | | |
| M2 | Select only class 9A in **Class** | All numbers, charts and the table show only class 9A (30 students) | | |
| M3 | Choose **Mathematics** in **Subject** | The scatter chart and the table show Mathematics scores | | |
| M4 | Leave only **High** in **Risk level** | Only High-risk students are listed | | |
| M5 | Move the **threshold** slider from 0.60 to 0.30 | The number of High-risk students grows; the dashed line on the probability chart moves | | |
| M6 | Open **Students**, click a column header, press **Download predictions (CSV)** | The table sorts; a CSV file is downloaded and opens in Excel | | |
| M7 | Open **Student profile** for the first student in the list | Risk level, probabilities, quarter trend vs class, warning signals and subject scores are shown | | |
| M8 | Compare M7 with what the mentor knows about this kind of student | The warning signals make sense to a teacher | | |
| M9 | Choose **Upload CSV / Excel**, download **Template .xlsx**, upload it back | The template is accepted and its students are scored | | |
| M10 | Upload the template after deleting the column `q3_pct` | A clear error lists the missing column; the app does not crash | | |
| M11 | Upload a real class export (if available) in the template format | Students are scored; results look plausible to the mentor | | |
| M12 | Open **Model** | Model name, alarm threshold and test metrics are shown | | |

**Mentor's overall feedback**

- Is the dashboard easy to understand without explanations? ………………………………
- Which information is missing for a teacher? ………………………………
- Would you use it after quarter 3? Yes / No, because ………………………………

Mentor: ____________________  Date: ____________  Signature: ____________
