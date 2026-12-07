# Student Academic Risk Analytics

An early-warning system that predicts, at the end of **quarter 3**, which school students will finish the year
in a **High**, **Medium** or **Low** academic-risk group — from their grades, attendance and engagement — and
shows the result to teachers in a web dashboard.

Internship project for the university **Beta Career** programme · Baiburinova Togzhan, ID 230183047.

![Risk score vs final score](reports/figures/14_risk_score_vs_final.png)

## Results

| | |
|---|---|
| Data | 240 anonymized students, 8 classes, 6 subjects, one academic year (synthetic stand-in for the school export) |
| Database | SQLite, 7 tables, ~250 000 records; aggregation with JOINs, GROUP BY and CTEs |
| Features | 27 predictors from quarters 1–3 only (no quarter-4 leakage): trend indicators, rates per 100 lessons, composite risk score |
| Final model | **Random Forest**, tuned with GridSearchCV (117 candidates × 15 CV folds) |
| Quality | CV macro F1 **0.950**, test macro F1 **0.894**, test ROC-AUC **0.993** |
| False alerts | alarm threshold p(High) ≥ 0.6 → **0 false High-risk alerts** on the test set |
| Dashboard | Streamlit app: SQL data + saved model, CSV/Excel upload, filters, risk indicators, automatic charts |
| Tests | 7 automated tests incl. an end-to-end test from raw CSV to the running app |

Risk groups (from the final score of the year): **High** < 50 % · **Medium** 50–65 % · **Low** ≥ 65 %.

## Quick start

```bash
git clone https://github.com/<your-username>/student-risk-analytics.git
cd student-risk-analytics
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/streamlit run app/streamlit_app.py      # dashboard at http://localhost:8501
```

The first start builds the SQL database from `data/raw/*.csv` automatically. On macOS you can also double-click
`start_dashboard.command`. Deployment to Streamlit Community Cloud: see [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md).

```bash
.venv/bin/python -m pytest tests                  # 7 tests
```

## Semester plan and where each stage lives

| Weeks | Stage | Main files |
|---|---|---|
| 1–2 | **Project scoping and SQL database setup** — target metrics (grades, attendance, engagement), relational schema for anonymized students, marks, attendance | `sql/01_schema.sql`, `scripts/setup_db.py` |
| 3–4 | **Data collection and SQL querying** — import and cleaning of raw files; JOINs, GROUP BY, CTEs → unified `student_analytics` table | `scripts/import_data.py`, `sql/02_exploratory_queries.sql`, `sql/03_student_analytics.sql`, `scripts/build_analytics.py` |
| 5–6 | **Exploratory data analysis** — missing values, distributions, correlations of attendance / behavior with final grades, key features | `notebooks/01_eda.ipynb`, `notebooks/02_student_examples.ipynb` |
| 7–8 | **Feature engineering & ML models** — quarter 1–3 features in SQL, trend indicators and risk score in Python; Logistic Regression, Random Forest, XGBoost | `sql/04_early_warning_features.sql`, `scripts/risk_model.py`, `notebooks/03_ml_models.ipynb` |
| 9–10 | **Model evaluation and optimization** — GridSearchCV, F1 / Precision / Recall / ROC-AUC, threshold that minimises false alerts, model saved via Joblib and Pickle | `scripts/optimize_model.py`, `notebooks/04_model_optimization.ipynb`, `models/` |
| 11–12 | **Streamlit web application** — SQL + model, CSV/Excel upload, filters by class / subject / risk, risk indicators, automatic charts | `app/streamlit_app.py`, `app/dashboard_data.py` |
| 13–15 | **Testing, deployment and final defense** — automated and end-to-end tests, mentor acceptance test plan, deployment guide, final report and presentation | `tests/`, `docs/TESTING.md`, `docs/DEPLOYMENT.md`, `reports/` |

## Project structure

```
app/                  Streamlit dashboard (UI + data/model layer)
data/raw/             input CSV files (synthetic, anonymized)
data/processed/       tables exported from SQL and model predictions
db/                   SQLite database (built from data/raw, not stored in git)
docs/                 testing plan and deployment guide
models/               saved models (.joblib / .pkl)
notebooks/            EDA, ML and optimization notebooks with outputs
reports/              metrics, figures, final report and presentations
scripts/              pipeline: generate → setup DB → import → analytics → models → optimization
sql/                  schema, exploratory queries, analytics and feature queries
tests/                automated and end-to-end tests
```

## Data and database

`scripts/generate_data.py` produces the synthetic dataset in `data/raw/` (deliberately a little messy: missing
values, duplicates, inconsistent spelling, impossible scores) as a stand-in for the real school export. To use
real data, put files with the same names and columns into `data/raw/` and rebuild.

```
classes ──< students ──< marks >── subjects
                    ├──< attendance >── subjects
                    ├──< activity_logs
                    └──< behavior_records
```

Students are anonymized: only a generated `student_code` (S0001…) is stored, never a name.

## Full pipeline

```bash
.venv/bin/python scripts/generate_data.py     # synthetic raw CSVs
.venv/bin/python scripts/setup_db.py          # create the database (weeks 1-2)
.venv/bin/python scripts/import_data.py       # clean + load the CSVs (weeks 3-4)
.venv/bin/python scripts/build_analytics.py   # unified student_analytics table (weeks 3-4)
.venv/bin/python scripts/risk_model.py        # features + baseline models (weeks 7-8)
.venv/bin/python scripts/optimize_model.py    # tuning, threshold, final model (weeks 9-10)
.venv/bin/streamlit run app/streamlit_app.py  # dashboard (weeks 11-12)
```

Single students from the command line: `.venv/bin/python scripts/student_profile.py S0005`.

## Model details

Weeks 7–8 baselines (75/25 stratified split, 5-fold CV):

| Model | CV macro F1 | Test macro F1 | Test ROC-AUC |
|---|---|---|---|
| Majority class | — | 0.222 | — |
| Rule: cut-offs on Q1–Q3 average | — | 0.847 | — |
| Logistic Regression | 0.933 | 0.760 | 0.926 |
| Random Forest | 0.942 | 0.872 | 0.993 |
| XGBoost | 0.936 | 0.885 | 0.992 |

Weeks 9–10 tuning (repeated 5 × 3 CV, 117 candidates):

| Model | CV macro F1 | Test F1 default → tuned | Test ROC-AUC |
|---|---|---|---|
| Logistic Regression | 0.930 | 0.760 → 0.819 | 0.958 |
| **Random Forest (final)** | **0.950** | 0.872 → 0.872 | 0.993 |
| XGBoost | 0.933 | 0.870 → 0.885 | 0.992 |

With the alarm threshold p(High) ≥ 0.6 (chosen on out-of-fold training predictions): test macro F1 0.894,
macro Precision 0.942, High-risk precision 1.000. Four High-risk test students are predicted as Medium; all four are
borderline (final score 47.7–49.5 %), so they stay on the at-risk list.

```python
import joblib
artifact = joblib.load("models/risk_model_final.joblib")
artifact["model"], artifact["features"], artifact["high_threshold"], artifact["test_metrics"]
```

## Limitations

- The data is synthetic; the numbers must be re-checked on the real school export.
- The test set has 60 students (11 High-risk), so single test metrics move by several points with one student.
- The composite risk score uses percentile ranks within the cohort, so it is relative to the uploaded group.
