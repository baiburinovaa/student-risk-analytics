# Deployment

## Run locally

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/streamlit run app/streamlit_app.py      # http://localhost:8501
```

On macOS you can also double-click `start_dashboard.command`.

The database `db/school.db` is not stored in git. On the first start the app builds it automatically from
`data/raw/*.csv` (`scripts/setup_db.py` → `scripts/import_data.py` → `scripts/build_analytics.py`), which takes
a few seconds.

## Publish the code on GitHub

1. Sign in to <https://github.com> and click **New repository**.
   Name: `student-risk-analytics`, visibility **Public** (simplest for Streamlit Cloud) or **Private**. Do **not** add a README — the project already has one.
2. In a terminal, inside the project folder (the git history is already prepared):

   ```bash
   git remote add origin https://github.com/<your-username>/student-risk-analytics.git
   git push -u origin main
   ```

   GitHub asks for a sign-in the first time (browser or a personal access token).

The repository contains only anonymized synthetic data: students are identified by generated codes (`S0001`…),
never by name.

## Deploy on Streamlit Community Cloud

1. Open <https://share.streamlit.io>, sign in with GitHub and click **Create app** → **Deploy a public app from
   GitHub**.
2. Repository: `<your-username>/student-risk-analytics`, branch: `main`,
   main file path: `app/streamlit_app.py`.
3. **Advanced settings** → Python version **3.13** (the saved model was trained with scikit-learn 1.6.1 on
   Python 3.13; `requirements.txt` pins the same library versions).
4. Click **Deploy**. The first start installs the libraries and builds the database (about 2–3 minutes); the app
   then gets a public address such as `https://student-risk-analytics.streamlit.app`.

## Update the deployed app

Every `git push` to `main` redeploys the app automatically.

To retrain the model after new data arrives:

```bash
.venv/bin/python scripts/build_analytics.py   # refresh the SQL analytics table
.venv/bin/python scripts/risk_model.py        # weeks 7-8 baseline models
.venv/bin/python scripts/optimize_model.py    # weeks 9-10 tuning, threshold, models/risk_model_final.joblib
.venv/bin/python -m pytest tests              # check everything still works
git add -A && git commit -m "Retrain model" && git push
```

## Using real school data

Put the school export into `data/raw/` with the same file names and columns as the synthetic files, delete
`db/school.db`, and rerun the steps above. Before publishing real data, check with the school that it is
anonymized and that it may leave the school — otherwise keep the repository **private** and run the dashboard
locally.
