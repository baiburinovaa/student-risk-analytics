"""Weeks 7-8: feature engineering and baseline ML models for academic risk groups.

Predictors come only from quarters 1-3 (sql/04_early_warning_features.sql), the
target is the risk group derived from the final score of the year, so the model
answers the real question: "who will end the year badly, seen from the end of Q3?".

Run as a script to train all models, print the comparison, save the best model
and write per-student predictions back to the database:

    .venv/bin/python scripts/risk_model.py
"""
import sqlite3
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parent.parent
DB_PATH = ROOT / "db" / "school.db"
FEATURE_SQL = ROOT / "sql" / "04_early_warning_features.sql"
MODEL_DIR = ROOT / "models"
FEATURES_OUT = ROOT / "data" / "processed" / "model_features.csv"
PREDICTIONS_OUT = ROOT / "data" / "processed" / "student_risk_predictions.csv"
METRICS_OUT = ROOT / "reports" / "model_metrics.csv"

SEED = 42
TEST_SIZE = 0.25

# Risk groups on the school scale (5 >= 85 %, 4 >= 65 %, 3 >= 40 %, 2 < 40 %):
#   High   - below 50 %: grade 2 or a weak 3, close to failing - needs intervention now;
#   Medium - 50-65 %: a solid 3, one bad quarter away from the High group;
#   Low    - 65 % and above: final grade 4 or 5.
RISK_LABELS = ["Low", "Medium", "High"]
HIGH_RISK_BELOW = 50.0
MEDIUM_RISK_BELOW = 65.0

FEATURES = [
    # grades, quarters 1-3
    "avg_pct_q1q3", "q3_pct", "formative_q1q3", "weakest_subject_q1q3",
    "failing_subjects_q1q3", "subject_gap", "formative_gap",
    # trend indicators
    "score_slope", "score_last_change", "attendance_trend", "homework_trend",
    "is_declining",
    # attendance
    "attendance_q1q3", "unexcused_per100", "excused_per100", "late_per100",
    # engagement and behavior
    "missed_assessment_rate", "homework_on_time_q1q3", "homework_missing_q1q3",
    "lms_logins_per100", "avg_lms_minutes_q1q3", "extracurricular_per100",
    "positive_per100", "negative_per100",
    # composite and context
    "risk_score", "is_transfer", "grade_level",
]

# Composite risk score: each signal is turned into a percentile rank within the
# cohort (1 = worst student), then weighted. No target information is used.
RISK_SCORE_WEIGHTS = {
    "avg_pct_q1q3": (-1, 0.30),
    "score_slope": (-1, 0.15),
    "attendance_q1q3": (-1, 0.15),
    "unexcused_per100": (+1, 0.10),
    "homework_missing_q1q3": (+1, 0.15),
    "missed_assessment_rate": (+1, 0.05),
    "negative_per100": (+1, 0.10),
}


def risk_group(final_pct):
    """Map final scores to 0 = Low, 1 = Medium, 2 = High."""
    final_pct = np.asarray(final_pct, dtype=float)
    return np.select([final_pct < HIGH_RISK_BELOW, final_pct < MEDIUM_RISK_BELOW], [2, 1], 0)


def load_raw_features(db_path=DB_PATH):
    """Build student_features_q1q3 in SQL and join the target from student_analytics."""
    with sqlite3.connect(db_path) as conn:
        conn.executescript(FEATURE_SQL.read_text(encoding="utf-8"))
        features = pd.read_sql("SELECT * FROM student_features_q1q3", conn)
        target = pd.read_sql("SELECT student_id, final_pct, final_grade FROM student_analytics", conn)
    return features.merge(target, on="student_id", validate="one_to_one")


def _slope(row):
    points = [(quarter, row[f"q{quarter}_pct"]) for quarter in (1, 2, 3)
              if pd.notna(row[f"q{quarter}_pct"])]
    if len(points) < 2:
        return 0.0
    x, y = np.array(points).T
    return float(np.polyfit(x, y, 1)[0])


def engineer_features(raw):
    """Add trend indicators, per-100-lesson rates and the composite risk score."""
    df = raw.copy()
    lessons = df["lessons_q1q3"]

    # differences inside the grade profile
    df["subject_gap"] = df["avg_pct_q1q3"] - df["weakest_subject_q1q3"]
    df["formative_gap"] = df["formative_q1q3"] - df["avg_pct_q1q3"]

    # trend indicators; transfers have only Q3, so "no evidence of change" = 0
    df["score_slope"] = df.apply(_slope, axis=1)
    df["score_last_change"] = (df["q3_pct"] - df["q2_pct"]).fillna(0)
    df["attendance_trend"] = (df["q3_attendance"] - df["q1_attendance"]).fillna(0)
    df["homework_trend"] = (df["q3_homework_on_time"] - df["q1_homework_on_time"]).fillna(0)
    df["is_declining"] = (df["score_slope"] < -2).astype(int)

    # attendance and engagement as rates, comparable between full-year and transfer students
    df["attendance_q1q3"] = 1 - (df["unexcused_q1q3"] + df["excused_q1q3"]) / lessons
    for source, name in [("unexcused_q1q3", "unexcused_per100"), ("excused_q1q3", "excused_per100"),
                         ("late_q1q3", "late_per100"), ("lms_logins_q1q3", "lms_logins_per100"),
                         ("extracurricular_q1q3", "extracurricular_per100"),
                         ("positive_q1q3", "positive_per100"), ("negative_q1q3", "negative_per100")]:
        df[name] = 100 * df[source] / lessons
    df["missed_assessment_rate"] = df["missed_assessments_q1q3"] / df["assessments_q1q3"]

    score = np.zeros(len(df))
    for column, (direction, weight) in RISK_SCORE_WEIGHTS.items():
        score += weight * (direction * df[column]).rank(pct=True)
    df["risk_score"] = (100 * score / sum(w for _, w in RISK_SCORE_WEIGHTS.values())).round(1)

    if "final_pct" in df:
        df["risk_group"] = risk_group(df["final_pct"])
    return df


def split(df):
    return train_test_split(df, test_size=TEST_SIZE, stratify=df["risk_group"], random_state=SEED)


def model_grid():
    """Three baseline models and the small hyper-parameter grids tuned by cross-validation."""
    return {
        "Logistic Regression": (
            make_pipeline(StandardScaler(),
                          LogisticRegression(class_weight="balanced", max_iter=5000)),
            {"logisticregression__C": [0.03, 0.1, 0.3, 1, 3]},
        ),
        "Random Forest": (
            RandomForestClassifier(n_estimators=500, class_weight="balanced_subsample",
                                   random_state=SEED),
            {"max_depth": [4, 6, None], "min_samples_leaf": [1, 3, 5]},
        ),
        "XGBoost": (
            XGBClassifier(n_estimators=300, objective="multi:softprob", eval_metric="mlogloss",
                          subsample=0.8, colsample_bytree=0.8, random_state=SEED, n_jobs=1),
            {"max_depth": [2, 3], "learning_rate": [0.03, 0.1], "min_child_weight": [1, 3]},
        ),
    }


def fit_models(train, cv_folds=5):
    """Tune every model on the training set; returns {name: fitted GridSearchCV}."""
    X, y = train[FEATURES], train["risk_group"]
    weights = compute_sample_weight("balanced", y)
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=SEED)
    fitted = {}
    for name, (estimator, grid) in model_grid().items():
        search = GridSearchCV(estimator, grid, scoring="f1_macro", cv=cv, n_jobs=-1)
        # XGBoost has no class_weight option, so class balance is passed as sample weights
        search.fit(X, y, **({"sample_weight": weights} if name == "XGBoost" else {}))
        fitted[name] = search
    return fitted


def rule_baseline(frame):
    """What a teacher would do without ML: apply the risk cut-offs to the Q1-Q3 average."""
    return risk_group(frame["avg_pct_q1q3"])


def evaluate(fitted, train, test):
    """Cross-validation and held-out test metrics for each model and the two baselines."""
    X_test, y_test = test[FEATURES], test["risk_group"]
    dummy = DummyClassifier(strategy="most_frequent").fit(train[FEATURES], train["risk_group"])
    rows = []
    predictions = {"Majority class": (dummy.predict(X_test), None),
                   "Rule: Q1-Q3 average": (rule_baseline(test), None)}
    for name, search in fitted.items():
        predictions[name] = (search.predict(X_test), search.predict_proba(X_test))
    for name, (pred, proba) in predictions.items():
        cv_f1 = fitted[name].best_score_ if name in fitted else np.nan
        rows.append({
            "model": name,
            "cv_f1_macro": cv_f1,
            "test_accuracy": accuracy_score(y_test, pred),
            "test_balanced_accuracy": balanced_accuracy_score(y_test, pred),
            "test_f1_macro": f1_score(y_test, pred, average="macro"),
            "test_recall_high": recall_score(y_test, pred, labels=[2], average="macro"),
            "test_roc_auc_ovr": (roc_auc_score(y_test, proba, multi_class="ovr")
                                 if proba is not None else np.nan),
        })
    return pd.DataFrame(rows).set_index("model").round(3), predictions


def pick_best(metrics, fitted):
    """Best ML model by cross-validated macro F1 (the test set only reports, it does not choose)."""
    return metrics.loc[list(fitted), "cv_f1_macro"].idxmax()


def predict_all(model, df):
    """Risk group and class probabilities for every student."""
    proba = model.predict_proba(df[FEATURES])
    out = df[["student_id", "student_code", "class_name"]].copy()
    out["p_low"], out["p_medium"], out["p_high"] = proba.T.round(3)
    out["predicted_risk"] = np.array(RISK_LABELS)[proba.argmax(axis=1)]
    out["risk_score"] = df["risk_score"]
    if "risk_group" in df:
        out["actual_risk"] = np.array(RISK_LABELS)[df["risk_group"]]
    return out.sort_values("p_high", ascending=False)


def main():
    df = engineer_features(load_raw_features())
    train, test = split(df)
    print(f"{len(df)} students, {len(FEATURES)} features; train {len(train)}, test {len(test)}")
    print("Risk groups:", dict(zip(RISK_LABELS, np.bincount(df["risk_group"]))))

    fitted = fit_models(train)
    metrics, _ = evaluate(fitted, train, test)
    print("\n" + metrics.to_string())

    best_name = pick_best(metrics, fitted)
    best = fitted[best_name].best_estimator_
    print(f"\nBest model (CV macro F1): {best_name}  {fitted[best_name].best_params_}")

    MODEL_DIR.mkdir(exist_ok=True)
    METRICS_OUT.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": best, "name": best_name, "features": FEATURES, "labels": RISK_LABELS},
                MODEL_DIR / "risk_model.joblib")
    metrics.to_csv(METRICS_OUT)
    df.to_csv(FEATURES_OUT, index=False)

    # predictions use the model trained on the training split; test students were never seen
    predictions = predict_all(best, df)
    predictions["split"] = np.where(predictions["student_id"].isin(test["student_id"]), "test", "train")
    predictions.to_csv(PREDICTIONS_OUT, index=False)
    with sqlite3.connect(DB_PATH) as conn:
        predictions.to_sql("student_risk_predictions", conn, if_exists="replace", index=False)

    print(f"Saved {MODEL_DIR.relative_to(ROOT)}/risk_model.joblib, "
          f"{METRICS_OUT.relative_to(ROOT)}, {PREDICTIONS_OUT.relative_to(ROOT)}")
    print("Table student_risk_predictions written to the database")


if __name__ == "__main__":
    main()
