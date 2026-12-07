"""Weeks 9-10: model evaluation and optimization.

* fine-tunes the three models with wider GridSearchCV grids and repeated
  stratified cross-validation, scoring F1, Precision, Recall and ROC-AUC at once;
* compares default vs tuned models on the held-out test set;
* chooses the alarm threshold for the High-risk group on out-of-fold training
  predictions, so that false risk alerts are minimised while almost every
  High-risk student is still caught (the test set is never used to choose it);
* saves the final model with its threshold and metadata via Joblib and Pickle.

    .venv/bin/python scripts/optimize_model.py
"""
import pickle
import sqlite3
from datetime import date

import joblib
import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.base import clone
from sklearn.metrics import (f1_score, make_scorer, precision_score, recall_score,
                             roc_auc_score)
from sklearn.model_selection import (GridSearchCV, RepeatedStratifiedKFold, StratifiedKFold,
                                     cross_val_predict)
from sklearn.utils.class_weight import compute_sample_weight

import risk_model as rm

HIGH = rm.RISK_LABELS.index("High")
MIN_HIGH_RECALL = 0.90          # the alarm must still catch at least 90 % of High-risk students
THRESHOLDS = np.round(np.arange(0.05, 0.96, 0.05), 2)

FINAL_JOBLIB = rm.MODEL_DIR / "risk_model_final.joblib"
FINAL_PICKLE = rm.MODEL_DIR / "risk_model_final.pkl"
TUNING_OUT = rm.ROOT / "reports" / "tuning_results.csv"
FINAL_METRICS_OUT = rm.ROOT / "reports" / "final_metrics.csv"
THRESHOLD_OUT = rm.ROOT / "reports" / "threshold_selection.csv"
FINAL_PREDICTIONS_OUT = rm.ROOT / "data" / "processed" / "student_risk_final.csv"

SCORING = {"f1_macro": "f1_macro",
           "precision_macro": make_scorer(precision_score, average="macro", zero_division=0),
           "recall_macro": "recall_macro", "roc_auc_ovr": "roc_auc_ovr"}

# Wider grids than the weeks 7-8 baseline (rm.model_grid)
TUNING_GRIDS = {
    "Logistic Regression": {
        "logisticregression__C": [0.01, 0.03, 0.1, 0.3, 1, 3, 10],
        "logisticregression__l1_ratio": [0.0, 0.5, 1.0],
    },
    "Random Forest": {
        "n_estimators": [300, 600],
        "max_depth": [3, 4, 6, None],
        "min_samples_leaf": [1, 3, 5],
        "max_features": ["sqrt", 0.5],
    },
    "XGBoost": {
        "max_depth": [2, 3, 4],
        "learning_rate": [0.03, 0.1],
        "n_estimators": [150, 300],
        "min_child_weight": [1, 3],
        "reg_lambda": [1, 5],
    },
}


def base_estimators():
    """The weeks 7-8 estimators with library defaults for the tuned parameters."""
    estimators = {name: estimator for name, (estimator, _) in rm.model_grid().items()}
    # elastic-net penalty so the grid can choose between L2 (0), L1 (1) and a mix
    estimators["Logistic Regression"].set_params(logisticregression__penalty="elasticnet",
                                                 logisticregression__l1_ratio=0.0,
                                                 logisticregression__solver="saga",
                                                 logisticregression__max_iter=20000)
    return estimators


def _fit_params(name, y):
    # XGBoost has no class_weight option, so class balance is passed as sample weights
    return {"sample_weight": compute_sample_weight("balanced", y)} if name == "XGBoost" else {}


def tune(train, n_repeats=3):
    """GridSearchCV with repeated 5-fold CV and four metrics; refit on macro F1."""
    X, y = train[rm.FEATURES], train["risk_group"]
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=n_repeats, random_state=rm.SEED)
    searches = {}
    for name, estimator in base_estimators().items():
        search = GridSearchCV(estimator, TUNING_GRIDS[name], scoring=SCORING, refit="f1_macro",
                              cv=cv, n_jobs=-1)
        search.fit(X, y, **_fit_params(name, y))
        searches[name] = search
    return searches


def tuning_summary(searches):
    """Best cross-validated scores of every model (mean ± std over 15 folds)."""
    rows = []
    for name, search in searches.items():
        res, i = search.cv_results_, search.best_index_
        row = {"model": name, "candidates": len(res["params"]),
               "best_params": search.best_params_}
        for metric in SCORING:
            row[f"cv_{metric}"] = res[f"mean_test_{metric}"][i]
            row[f"cv_{metric}_std"] = res[f"std_test_{metric}"][i]
        rows.append(row)
    return pd.DataFrame(rows).set_index("model")


def fit_defaults(train):
    """Same estimators with default hyper-parameters - the 'before tuning' reference."""
    X, y = train[rm.FEATURES], train["risk_group"]
    return {name: estimator.fit(X, y, **_fit_params(name, y))
            for name, estimator in base_estimators().items()}


def predict_with_threshold(proba, threshold):
    """High if p(High) >= threshold, otherwise the more likely of Low / Medium."""
    labels = proba[:, :HIGH].argmax(axis=1)
    return np.where(proba[:, HIGH] >= threshold, HIGH, labels)


def test_metrics(y_true, proba, threshold=None):
    pred = proba.argmax(axis=1) if threshold is None else predict_with_threshold(proba, threshold)
    is_high, flagged = y_true == HIGH, pred == HIGH
    return {
        "f1_macro": f1_score(y_true, pred, average="macro"),
        "precision_macro": precision_score(y_true, pred, average="macro", zero_division=0),
        "recall_macro": recall_score(y_true, pred, average="macro"),
        "roc_auc_ovr": roc_auc_score(y_true, proba, multi_class="ovr"),
        "precision_high": precision_score(is_high, flagged, zero_division=0),
        "recall_high": recall_score(is_high, flagged),
        "false_high_alerts": int((flagged & ~is_high).sum()),
        "missed_high": int((~flagged & is_high).sum()),
    }


def compare_on_test(defaults, searches, test):
    rows = []
    for name in searches:
        for stage, model in [("default", defaults[name]), ("tuned", searches[name].best_estimator_)]:
            proba = model.predict_proba(test[rm.FEATURES])
            rows.append({"model": name, "stage": stage, **test_metrics(test["risk_group"].to_numpy(), proba)})
    return pd.DataFrame(rows).set_index(["model", "stage"])


def pick_final(summary):
    """Final model = best mean CV macro F1 (training data only)."""
    return summary["cv_f1_macro"].idxmax()


def out_of_fold_proba(name, model, train):
    """Probabilities for every training student from a model that did not see that student."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=rm.SEED)
    X, y = train[rm.FEATURES], train["risk_group"]
    return cross_val_predict(clone(model), X, y, cv=cv, method="predict_proba",
                             params=_fit_params(name, y))


def threshold_table(y_true, proba):
    y_true = np.asarray(y_true)
    rows = []
    for t in THRESHOLDS:
        flagged, is_high = proba[:, HIGH] >= t, y_true == HIGH
        rows.append({"threshold": t, "flagged": int(flagged.sum()),
                     "caught_high": int((flagged & is_high).sum()), "total_high": int(is_high.sum()),
                     "false_alerts": int((flagged & ~is_high).sum()),
                     "precision_high": precision_score(is_high, flagged, zero_division=0),
                     "recall_high": recall_score(is_high, flagged),
                     "f1_macro": f1_score(y_true, predict_with_threshold(proba, t), average="macro")})
    return pd.DataFrame(rows).set_index("threshold")


def choose_threshold(table):
    """Fewest false alerts among thresholds that keep High recall >= MIN_HIGH_RECALL.

    Ties go to the better macro F1, then to the lower (more cautious) threshold."""
    ok = table[table["recall_high"] >= MIN_HIGH_RECALL].reset_index()
    best = ok.sort_values(["false_alerts", "f1_macro", "threshold"],
                          ascending=[True, False, True]).iloc[0]
    return float(best["threshold"])


def save_artifact(model, name, params, threshold, metrics):
    artifact = {
        "model": model, "name": name, "params": params,
        "features": rm.FEATURES, "labels": rm.RISK_LABELS,
        "high_threshold": threshold,
        "risk_cutoffs": {"high_below": rm.HIGH_RISK_BELOW, "medium_below": rm.MEDIUM_RISK_BELOW},
        "test_metrics": metrics,
        "trained_on": date.today().isoformat(),
        "versions": {"scikit-learn": sklearn.__version__, "xgboost": xgboost.__version__},
    }
    rm.MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(artifact, FINAL_JOBLIB)
    with open(FINAL_PICKLE, "wb") as handle:
        pickle.dump(artifact, handle)
    return artifact


def load_artifact(path=FINAL_JOBLIB):
    return joblib.load(path)


def predict_risk(artifact, frame):
    """Use a saved artifact: risk label for each row of an engineered feature table."""
    proba = artifact["model"].predict_proba(frame[artifact["features"]])
    pred = predict_with_threshold(proba, artifact["high_threshold"])
    return np.array(artifact["labels"])[pred], proba


def main():
    df = rm.engineer_features(rm.load_raw_features())
    train, test = rm.split(df)
    y_test = test["risk_group"].to_numpy()

    searches = tune(train)
    summary = tuning_summary(searches)
    print(summary.drop(columns="best_params").round(3).to_string())

    comparison = compare_on_test(fit_defaults(train), searches, test)
    print("\nDefault vs tuned on the test set\n" + comparison.round(3).to_string())

    final_name = pick_final(summary)
    final = searches[final_name].best_estimator_
    print(f"\nFinal model: {final_name}  {searches[final_name].best_params_}")

    table = threshold_table(train["risk_group"], out_of_fold_proba(final_name, final, train))
    threshold = choose_threshold(table)
    print(f"High-risk threshold chosen on out-of-fold training data: {threshold}")

    proba = final.predict_proba(test[rm.FEATURES])
    final_metrics = pd.DataFrame({"argmax (0.50)": test_metrics(y_test, proba),
                                  f"threshold {threshold}": test_metrics(y_test, proba, threshold)}).T
    print("\n" + final_metrics.round(3).to_string())

    artifact = save_artifact(final, final_name, searches[final_name].best_params_, threshold,
                             final_metrics.iloc[1].to_dict())
    with open(FINAL_PICKLE, "rb") as handle:
        reloaded = pickle.load(handle)
    labels, _ = predict_risk(reloaded, test)
    same = (labels == predict_risk(artifact, test)[0]).all()
    print(f"\nSaved {FINAL_JOBLIB.name} and {FINAL_PICKLE.name}; reloaded predictions identical: {same}")

    summary.to_csv(TUNING_OUT)
    final_metrics.to_csv(FINAL_METRICS_OUT)
    table.to_csv(THRESHOLD_OUT)

    labels, proba = predict_risk(artifact, df)
    out = df[["student_id", "student_code", "class_name"]].copy()
    out["p_low"], out["p_medium"], out["p_high"] = proba.T.round(3)
    out["predicted_risk"] = labels
    out["actual_risk"] = np.array(rm.RISK_LABELS)[df["risk_group"]]
    out["split"] = np.where(out["student_id"].isin(test["student_id"]), "test", "train")
    out = out.sort_values("p_high", ascending=False)
    out.to_csv(FINAL_PREDICTIONS_OUT, index=False)
    with sqlite3.connect(rm.DB_PATH) as conn:
        out.to_sql("student_risk_final", conn, if_exists="replace", index=False)
    print("Table student_risk_final written to the database")


if __name__ == "__main__":
    main()
