"""Weeks 11-12: Streamlit dashboard for the student academic-risk model.

    streamlit run app/streamlit_app.py
"""
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dashboard_data as dd  # noqa: E402

st.set_page_config(page_title="Student Risk Dashboard", page_icon="🎓", layout="wide")


@st.cache_resource
def prepare_database():
    return dd.ensure_database()


@st.cache_resource
def get_artifact():
    return dd.load_artifact()


@st.cache_data
def get_school_features():
    return dd.load_school_features()


@st.cache_data
def get_subject_scores():
    return dd.load_subject_scores()


@st.cache_data
def get_template():
    template = dd.template_frame()
    return template.to_csv(index=False).encode("utf-8"), dd.to_excel_bytes(template)


def risk_color_axis(fig):
    fig.update_layout(legend=dict(title_text="", orientation="h", yanchor="bottom", y=1.0, x=1, xanchor="right"),
                      margin=dict(l=10, r=10, t=70, b=10))
    return fig


with st.spinner("First start: building the school database from data/raw/*.csv ..."):
    prepare_database()
artifact = get_artifact()

# ── Sidebar: data source and filters ───────────────────────────────────────
st.sidebar.title("🎓 Student Risk")
source = st.sidebar.radio("Data source", ["School database (SQL)", "Upload CSV / Excel"])

subject_scores = None
if source == "School database (SQL)":
    features = get_school_features()
    subject_scores = get_subject_scores()
    st.sidebar.caption(f"{len(features)} students loaded from db/school.db")
else:
    template_csv, template_xlsx = get_template()
    upload = st.sidebar.file_uploader("Quarter 1–3 student table", type=["csv", "xlsx"])
    col_a, col_b = st.sidebar.columns(2)
    col_a.download_button("Template .csv", template_csv, "student_template.csv", "text/csv")
    col_b.download_button("Template .xlsx", template_xlsx, "student_template.xlsx")
    if upload is None:
        st.title("Upload student data")
        st.info("Upload a CSV or Excel file with one row per student and quarter 1–3 data. "
                "Download a template from the sidebar to see the required columns. "
                "A `final_pct` column is optional — if present, actual risk groups are shown for comparison.")
        st.stop()
    try:
        features = dd.read_upload(upload.name, upload.getvalue())
    except Exception as error:  # unreadable file
        st.error(f"Could not read the file: {error}")
        st.stop()
    problems = dd.validate_upload(features)
    if problems:
        st.error("The file cannot be scored:\n\n" + "\n".join(f"- {p}" for p in problems))
        st.stop()
    st.sidebar.success(f"{len(features)} students loaded from {upload.name}")

st.sidebar.divider()
st.sidebar.subheader("Filters")
classes = (features[["grade_level", "class_name"]].drop_duplicates()
           .sort_values(["grade_level", "class_name"])["class_name"].astype(str).tolist())
chosen_classes = st.sidebar.multiselect("Class", classes, default=classes)
subjects = ["All subjects"] + (sorted(subject_scores["subject"].unique()) if subject_scores is not None else [])
subject = st.sidebar.selectbox("Subject", subjects, disabled=subject_scores is None,
                               help=None if subject_scores is not None else
                               "Subject scores are available for the school database only.")
chosen_risks = st.sidebar.multiselect("Risk level", dd.RISK_ORDER, default=dd.RISK_ORDER,
                                      format_func=lambda r: f"{dd.RISK_ICONS[r]} {r}")
threshold = st.sidebar.slider("High-risk alarm threshold p(High) ≥", 0.05, 0.95,
                              float(artifact["high_threshold"]), 0.05,
                              help=f"Chosen in weeks 9–10 to minimise false alerts: "
                                   f"{artifact['high_threshold']}. Lower = catch more students, more alerts.")

# ── Predictions and filtering ──────────────────────────────────────────────
scored = dd.score(features, artifact, threshold)
if subject_scores is not None and subject != "All subjects":
    one_subject = subject_scores[subject_scores["subject"] == subject][["student_code", "subject_pct"]]
    scored = scored.merge(one_subject, on="student_code", how="left")
    score_column, score_label = "subject_pct", f"{subject}, Q1–Q3 %"
else:
    score_column, score_label = "avg_pct_q1q3", "Average score Q1–Q3, %"

view = scored[scored["class_name"].astype(str).isin(chosen_classes) & scored["risk"].isin(chosen_risks)]

st.title("Student Academic Risk Dashboard")
st.caption(f"Model: {artifact['name']} (weeks 9–10) · predicts the end-of-year risk group from quarter 1–3 data · "
           f"High < {artifact['risk_cutoffs']['high_below']:.0f} %, "
           f"Medium < {artifact['risk_cutoffs']['medium_below']:.0f} %, Low ≥ "
           f"{artifact['risk_cutoffs']['medium_below']:.0f} % final score")

if view.empty:
    st.warning("No students match the filters.")
    st.stop()

tab_overview, tab_students, tab_profile, tab_model = st.tabs(
    ["📊 Overview", "📋 Students", "👤 Student profile", "🤖 Model"])

# ── Overview: risk indicators and automated charts ─────────────────────────
with tab_overview:
    counts = view["risk"].value_counts()
    cols = st.columns(4)
    cols[0].metric("Students", len(view))
    for col, risk in zip(cols[1:], dd.RISK_ORDER):
        n = int(counts.get(risk, 0))
        col.metric(f"{dd.RISK_ICONS[risk]} {risk} risk", f"{n}  ·  {100 * n / len(view):.0f} %")

    left, right = st.columns(2)
    by_class = view.groupby(["class_name", "risk"]).size().reset_index(name="students")
    fig = px.bar(by_class, x="class_name", y="students", color="risk", color_discrete_map=dd.RISK_COLORS,
                 category_orders={"risk": dd.RISK_ORDER, "class_name": chosen_classes},
                 title="Risk level by class", labels={"class_name": "Class"})
    left.plotly_chart(risk_color_axis(fig), use_container_width=True)

    fig = px.histogram(view, x="p_high", nbins=20, color="risk", color_discrete_map=dd.RISK_COLORS,
                       category_orders={"risk": dd.RISK_ORDER},
                       title="Predicted probability of High risk", labels={"p_high": "p(High)"})
    fig.add_vline(x=threshold, line_dash="dash", line_color="black",
                  annotation_text=f"alarm threshold {threshold:.2f}", annotation_position="top left")
    right.plotly_chart(risk_color_axis(fig), use_container_width=True)

    left, right = st.columns(2)
    fig = px.scatter(view, x="attendance_q1q3", y=score_column, color="risk", color_discrete_map=dd.RISK_COLORS,
                     category_orders={"risk": dd.RISK_ORDER}, hover_name="student_code",
                     hover_data={"class_name": True, "p_high": ":.2f"},
                     title=f"Attendance vs {score_label}",
                     labels={"attendance_q1q3": "Attendance Q1–Q3", score_column: score_label})
    fig.update_xaxes(tickformat=".0%")
    left.plotly_chart(risk_color_axis(fig), use_container_width=True)

    if subject_scores is not None:
        subj = subject_scores.merge(view[["student_code", "risk"]], on="student_code")
        subj = subj.groupby(["subject", "risk"])["subject_pct"].mean().reset_index()
        fig = px.bar(subj, x="subject", y="subject_pct", color="risk", barmode="group",
                     color_discrete_map=dd.RISK_COLORS, category_orders={"risk": dd.RISK_ORDER},
                     title="Average subject score by risk level", labels={"subject_pct": "score, %", "subject": ""})
        right.plotly_chart(risk_color_axis(fig), use_container_width=True)
    else:
        trend = view.groupby("risk")[["q1_pct", "q2_pct", "q3_pct"]].mean().reindex(dd.RISK_ORDER).dropna(how="all")
        trend = trend.rename(columns=lambda c: c[:2].upper()).T.reset_index(names="quarter")
        fig = px.line(trend.melt(id_vars="quarter", var_name="risk", value_name="score"), x="quarter", y="score",
                      color="risk", markers=True, color_discrete_map=dd.RISK_COLORS,
                      title="Average quarter score by risk level")
        right.plotly_chart(risk_color_axis(fig), use_container_width=True)

# ── Students table ─────────────────────────────────────────────────────────
with tab_students:
    columns = ["student_code", "class_name", "risk_badge", "p_high", score_column, "score_slope",
               "attendance_q1q3", "homework_missing_q1q3", "negative_q1q3"]
    if "actual_risk" in view:
        columns.insert(3, "actual_risk")
    table = view[columns].sort_values("p_high", ascending=False)
    st.caption(f"{len(table)} students, sorted by probability of High risk")
    st.dataframe(
        table, hide_index=True, use_container_width=True, height=520,
        column_config={
            "student_code": "Student", "class_name": "Class", "risk_badge": "Predicted risk",
            "actual_risk": "Actual risk",
            "p_high": st.column_config.ProgressColumn("p(High)", min_value=0, max_value=1, format="%.2f"),
            score_column: st.column_config.NumberColumn(score_label, format="%.1f"),
            "score_slope": st.column_config.NumberColumn("Trend, pts/quarter", format="%+.1f"),
            "attendance_q1q3": st.column_config.NumberColumn("Attendance", format="percent"),
            "homework_missing_q1q3": st.column_config.NumberColumn("Homework missing", format="percent"),
            "negative_q1q3": "Negative remarks",
        })
    export = view.drop(columns=["risk_badge"]).sort_values("p_high", ascending=False)
    st.download_button("⬇️ Download predictions (CSV)", export.to_csv(index=False).encode("utf-8"),
                       "risk_predictions.csv", "text/csv")

# ── Student profile ────────────────────────────────────────────────────────
with tab_profile:
    ordered = view.sort_values("p_high", ascending=False)
    badges = dict(zip(ordered["student_code"], ordered["risk_badge"]))
    code = st.selectbox("Student", ordered["student_code"], format_func=lambda c: f"{c} · {badges[c]}")
    student = scored.set_index("student_code").loc[code]

    head = st.columns([1.2, 1, 1, 1])
    head[0].markdown(f"### {code} · class {student['class_name']}\n"
                     f"## {dd.RISK_ICONS[student['risk']]} {student['risk']} risk")
    head[1].metric("p(High)", f"{student['p_high']:.0%}")
    head[2].metric("Average score Q1–Q3", f"{student['avg_pct_q1q3']:.1f} %",
                   f"{student['score_slope']:+.1f} pts / quarter")
    head[3].metric("Attendance Q1–Q3", f"{student['attendance_q1q3']:.1%}")
    if student.get("is_transfer", 0) == 1:
        st.info("Mid-year transfer student: no data for quarters 1–2.")

    left, right = st.columns(2)
    proba = pd.DataFrame({"risk": dd.RISK_ORDER,
                          "probability": [student["p_high"], student["p_medium"], student["p_low"]]})
    fig = px.bar(proba, x="probability", y="risk", orientation="h", color="risk",
                 color_discrete_map=dd.RISK_COLORS, text_auto=".0%", title="Model probabilities")
    fig.update_layout(showlegend=False, xaxis_tickformat=".0%", xaxis_range=[0, 1])
    left.plotly_chart(risk_color_axis(fig), use_container_width=True)

    quarters = pd.DataFrame({"quarter": ["Q1", "Q2", "Q3"],
                             "student": [student["q1_pct"], student["q2_pct"], student["q3_pct"]],
                             "class average": [view.loc[view["class_name"] == student["class_name"], q].mean()
                                               for q in ("q1_pct", "q2_pct", "q3_pct")]})
    fig = go.Figure()
    fig.add_scatter(x=quarters["quarter"], y=quarters["student"], mode="lines+markers", name=code,
                    line=dict(color=dd.RISK_COLORS[student["risk"]], width=3))
    fig.add_scatter(x=quarters["quarter"], y=quarters["class average"], mode="lines+markers",
                    name="class average", line=dict(color="gray", dash="dash"))
    fig.add_hline(y=artifact["risk_cutoffs"]["high_below"], line_dash="dot", line_color=dd.RISK_COLORS["High"],
                  annotation_text="High-risk line")
    fig.update_layout(title="Quarter scores", yaxis_title="score, %")
    right.plotly_chart(risk_color_axis(fig), use_container_width=True)

    left, right = st.columns(2)
    left.subheader("Warning signals")
    left.dataframe(dd.warning_signals(student, scored), hide_index=True, use_container_width=True)
    if subject_scores is not None:
        mine = subject_scores[subject_scores["student_code"] == code].sort_values("subject_pct")
        fig = px.bar(mine, x="subject_pct", y="subject", orientation="h", text_auto=".1f",
                     title="Subject scores Q1–Q3", labels={"subject_pct": "score, %", "subject": ""})
        fig.update_traces(marker_color=[dd.RISK_COLORS["High"] if v < 50 else "#5B6B7D" for v in mine["subject_pct"]])
        fig.add_vline(x=50, line_dash="dot", line_color=dd.RISK_COLORS["High"])
        right.plotly_chart(risk_color_axis(fig), use_container_width=True)

# ── Model information ──────────────────────────────────────────────────────
with tab_model:
    metrics = artifact["test_metrics"]
    cols = st.columns(4)
    cols[0].metric("Test macro F1", f"{metrics['f1_macro']:.3f}")
    cols[1].metric("Test macro Precision", f"{metrics['precision_macro']:.3f}")
    cols[2].metric("Test ROC-AUC", f"{metrics['roc_auc_ovr']:.3f}")
    cols[3].metric("False High alerts (test)", int(metrics["false_high_alerts"]))
    st.markdown(f"""
- **Model:** {artifact['name']} · parameters `{artifact['params']}`
- **Alarm threshold:** p(High) ≥ {artifact['high_threshold']} (default; change it in the sidebar)
- **Trained:** {artifact['trained_on']} · scikit-learn {artifact['versions']['scikit-learn']}, \
xgboost {artifact['versions']['xgboost']} · {len(artifact['features'])} features from quarters 1–3
""")
    st.caption("Metrics come from the held-out test set of weeks 9–10. Predictions for the school database also "
               "include students the model was trained on, so they look better than on new data.")
    if "actual_risk" in view:
        st.subheader("Predicted vs actual risk (selected students)")
        matrix = pd.crosstab(view["actual_risk"], view["risk"]).reindex(
            index=dd.RISK_ORDER, columns=dd.RISK_ORDER, fill_value=0)
        fig = px.imshow(matrix, text_auto=True, color_continuous_scale="Blues",
                        labels=dict(x="predicted", y="actual", color="students"))
        fig.update_layout(height=380, margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(fig, use_container_width=True)
