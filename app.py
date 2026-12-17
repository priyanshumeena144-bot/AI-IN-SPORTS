"""FitAI Streamlit dashboard for training-load and recovery analytics."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from train_model import ACTIVITY_TYPES, DATASET_PATH, RECOVERY_FEATURES, RISK_FEATURES, train_models


ROOT = Path(__file__).resolve().parent
RISK_MODEL_PATH = ROOT / "risk_model.pkl"
RECOVERY_MODEL_PATH = ROOT / "recovery_model.pkl"
PREPROCESSOR_PATH = ROOT / "preprocessor.pkl"
METRICS_PATH = ROOT / "model_metrics.json"
IMPORTANCE_PATH = ROOT / "model_feature_importance.csv"
PAGE_OPTIONS = ["Live estimator", "Dataset explorer", "Model evaluation"]

COLORS = {
    "ink": "#14283f",
    "muted": "#75849a",
    "teal": "#23777b",
    "teal_light": "#e9f4f3",
    "green": "#33815e",
    "amber": "#c18735",
    "red": "#b9574c",
    "line": "#e4eaf0",
    "paper": "#f4f7fa",
}

st.set_page_config(
    page_title="FitAI | Training Load & Recovery Analytics",
    page_icon="🏋️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');
    :root {{ --fit-ink:{COLORS['ink']}; --fit-muted:{COLORS['muted']}; --fit-teal:{COLORS['teal']}; }}
    html, body, [class*="css"] {{ font-family:'DM Sans',sans-serif; }}
    .stApp {{ background:{COLORS['paper']}; color:var(--fit-ink); }}
    [data-testid="stSidebar"] {{ background:#fbfcfe; border-right:1px solid {COLORS['line']}; }}
    [data-testid="stSidebar"] > div:first-child {{ padding-top:1.2rem; }}
    h1,h2,h3 {{ font-family:'Manrope',sans-serif; color:var(--fit-ink); letter-spacing:-.035em; }}
    h1 {{ font-size:2rem !important; font-weight:750 !important; margin-bottom:.2rem !important; }}
    h2 {{ font-size:1.3rem !important; }}
    h3 {{ font-size:1.04rem !important; }}
    [data-testid="stMetric"] {{ min-height:112px; padding:16px 18px; background:white; border:1px solid {COLORS['line']}; border-radius:9px; box-shadow:0 2px 8px #18304a08; }}
    [data-testid="stMetricLabel"] {{ color:#728198; font-size:.8rem; }}
    [data-testid="stMetricValue"] {{ color:{COLORS['ink']}; font-family:'Manrope',sans-serif; font-size:1.8rem; font-weight:750; }}
    [data-testid="stMetricDelta"] {{ font-size:.74rem; }}
    div[data-testid="stVerticalBlockBorderWrapper"] {{ background:white; border-color:{COLORS['line']}; border-radius:9px; }}
    .fitai-kicker {{ margin-bottom:.4rem; color:{COLORS['teal']}; font-size:.69rem; font-weight:700; letter-spacing:.16em; }}
    .fitai-subtitle {{ margin-top:.15rem; color:{COLORS['muted']}; font-size:.94rem; }}
    .fitai-pill {{ display:inline-flex; align-items:center; gap:.35rem; padding:.3rem .55rem; border:1px solid #d5e7e7; border-radius:4px; background:#edf6f5; color:#2d7075; font-size:.66rem; font-weight:700; letter-spacing:.06em; }}
    .fitai-pill-dot {{ width:6px; height:6px; border-radius:50%; background:#4a9b79; }}
    .fitai-section-label {{ margin:0 0 .45rem; color:#8390a3; font-size:.67rem; font-weight:700; letter-spacing:.13em; }}
    .fitai-small-note {{ color:#78869a; font-size:.79rem; line-height:1.6; }}
    .fitai-form-title {{ margin:0 0 .2rem; color:{COLORS['ink']}; font-family:'Manrope',sans-serif; font-size:1.05rem; font-weight:700; }}
    .fitai-form-subtitle {{ margin:0 0 1rem; color:{COLORS['muted']}; font-size:.83rem; }}
    .fitai-status {{ padding:1rem 1.1rem; border:1px solid #e1e9ed; border-left:4px solid {COLORS['teal']}; border-radius:7px; background:white; }}
    .fitai-status-title {{ margin-bottom:.28rem; font-family:'Manrope',sans-serif; font-size:1.06rem; font-weight:750; }}
    .fitai-status-copy {{ color:#6f7e91; font-size:.83rem; line-height:1.55; }}
    .fitai-divider {{ height:1px; margin:1.1rem 0; background:#e9eef3; }}
    div.stButton > button[kind="primary"], div.stFormSubmitButton > button[kind="primary"] {{ min-height:2.7rem; border:1px solid #255f73; border-radius:6px; background:#285f76; font-weight:650; }}
    div.stButton > button[kind="primary"]:hover, div.stFormSubmitButton > button[kind="primary"]:hover {{ border-color:#1d4d60; background:#1d4d60; }}
    [data-testid="stDataFrame"] {{ border:1px solid {COLORS['line']}; border-radius:7px; overflow:hidden; }}
    @media (max-width: 760px) {{ h1 {{ font-size:1.6rem !important; }} }}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def load_analytics_data() -> tuple[pd.DataFrame, bool]:
    """Load the project dataset once, with the training script's synthetic fallback."""
    from train_model import load_dataset

    return load_dataset()


@st.cache_resource(show_spinner=False)
def load_artifacts() -> dict[str, Any]:
    """Load model artifacts, fitting them automatically on first launch."""
    if not all(path.exists() for path in (RISK_MODEL_PATH, RECOVERY_MODEL_PATH, PREPROCESSOR_PATH)):
        with st.spinner("Training baseline models on first launch. This may take a few minutes…"):
            train_models(announce=False)
    return {
        "risk_model": joblib.load(RISK_MODEL_PATH),
        "recovery_model": joblib.load(RECOVERY_MODEL_PATH),
        "preprocessors": joblib.load(PREPROCESSOR_PATH),
    }


@st.cache_data(show_spinner=False)
def load_model_report() -> tuple[dict[str, Any], pd.DataFrame]:
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    importance = pd.read_csv(IMPORTANCE_PATH)
    return metrics, importance


def render_sidebar() -> str:
    with st.sidebar:
        st.markdown("## 🏋️ FitAI")
        st.caption("INTELLIGENT TRAINING & RECOVERY")
        st.markdown(
            '<span class="fitai-pill"><i class="fitai-pill-dot"></i> ENGINEERING PROTOTYPE</span>',
            unsafe_allow_html=True,
        )
        st.divider()
        selected = st.radio(
            "Project workspace",
            PAGE_OPTIONS,
            label_visibility="visible",
        )
        st.divider()
        st.markdown("**Project configuration**")
        st.caption("Model · Random Forest classifier + regressor")
        st.caption(f"Data · {DATASET_PATH.name}")
        st.caption("Storage · Local model artifacts")
        st.divider()
        st.caption(
            "Built as an academic prototype. Predictions are estimates and are not "
            "medical advice."
        )
    return selected


def render_header(title: str, subtitle: str, page_code: str) -> None:
    st.markdown(
        f'<div class="fitai-kicker">FITAI / {page_code} &nbsp;·&nbsp; FITNESS ANALYTICS</div>',
        unsafe_allow_html=True,
    )
    st.title(title)
    st.markdown(f'<p class="fitai-subtitle">{subtitle}</p>', unsafe_allow_html=True)


def build_risk_summary(inputs: dict[str, Any], recovery_score: float) -> str:
    if inputs["day_strain"] > 15 and recovery_score < 34:
        return "High Training Load Warning"
    if inputs["day_strain"] >= 12 or recovery_score < 50:
        return "Moderate"
    return "Optimal"


def render_workout_form() -> tuple[dict[str, Any], bool]:
    """Collect model features in a compact, grouped form in the main workspace."""
    st.markdown(
        '<p class="fitai-section-label">PERSONALIZED ESTIMATE</p>'
        '<p class="fitai-form-title">Training & recovery inputs</p>'
        '<p class="fitai-form-subtitle">Use wearable values where available. Changes are applied when you run the estimate.</p>',
        unsafe_allow_html=True,
    )
    measured_enabled = st.checkbox(
        "Use measured wearable recovery score",
        help="If available, this score is used by the classifier instead of the regressor estimate.",
    )
    measured_recovery = (
        st.slider("Measured recovery · %", 0, 100, 60, key="measured_recovery_input")
        if measured_enabled
        else None
    )
    with st.form("fitai_input_form"):
        workout, recovery = st.columns(2, gap="large")
        with workout:
            st.markdown("#### 01 &nbsp; Workout & strain")
            activity_type = st.selectbox("Activity type", ACTIVITY_TYPES, index=0)
            duration = st.slider("Workout duration · minutes", 0, 180, 45, 5)
            strain_col, activity_col = st.columns(2)
            with strain_col:
                day_strain = st.slider("Day strain · 0–21", 0.0, 21.0, 11.0, 0.1)
            with activity_col:
                activity_strain = st.slider("Activity strain · 0–21", 0.0, 21.0, 9.0, 0.1)
            avg_hr, max_hr = st.columns(2)
            with avg_hr:
                average_heart_rate = st.slider("Average HR · bpm", 0, 190, 130)
            with max_hr:
                maximum_heart_rate = st.slider("Peak HR · bpm", 0, 210, 165)
            calories = st.slider("Workout calories", 0, 1500, 350, 10)

        with recovery:
            st.markdown("#### 02 &nbsp; Sleep & biometrics")
            sleep_hours = st.slider("Sleep duration · hours", 0.0, 14.0, 7.0, 0.1)
            efficiency, performance = st.columns(2)
            with efficiency:
                sleep_efficiency = st.slider("Sleep efficiency · %", 0, 100, 82)
            with performance:
                sleep_performance = st.slider("Sleep performance · %", 0, 100, 80)
            deep_sleep, rem_sleep = st.columns(2)
            with deep_sleep:
                deep_sleep_hours = st.slider("Deep sleep · hours", 0.0, 4.0, 1.3, 0.1)
            with rem_sleep:
                rem_sleep_hours = st.slider("REM sleep · hours", 0.0, 4.0, 1.6, 0.1)
            hrv, resting_hr = st.columns(2)
            with hrv:
                heart_rate_variability = st.slider("HRV · ms", 0.0, 180.0, 55.0, 0.5)
            with resting_hr:
                resting_heart_rate = st.slider("Resting HR · bpm", 30, 120, 60)

        submitted = st.form_submit_button(
            "Run training analysis  →",
            type="primary",
            use_container_width=True,
        )

    if activity_type == "Rest Day":
        duration, activity_strain = 0, 0.0
        average_heart_rate, maximum_heart_rate = 0, 0
    inputs = {
        "activity_type": activity_type,
        "day_strain": day_strain,
        "sleep_hours": sleep_hours,
        "sleep_efficiency": sleep_efficiency,
        "sleep_performance": sleep_performance,
        "deep_sleep_hours": deep_sleep_hours,
        "rem_sleep_hours": rem_sleep_hours,
        "hrv": heart_rate_variability,
        "resting_heart_rate": resting_heart_rate,
        "activity_duration_min": duration,
        "activity_strain": activity_strain,
        "avg_heart_rate": average_heart_rate,
        "max_heart_rate": max(average_heart_rate, maximum_heart_rate),
        "calories_burned": calories,
        "measured_recovery_score": measured_recovery,
    }
    return inputs, submitted


def make_prediction(artifacts: dict[str, Any], inputs: dict[str, Any]) -> dict[str, Any]:
    recovery_frame = pd.DataFrame([{key: inputs[key] for key in RECOVERY_FEATURES}])
    recovery_matrix = artifacts["preprocessors"]["recovery"].transform(recovery_frame)
    recovery_prediction = float(artifacts["recovery_model"].predict(recovery_matrix)[0])
    recovery_prediction = float(np.clip(recovery_prediction, 0, 100))

    risk_recovery = (
        float(inputs["measured_recovery_score"])
        if inputs["measured_recovery_score"] is not None
        else recovery_prediction
    )
    risk_values = {"recovery_score": risk_recovery, **inputs}
    risk_frame = pd.DataFrame([{key: risk_values[key] for key in RISK_FEATURES}])
    risk_matrix = artifacts["preprocessors"]["risk"].transform(risk_frame)
    classifier_risk = str(artifacts["risk_model"].predict(risk_matrix)[0])
    class_probabilities = artifacts["risk_model"].predict_proba(risk_matrix)[0]
    classes = list(artifacts["risk_model"].classes_)
    probabilities = dict(zip(classes, class_probabilities))

    rule_risk = build_risk_summary(inputs, risk_recovery)
    final_risk = (
        "High Training Load Warning"
        if rule_risk == "High Training Load Warning"
        else classifier_risk
    )
    if final_risk not in {"Optimal", "Moderate", "High Training Load Warning"}:
        final_risk = "Moderate"

    return {
        "recovery": recovery_prediction,
        "risk_recovery": risk_recovery,
        "risk": final_risk,
        "classifier_risk": classifier_risk,
        "probabilities": probabilities,
        "inputs": inputs,
    }


def render_prediction(result: dict[str, Any]) -> None:
    st.markdown('<div class="fitai-divider"></div>', unsafe_allow_html=True)
    st.markdown('<p class="fitai-section-label">MODEL OUTPUT / CURRENT INPUTS</p>', unsafe_allow_html=True)
    st.subheader("Training readiness snapshot")

    score = result["recovery"]
    risk = result["risk"]
    inputs = result["inputs"]
    workload = inputs["activity_duration_min"] * inputs["activity_strain"]
    probability = result["probabilities"].get(result["classifier_risk"], 0)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Estimated recovery", f"{score:.1f}%", help="Random Forest regressor output. This is a prediction, not a sensor measurement.")
    m2.metric("Training status", risk)
    m3.metric("Session load", f"{workload:.0f} AU", help="Workout duration × activity strain.")
    m4.metric("RF class confidence", f"{probability:.1%}", help="Probability assigned to the classifier's original predicted class.")

    status_colors = {
        "Optimal": COLORS["green"],
        "Moderate": COLORS["amber"],
        "High Training Load Warning": COLORS["red"],
    }
    status_copy = {
        "Optimal": "The model classified this input pattern as optimal. Keep monitoring how your body responds to training.",
        "Moderate": "The model found a moderate-load pattern. Consider an easier session and review your recent sleep and training.",
        "High Training Load Warning": "High strain combined with low recovery crossed the project's warning rule. Consider reducing intensity and prioritizing recovery.",
    }
    st.markdown(
        f'<div class="fitai-status" style="border-left-color:{status_colors[risk]}">'
        f'<div class="fitai-status-title" style="color:{status_colors[risk]}">{risk}</div>'
        f'<div class="fitai-status-copy">{status_copy[risk]}</div></div>',
        unsafe_allow_html=True,
    )
    if result["classifier_risk"] != risk:
        st.caption(
            f"Transparent safety guardrail upgraded the Random Forest class "
            f"({result['classifier_risk']}) using the defined high-strain / low-recovery threshold."
        )

    chart_col, interpretation_col = st.columns([1.05, 1], gap="large")
    with chart_col:
        probabilities = result["probabilities"]
        probability_df = pd.DataFrame(
            {
                "Training status": list(probabilities.keys()),
                "Model probability": list(probabilities.values()),
            }
        )
        probability_df["Training status"] = pd.Categorical(
            probability_df["Training status"],
            categories=["Optimal", "Moderate", "High Training Load Warning"],
            ordered=True,
        )
        probability_df = probability_df.sort_values("Training status")
        fig = px.bar(
            probability_df,
            x="Model probability",
            y="Training status",
            orientation="h",
            text=probability_df["Model probability"].map(lambda value: f"{value:.1%}"),
            color="Training status",
            color_discrete_map={
                "Optimal": COLORS["green"],
                "Moderate": COLORS["amber"],
                "High Training Load Warning": COLORS["red"],
            },
            title="Classifier probability by training-load class",
        )
        fig.update_traces(textposition="outside", cliponaxis=False)
        fig.update_layout(
            height=285,
            showlegend=False,
            xaxis=dict(range=[0, 1.12], tickformat=".0%", title="Predicted class probability"),
            yaxis_title="",
            margin=dict(l=5, r=35, t=55, b=20),
        )
        st.plotly_chart(fig, use_container_width=True)
    with interpretation_col:
        st.markdown("##### What influenced this estimate?")
        st.markdown(
            f"""
            - **Daily strain:** {inputs['day_strain']:.1f} / 21
            - **Sleep:** {inputs['sleep_hours']:.1f} hours at {inputs['sleep_efficiency']}% efficiency
            - **HRV:** {inputs['hrv']:.1f} ms
            - **Resting heart rate:** {inputs['resting_heart_rate']} bpm
            - **Recovery supplied to classifier:** {result['risk_recovery']:.1f}%  
              ({'measured wearable input' if inputs['measured_recovery_score'] is not None else 'regressor estimate'})
            """
        )
        st.info(
            "Risk-class probabilities describe this model's classification output. "
            "They are not probabilities of injury, overtraining syndrome, or a medical event."
        )


def render_estimator(artifacts: dict[str, Any]) -> None:
    render_header(
        "Training load & recovery",
        "Explore how today’s workout, sleep, and biometric signals influence a baseline model prediction.",
        "01 / LIVE ESTIMATOR",
    )
    st.info(
        "Research prototype · The app uses a Random Forest trained on the supplied data. "
        "The warning class is based on transparent threshold-derived labels, not clinical diagnosis."
    )
    inputs, submitted = render_workout_form()
    if submitted:
        st.session_state["fitai_result"] = make_prediction(artifacts, inputs)
    result = st.session_state.get("fitai_result")
    if result:
        render_prediction(result)
    else:
        st.markdown(
            '<p class="fitai-small-note">Complete the input form and run the analysis to inspect the model output and class probabilities.</p>',
            unsafe_allow_html=True,
        )


def prepare_analytics_frame(data: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "activity_type",
        "day_strain",
        "recovery_score",
        "sleep_efficiency",
        "hrv",
        "activity_strain",
    ]
    return data.dropna(subset=[column for column in columns if column in data]).copy()


def render_analytics() -> None:
    render_header(
        "Dataset explorer",
        "Inspect relationships and activity patterns in the Whoop dataset. Associations are descriptive, not causal.",
        "02 / DATA EXPLORER",
    )
    data, is_synthetic = load_analytics_data()
    data = prepare_analytics_frame(data)
    if is_synthetic:
        st.warning("The Kaggle CSV was not found. The explorer is showing synthetic example data.")
    else:
        st.success(f"Loaded **{len(data):,}** records from `{DATASET_PATH.name}`.")

    with st.container(border=True):
        f1, f2, f3 = st.columns([1.2, 1, 1])
        with f1:
            all_activities = sorted(data["activity_type"].dropna().astype(str).unique())
            chosen_activities = st.multiselect(
                "Filter activity types",
                all_activities,
                default=all_activities,
            )
        with f2:
            sample_size = st.select_slider(
                "Scatterplot sample size",
                options=[1_000, 2_500, 5_000, 8_000, 12_000],
                value=5_000,
                format_func=lambda value: f"{value:,} records",
            )
        with f3:
            min_recovery, max_recovery = st.slider(
                "Recovery score filter · %",
                0,
                100,
                (0, 100),
            )

    filtered = data[
        data["activity_type"].astype(str).isin(chosen_activities)
        & data["recovery_score"].between(min_recovery, max_recovery)
    ]
    if filtered.empty:
        st.warning("No records match the selected filters. Expand the filters to continue.")
        return

    average_recovery = filtered["recovery_score"].mean()
    median_strain = filtered["day_strain"].median()
    median_hrv = filtered["hrv"].median()
    high_threshold_rows = int(
        ((filtered["day_strain"] > 15) & (filtered["recovery_score"] < 34)).sum()
    )
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Filtered records", f"{len(filtered):,}")
    k2.metric("Mean recovery", f"{average_recovery:.1f}%")
    k3.metric("Median day strain", f"{median_strain:.1f} / 21")
    k4.metric("Rows meeting high rule", f"{high_threshold_rows:,}")

    filtered_sample = filtered.sample(min(sample_size, len(filtered)), random_state=42)
    st.markdown("#### Recovery & physiology relationships")
    chart_one, chart_two = st.columns(2, gap="large")
    with chart_one:
        fig = px.scatter(
            filtered_sample,
            x="day_strain",
            y="recovery_score",
            color="activity_type",
            opacity=0.56,
            hover_data=["sleep_hours", "hrv"],
            labels={
                "day_strain": "Daily strain · 0–21",
                "recovery_score": "Recovery score · %",
                "activity_type": "Activity",
                "sleep_hours": "Sleep · hours",
                "hrv": "HRV · ms",
            },
            title="Day strain × recovery score",
            color_discrete_sequence=px.colors.qualitative.Safe,
        )
        fig.add_hline(y=34, line_dash="dot", line_color=COLORS["red"], annotation_text="Low recovery rule")
        fig.add_vline(x=15, line_dash="dot", line_color=COLORS["amber"], annotation_text="High strain rule")
        fig.update_layout(height=390, legend_title_text="", margin=dict(l=10, r=15, t=55, b=10))
        st.plotly_chart(fig, use_container_width=True)

    with chart_two:
        fig = px.scatter(
            filtered_sample,
            x="sleep_efficiency",
            y="hrv",
            color="activity_type",
            opacity=0.52,
            hover_data=["sleep_hours", "recovery_score"],
            labels={
                "sleep_efficiency": "Sleep efficiency · %",
                "hrv": "Heart-rate variability · ms",
                "activity_type": "Activity",
                "sleep_hours": "Sleep · hours",
                "recovery_score": "Recovery · %",
            },
            title="Sleep efficiency × HRV",
            color_discrete_sequence=px.colors.qualitative.Safe,
        )
        fig.update_layout(height=390, legend_title_text="", margin=dict(l=10, r=15, t=55, b=10))
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("#### Activity comparison")
    activity_summary = (
        filtered.groupby("activity_type", as_index=False)
        .agg(
            median_activity_strain=("activity_strain", "median"),
            median_duration=("activity_duration_min", "median"),
            mean_recovery=("recovery_score", "mean"),
            records=("activity_type", "size"),
        )
        .sort_values("median_activity_strain", ascending=True)
    )
    fig = px.bar(
        activity_summary,
        x="median_activity_strain",
        y="activity_type",
        orientation="h",
        color="mean_recovery",
        color_continuous_scale=["#d9e7ee", "#27777b"],
        hover_data=["median_duration", "records"],
        labels={
            "median_activity_strain": "Median activity strain",
            "activity_type": "Activity type",
            "mean_recovery": "Mean recovery · %",
            "median_duration": "Median duration · min",
            "records": "Records",
        },
        title="Median activity strain by workout type",
    )
    fig.update_layout(height=400, margin=dict(l=10, r=15, t=55, b=10))
    st.plotly_chart(fig, use_container_width=True)
    st.caption(
        f"Filtered subset: {len(filtered):,} records. Scatterplots show up to "
        f"{min(sample_size, len(filtered)):,} sampled records. Participant-level "
        "repeated observations and confounders limit causal interpretation."
    )
    with st.expander("Inspect filtered summary table"):
        st.dataframe(
            activity_summary.rename(
                columns={
                    "activity_type": "Activity",
                    "median_activity_strain": "Median strain",
                    "median_duration": "Median duration (min)",
                    "mean_recovery": "Mean recovery (%)",
                    "records": "Records",
                }
            ).style.format(
                {
                    "Median strain": "{:.2f}",
                    "Median duration (min)": "{:.1f}",
                    "Mean recovery (%)": "{:.1f}",
                }
            ),
            hide_index=True,
            use_container_width=True,
        )


def render_model_page() -> None:
    render_header(
        "Model evaluation & methodology",
        "Held-out participant-level evaluation, class-wise performance, and explainability for the current baseline.",
        "03 / MODEL LAB",
    )
    if not METRICS_PATH.exists() or not IMPORTANCE_PATH.exists():
        st.warning("Evaluation artifacts are missing. Train the models to generate a report.")
        if st.button("Train baseline models", type="primary"):
            with st.spinner("Training and evaluating on a participant-level holdout…"):
                train_models()
            load_artifacts.clear()
            load_model_report.clear()
            st.rerun()
        return

    metrics, importance = load_model_report()
    report = metrics.get("risk_report", {})
    high_report = report.get("High Training Load Warning", {})
    high_support = int(high_report.get("support", 0))
    high_recall = float(high_report.get("recall", 0))
    source_name = "Synthetic fallback" if metrics.get("synthetic_fallback") else "Kaggle CSV"

    st.markdown(
        f'<span class="fitai-pill">{source_name.upper()}</span> '
        f'<span class="fitai-pill">{metrics["dataset_rows"]:,} RECORDS</span> '
        f'<span class="fitai-pill">{metrics["split_strategy"]}</span>',
        unsafe_allow_html=True,
    )
    st.write("")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Classifier accuracy", f"{metrics['risk_accuracy']:.3%}")
    m2.metric("High-warning recall", f"{high_recall:.1%}", help=f"Recall across {high_support:,} high-warning holdout records.")
    m3.metric("Recovery RMSE", f"{metrics['recovery_rmse']:.2f} pts")
    m4.metric("Recovery MAE", f"{metrics['recovery_mae']:.2f} pts")

    st.warning(
        "Interpret the classifier score carefully: risk classes are engineered from "
        "day-strain/recovery thresholds, and those same signals are model features. "
        "Accuracy therefore measures reproduction of the threshold labels—not validated "
        "detection of physiological overtraining. Check minority-class recall."
    )
    st.caption(
        f"{metrics['classifier']} + {metrics['regressor']} · "
        f"{metrics['training_rows']:,} training / {metrics['test_rows']:,} test rows · "
        f"{high_support:,} high-warning examples in the held-out fold."
    )

    detail_tab, importance_tab, method_tab = st.tabs(
        ["Classification report", "Feature importance", "Method & limitations"]
    )
    with detail_tab:
        class_names = ["Optimal", "Moderate", "High Training Load Warning"]
        class_rows = []
        for label in class_names:
            values = report.get(label, {})
            class_rows.append(
                {
                    "Risk class": label,
                    "Precision": values.get("precision", 0),
                    "Recall": values.get("recall", 0),
                    "F1-score": values.get("f1-score", 0),
                    "Support": int(values.get("support", 0)),
                }
            )
        st.dataframe(
            pd.DataFrame(class_rows).style.format(
                {"Precision": "{:.3f}", "Recall": "{:.3f}", "F1-score": "{:.3f}"}
            ),
            hide_index=True,
            use_container_width=True,
        )
        support = sum(int(row["Support"]) for row in class_rows)
        st.caption(f"Macro recall: {report.get('macro avg', {}).get('recall', 0):.3f} · Total held-out records: {support:,}")

    with importance_tab:
        top_features = importance.head(15).sort_values("importance")
        fig = px.bar(
            top_features,
            x="importance",
            y="feature",
            orientation="h",
            color="importance",
            color_continuous_scale=["#dcebed", "#23777b"],
            labels={
                "importance": "Mean decrease in impurity (relative)",
                "feature": "Encoded model feature",
            },
            title="Top 15 Random Forest features",
        )
        fig.update_layout(
            showlegend=False,
            coloraxis_showscale=False,
            height=520,
            margin=dict(l=10, r=15, t=60, b=10),
        )
        st.plotly_chart(fig, use_container_width=True)
        st.caption(
            "Impurity-based importance can favor correlated or high-cardinality features. "
            "It is not a causal explanation or a per-user explanation."
        )

    with method_tab:
        st.markdown("#### Label construction")
        st.code(
            "High warning : day_strain > 15 and recovery_score < 34\n"
            "Moderate     : day_strain >= 12 or recovery_score < 50 (unless high)\n"
            "Optimal      : otherwise",
            language="text",
        )
        st.markdown("#### Training and evaluation")
        st.markdown(
            f"""
            - **Classifier:** {metrics['classifier']}
            - **Regressor:** {metrics['regressor']}
            - **Split:** {metrics['split_strategy']}
            - **Preprocessing:** median imputation + standard scaling for numeric data; most-frequent imputation + one-hot encoding for activity.
            - **Recovery flow:** predict recovery from user inputs, then pass the estimate to the risk classifier. A measured wearable recovery score can optionally replace the estimate for classification.
            """
        )
        st.markdown("#### Limitations and next experiments")
        st.markdown(
            """
            - Threshold-generated labels are proxies, not independent ground truth.
            - Recovery RMSE should be interpreted against the recovery-score range and the performance of a mean-prediction baseline.
            - Group holdout reduces user leakage; further temporal validation is needed before claiming performance on future data.
            - Compare class-weighted models, calibrated probabilities, and threshold baselines; report per-class precision/recall and calibration.
            - Require domain-expert review, consent, and independently validated outcomes before any real-world coaching use.
            """
        )

    with st.expander("Retrain models from the current dataset"):
        st.caption("Retraining replaces the model and evaluation artifacts in the project folder.")
        if st.button("Retrain baseline models", type="primary"):
            with st.spinner("Training models and refreshing the evaluation report…"):
                train_models()
            load_artifacts.clear()
            load_model_report.clear()
            st.session_state.pop("fitai_result", None)
            st.rerun()


def main() -> None:
    selected = render_sidebar()
    try:
        artifacts = load_artifacts()
    except Exception as error:
        st.error(f"FitAI could not load or train its models: {error}")
        st.exception(error)
        st.stop()

    if selected == "Live estimator":
        render_estimator(artifacts)
    elif selected == "Dataset explorer":
        render_analytics()
    else:
        render_model_page()

    st.markdown("---")
    st.caption(
        "FITAI · Final-year engineering project prototype · Model predictions are estimates "
        "and are not medical advice."
    )


if __name__ == "__main__":
    main()
