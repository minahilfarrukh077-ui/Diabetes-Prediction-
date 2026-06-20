from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import requests
import streamlit as st

from src.common import (
    CLASS_DISTRIBUTION_PLOT_PATH,
    CONFUSION_MATRIX_PLOT_PATH,
    DEFAULT_INPUTS,
    FEATURE_IMPORTANCE_PLOT_PATH,
    FIELD_GROUPS,
    FIELD_HELP,
    GLOBAL_EXPLANATION_PATH,
    LOCAL_EXPLANATION_EXAMPLE_PATH,
    OPTION_LABELS,
    ROC_CURVE_PLOT_PATH,
    SHAP_BAR_PLOT_PATH,
    SHAP_SUMMARY_PLOT_PATH,
    TRAINING_REPORT_PATH,
    VALIDATION_BOUNDS,
)

DEFAULT_BACKEND_URL = os.getenv("BACKEND_URL", "http://127.0.0.1:8000")

DISPLAY_LABELS = {
    "HighBP": "High Blood Pressure",
    "HighChol": "High Cholesterol",
    "CholCheck": "Cholesterol Check (Last 5 Years)",
    "BMI": "Body Mass Index (BMI)",
    "Smoker": "Smoking History",
    "Stroke": "Stroke History",
    "HeartDiseaseorAttack": "Heart Disease / Heart Attack History",
    "PhysActivity": "Physical Activity",
    "Fruits": "Fruit Intake",
    "Veggies": "Vegetable Intake",
    "HvyAlcoholConsump": "Heavy Alcohol Consumption",
    "AnyHealthcare": "Healthcare Coverage",
    "NoDocbcCost": "Skipped Doctor Due To Cost",
    "GenHlth": "General Health",
    "MentHlth": "Poor Mental Health Days",
    "PhysHlth": "Poor Physical Health Days",
    "DiffWalk": "Difficulty Walking",
    "Sex": "Sex",
    "Age": "Age Group",
    "Education": "Education Level",
    "Income": "Income Level",
}

GROUP_DESCRIPTIONS = {
    "Group 1: Health Conditions": "Clinical history and health status indicators linked to diabetes risk.",
    "Group 2: Lifestyle": "Behavior, habits, and healthcare access variables from the BRFSS dataset.",
    "Group 3: Demographics": "Profile features that help the model contextualize the risk estimate.",
}

PAGE_OPTIONS = ["Prediction", "Model Dashboard", "Explainability"]


def inject_styles() -> None:
    st.markdown(
        """
        <style>
        .stApp {
            background: linear-gradient(180deg, #f7fafc 0%, #eef4f9 100%);
        }

        .block-container {
            max-width: 1400px;
            padding-top: 1.5rem;
            padding-bottom: 2.5rem;
        }

        [data-testid="stSidebar"] {
            background: #eaf2fb;
            border-right: 1px solid #d7e3f3;
        }

        [data-testid="stMetric"] {
            background: #ffffff;
            border: 1px solid #d9e2ec;
            border-radius: 18px;
            padding: 0.85rem 1rem;
            box-shadow: 0 10px 24px rgba(15, 23, 42, 0.05);
        }

        .hero-card {
            background: linear-gradient(135deg, #0f4c81 0%, #1b6ca8 100%);
            border-radius: 24px;
            padding: 1.8rem 1.9rem;
            color: #ffffff;
            box-shadow: 0 20px 44px rgba(15, 76, 129, 0.22);
            margin-bottom: 1.2rem;
        }

        .hero-card h1 {
            color: #ffffff;
            margin: 0.3rem 0 0.55rem 0;
            font-size: 2rem;
        }

        .hero-card p {
            margin: 0;
            font-size: 1rem;
            line-height: 1.65;
            color: rgba(255, 255, 255, 0.92);
        }

        .eyebrow {
            text-transform: uppercase;
            letter-spacing: 0.1em;
            font-size: 0.75rem;
            font-weight: 700;
            color: rgba(255, 255, 255, 0.78);
        }

        .hero-meta {
            display: flex;
            flex-wrap: wrap;
            gap: 0.55rem;
            margin-top: 1rem;
        }

        .hero-chip {
            background: rgba(255, 255, 255, 0.16);
            border: 1px solid rgba(255, 255, 255, 0.2);
            border-radius: 999px;
            padding: 0.42rem 0.75rem;
            font-size: 0.92rem;
        }

        .section-note {
            color: #52606d;
            font-size: 0.94rem;
            line-height: 1.6;
        }

        .result-card {
            border-radius: 22px;
            padding: 1.3rem 1.4rem;
            border: 1px solid #d9e2ec;
            margin-bottom: 1rem;
            box-shadow: 0 14px 30px rgba(15, 23, 42, 0.05);
        }

        .result-card.low {
            background: #f0fdf4;
            border-left: 8px solid #15803d;
        }

        .result-card.medium {
            background: #fffbeb;
            border-left: 8px solid #c2410c;
        }

        .result-card.high {
            background: #fef2f2;
            border-left: 8px solid #b91c1c;
        }

        .result-grid {
            display: grid;
            grid-template-columns: repeat(3, minmax(0, 1fr));
            gap: 0.8rem;
            margin-top: 1rem;
        }

        .result-stat {
            background: rgba(255, 255, 255, 0.72);
            border-radius: 16px;
            padding: 0.85rem 0.95rem;
        }

        .result-label {
            font-size: 0.82rem;
            color: #52606d;
            text-transform: uppercase;
            letter-spacing: 0.06em;
        }

        .result-value {
            color: #102a43;
            font-size: 1.3rem;
            font-weight: 700;
            margin-top: 0.25rem;
        }

        .risk-pill {
            display: inline-block;
            padding: 0.3rem 0.7rem;
            border-radius: 999px;
            font-size: 0.82rem;
            font-weight: 700;
            margin-top: 0.7rem;
        }

        .risk-pill.low {
            background: #dcfce7;
            color: #166534;
        }

        .risk-pill.medium {
            background: #fed7aa;
            color: #9a3412;
        }

        .risk-pill.high {
            background: #fecaca;
            color: #991b1b;
        }

        .insight-card {
            background: #ffffff;
            border: 1px solid #d9e2ec;
            border-radius: 18px;
            padding: 1rem 1.1rem;
            box-shadow: 0 10px 24px rgba(15, 23, 42, 0.05);
            margin-bottom: 1rem;
        }

        .insight-title {
            color: #102a43;
            font-size: 1rem;
            font-weight: 700;
            margin-bottom: 0.45rem;
        }

        .explanation-card {
            background: #ffffff;
            border: 1px solid #d9e2ec;
            border-radius: 18px;
            padding: 1.05rem 1.2rem;
            line-height: 1.65;
            box-shadow: 0 10px 24px rgba(15, 23, 42, 0.05);
        }

        .factor-card {
            border-radius: 16px;
            padding: 0.9rem 1rem;
            margin-bottom: 0.75rem;
            border: 1px solid #d9e2ec;
        }

        .factor-card.positive {
            background: #fef2f2;
            border-left: 6px solid #b91c1c;
        }

        .factor-card.negative {
            background: #eff6ff;
            border-left: 6px solid #0369a1;
        }

        .factor-name {
            color: #102a43;
            font-weight: 700;
            margin-bottom: 0.3rem;
        }

        .factor-meta {
            color: #52606d;
            font-size: 0.92rem;
            line-height: 1.5;
        }

        .stButton > button {
            height: 3rem;
            border-radius: 14px;
            background: #0f4c81;
            color: #ffffff;
            border: none;
            font-weight: 700;
        }

        .stButton > button:hover {
            background: #0b3d68;
            color: #ffffff;
        }

        .stButton > button:disabled {
            background: #9fb3c8;
            color: #f8fafc;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data(show_spinner=False)
def load_json_artifact(path_value: str) -> dict[str, Any] | list[Any] | None:
    path = Path(path_value)
    if not path.exists():
        return None
    return json.loads(path.read_text())


def check_backend(backend_url: str) -> tuple[bool, str]:
    try:
        response = requests.get(f"{backend_url}/health", timeout=5)
        response.raise_for_status()
        payload = response.json()
        if payload.get("model_loaded"):
            return True, "Backend is online and the BRFSS model is loaded."
        return False, "Backend is online, but the trained model is missing. Run `python main.py` first."
    except requests.RequestException as exc:
        return False, f"Backend connection failed: {exc}"


def fetch_metadata(backend_url: str) -> dict[str, Any] | None:
    try:
        response = requests.get(f"{backend_url}/metadata", timeout=5)
        response.raise_for_status()
        return response.json()
    except requests.RequestException:
        return None


def fetch_explanation_summary(backend_url: str) -> dict[str, Any] | None:
    try:
        response = requests.get(f"{backend_url}/explain/summary", timeout=10)
        response.raise_for_status()
        return response.json()
    except requests.RequestException:
        return None


def request_prediction_explanation(backend_url: str, payload: dict[str, int | float]) -> dict[str, Any]:
    response = requests.post(f"{backend_url}/explain", json=payload, timeout=20)
    response.raise_for_status()
    return response.json()


def get_display_label(feature: str) -> str:
    return DISPLAY_LABELS.get(feature, feature)


def format_feature_value(feature: str, value: Any) -> str:
    if feature in OPTION_LABELS:
        numeric_value = int(float(value))
        option_text = OPTION_LABELS[feature].get(numeric_value, str(numeric_value))
        return f"{option_text} ({numeric_value})"

    numeric_value = float(value)
    if numeric_value.is_integer():
        return str(int(numeric_value))
    return f"{numeric_value:.1f}"


def get_risk_level(probability: float) -> tuple[str, str, str]:
    if probability < 0.35:
        return (
            "Low Risk",
            "low",
            "This profile sits in the lower-risk range based on the selected BRFSS features.",
        )
    if probability < 0.7:
        return (
            "Medium Risk",
            "medium",
            "This profile shows mixed indicators, so the model estimates a moderate diabetes risk.",
        )
    return (
        "High Risk",
        "high",
        "This profile contains several strong risk indicators associated with diabetes in the training data.",
    )


def validate_payload(payload: dict[str, int | float]) -> list[str]:
    errors: list[str] = []
    for feature, value in payload.items():
        lower, upper = VALIDATION_BOUNDS[feature]
        if not lower <= float(value) <= upper:
            errors.append(
                f"{get_display_label(feature)} must stay between {lower} and {upper}."
            )
    return errors


def render_select_field(feature: str) -> int:
    options = list(OPTION_LABELS[feature].keys())
    return st.selectbox(
        get_display_label(feature),
        options=options,
        index=options.index(DEFAULT_INPUTS[feature]),
        format_func=lambda value: OPTION_LABELS[feature][value],
        help=FIELD_HELP[feature],
    )


def render_numeric_field(feature: str) -> int | float:
    lower, upper = VALIDATION_BOUNDS[feature]
    default = DEFAULT_INPUTS[feature]

    if isinstance(default, float):
        return st.number_input(
            get_display_label(feature),
            min_value=float(lower),
            max_value=float(upper),
            value=float(default),
            step=0.1,
            format="%.1f",
            help=FIELD_HELP[feature],
        )

    return st.number_input(
        get_display_label(feature),
        min_value=int(lower),
        max_value=int(upper),
        value=int(default),
        step=1,
        help=FIELD_HELP[feature],
    )


def render_field(feature: str) -> int | float:
    if feature in OPTION_LABELS:
        return render_select_field(feature)
    return render_numeric_field(feature)


def build_payload() -> dict[str, int | float]:
    payload: dict[str, int | float] = {}
    for title, fields in FIELD_GROUPS:
        with st.container(border=True):
            st.markdown(f"#### {title}")
            st.caption(GROUP_DESCRIPTIONS[title])
            columns = st.columns(2, gap="large")
            for index, feature in enumerate(fields):
                with columns[index % 2]:
                    payload[feature] = render_field(feature)
    return payload


def render_plot(title: str, path: Path, *, caption: str) -> None:
    with st.container(border=True):
        st.markdown(f"#### {title}")
        if path.exists():
            st.image(str(path), use_container_width=True)
            st.caption(caption)
        else:
            st.info(f"{title} will appear after the training script generates artifacts.")


def render_factor_cards(title: str, items: list[dict[str, Any]], *, tone: str) -> None:
    st.markdown(f"#### {title}")
    if not items:
        st.info("No explanation data is available for this section yet.")
        return

    for item in items[:5]:
        st.markdown(
            f"""
            <div class="factor-card {tone}">
                <div class="factor-name">{get_display_label(item["feature"])}</div>
                <div class="factor-meta">
                    Value: {format_feature_value(item["feature"], item["value"])}<br>
                    SHAP impact: {float(item["shap_value"]):+.4f}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_feature_importance_table(items: list[dict[str, Any]]) -> None:
    if not items:
        st.info("Global feature importance is not available yet.")
        return

    st.dataframe(
        [
            {
                "Feature": get_display_label(item["feature"]),
                "Mean |SHAP|": item.get("mean_abs_shap"),
                "Mean SHAP": item.get("mean_shap"),
            }
            for item in items[:10]
        ],
        use_container_width=True,
        hide_index=True,
    )


def render_result_card(explanation: dict[str, Any]) -> None:
    probability = float(explanation["probability_diabetic"])
    probability_pct = round(probability * 100, 2)
    risk_label, risk_class, risk_summary = get_risk_level(probability)

    st.markdown(
        f"""
        <div class="result-card {risk_class}">
            <div class="insight-title">Prediction Result</div>
            <div class="section-note">{risk_summary}</div>
            <span class="risk-pill {risk_class}">{risk_label}</span>
            <div class="result-grid">
                <div class="result-stat">
                    <div class="result-label">Model Output</div>
                    <div class="result-value">{explanation["label"]}</div>
                </div>
                <div class="result-stat">
                    <div class="result-label">Diabetes Probability</div>
                    <div class="result-value">{probability_pct}%</div>
                </div>
                <div class="result-stat">
                    <div class="result-label">Production Model</div>
                    <div class="result-value">{explanation["selected_model"]}</div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.progress(min(max(int(probability_pct), 0), 100))
    st.caption(f"Model selection policy: {explanation['selection_metric']}")


def display_prediction_result(explanation: dict[str, Any]) -> None:
    render_result_card(explanation)

    if explanation["prediction"] == 1:
        st.error("The model predicts a higher likelihood of diabetes for this BRFSS profile.")
    else:
        st.success("The model predicts a lower likelihood of diabetes for this BRFSS profile.")

    explanation_col, interpretation_col = st.columns([1.25, 1], gap="large")

    with explanation_col:
        st.markdown("### Why This Prediction Was Made")
        st.markdown(
            f"""
            <div class="explanation-card">
                {explanation["explanation_text"]}
            </div>
            """,
            unsafe_allow_html=True,
        )

    with interpretation_col:
        interpretation = explanation["clinical_interpretation"]
        st.markdown("### Clinical Interpretation")
        st.markdown(
            f"""
            <div class="insight-card">
                <div class="insight-title">Rule-Based Summary</div>
                <div class="section-note">{interpretation["summary"]}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if interpretation["triggered_rules"]:
            st.markdown("**Triggered Rules**")
            for rule in interpretation["triggered_rules"]:
                st.write(f"- {rule['message']}")
        else:
            st.info("No clinical interpretation rules were triggered for this profile.")

    factor_left, factor_right = st.columns(2, gap="large")
    with factor_left:
        render_factor_cards("Top 5 Risk Factors", explanation["top_positive_features"], tone="positive")
    with factor_right:
        render_factor_cards(
            "Top 5 Protective Factors",
            explanation["top_negative_features"],
            tone="negative",
        )


def get_selected_model_metrics(training_report: dict[str, Any] | None) -> dict[str, Any] | None:
    if not training_report:
        return None

    selected_model = training_report.get("selected_model")
    for model_entry in training_report.get("models", []):
        if model_entry.get("model_name") == selected_model:
            return model_entry
    return None


def render_model_metrics(training_report: dict[str, Any] | None) -> None:
    selected_metrics = get_selected_model_metrics(training_report)
    if not selected_metrics:
        st.info("Training metrics will appear here after `python main.py` generates the report.")
        return

    metric_columns = st.columns(5, gap="medium")
    metric_columns[0].metric("Accuracy", f"{selected_metrics['accuracy']:.4f}")
    metric_columns[1].metric("Precision", f"{selected_metrics['precision']:.4f}")
    metric_columns[2].metric("Recall", f"{selected_metrics['recall']:.4f}")
    metric_columns[3].metric("F1-score", f"{selected_metrics['f1_score']:.4f}")
    metric_columns[4].metric("ROC AUC", f"{selected_metrics['roc_auc']:.4f}")


def render_prediction_page(
    backend_url: str,
    is_ready: bool,
    metadata: dict[str, Any] | None,
    training_report: dict[str, Any] | None,
) -> None:
    st.markdown("## Prediction")
    st.markdown(
        '<div class="section-note">Use the grouped BRFSS inputs below to generate a diabetes risk prediction and patient-level explanation.</div>',
        unsafe_allow_html=True,
    )

    form_column, side_column = st.columns([1.7, 1], gap="large")

    with form_column:
        with st.form("prediction_form", clear_on_submit=False):
            payload = build_payload()
            validation_errors = validate_payload(payload)

            if validation_errors:
                for error in validation_errors:
                    st.error(error)

            submitted = st.form_submit_button(
                "Generate Prediction",
                use_container_width=True,
                disabled=(not is_ready) or bool(validation_errors),
            )

        if submitted:
            with st.spinner("Generating prediction and explanation..."):
                try:
                    explanation = request_prediction_explanation(backend_url, payload)
                except requests.HTTPError as exc:
                    detail = "Backend request failed."
                    try:
                        detail = exc.response.json().get("detail", detail)
                    except ValueError:
                        pass
                    st.error(detail)
                except requests.RequestException as exc:
                    st.error(f"Could not reach the backend API: {exc}")
                else:
                    st.session_state["latest_explanation"] = explanation
                    st.success("Prediction completed successfully.")

    with side_column:
        selected_metrics = get_selected_model_metrics(training_report)
        st.markdown(
            """
            <div class="insight-card">
                <div class="insight-title">Screening Overview</div>
                <div class="section-note">
                    This dashboard uses the deployed Random Forest pipeline trained on the BRFSS diabetes dataset.
                    Results should be treated as model-assisted screening outputs, not medical diagnosis.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        with st.container(border=True):
            st.markdown("#### Deployment Snapshot")
            st.write(f"Backend URL: `{backend_url}`")
            st.write(f"Model: `{metadata['selected_model'] if metadata else 'Random Forest'}`")
            st.write(f"Dataset: `{metadata['dataset_used'] if metadata else 'diabetes_brfss_binary.csv'}`")
            if selected_metrics:
                st.write(f"Recall: `{selected_metrics['recall']:.4f}`")
                st.write(f"F1-score: `{selected_metrics['f1_score']:.4f}`")

        with st.container(border=True):
            st.markdown("#### Input Guide")
            st.caption("Health Conditions: clinical and current health indicators.")
            st.caption("Lifestyle: behavior, diet, activity, and access patterns.")
            st.caption("Demographics: age, sex, education, and income groups.")

    latest_explanation = st.session_state.get("latest_explanation")
    st.markdown("### Latest Result")
    if latest_explanation:
        display_prediction_result(latest_explanation)
    else:
        st.info("Submit a BRFSS profile to see prediction, SHAP explanation, and clinical interpretation.")


def render_model_dashboard(
    summary: dict[str, Any] | None,
    training_report: dict[str, Any] | None,
) -> None:
    st.markdown("## Model Dashboard")
    st.markdown(
        '<div class="section-note">This page summarizes the production model performance and the saved evaluation visuals from the training pipeline.</div>',
        unsafe_allow_html=True,
    )

    render_model_metrics(training_report)

    note_column, table_column = st.columns([1, 1.25], gap="large")
    with note_column:
        st.markdown(
            f"""
            <div class="insight-card">
                <div class="insight-title">Production Model</div>
                <div class="section-note">
                    {summary['selected_model'] if summary else 'Random Forest'} remains the final deployed model.
                    Selection is based on <strong>{summary['selection_metric'] if summary else '0.6 * cv_recall + 0.4 * cv_f1'}</strong>,
                    prioritizing recall and F1-score for healthcare-oriented screening.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with table_column:
        with st.container(border=True):
            st.markdown("#### Top Global Features")
            global_importance = summary.get("global_feature_importance", []) if summary else []
            if not global_importance:
                global_artifact = load_json_artifact(str(GLOBAL_EXPLANATION_PATH))
                if isinstance(global_artifact, list):
                    global_importance = global_artifact
            render_feature_importance_table(global_importance)

    first_row = st.columns(2, gap="large")
    with first_row[0]:
        render_plot(
            "Confusion Matrix",
            CONFUSION_MATRIX_PLOT_PATH,
            caption="Holdout-set confusion matrix for the final Random Forest model.",
        )
    with first_row[1]:
        render_plot(
            "ROC Curve",
            ROC_CURVE_PLOT_PATH,
            caption="Receiver operating characteristic curve showing discrimination performance.",
        )

    second_row = st.columns(2, gap="large")
    with second_row[0]:
        render_plot(
            "Feature Importance",
            FEATURE_IMPORTANCE_PLOT_PATH,
            caption="Global feature importance ranked by SHAP impact.",
        )
    with second_row[1]:
        render_plot(
            "Class Distribution",
            CLASS_DISTRIBUTION_PLOT_PATH,
            caption="Balanced BRFSS class distribution used in the final training dataset.",
        )


def get_local_explanation(summary: dict[str, Any] | None) -> dict[str, Any] | None:
    latest_explanation = st.session_state.get("latest_explanation")
    if latest_explanation:
        return latest_explanation

    local_artifact = load_json_artifact(str(LOCAL_EXPLANATION_EXAMPLE_PATH))
    if isinstance(local_artifact, dict):
        return local_artifact

    if summary and isinstance(summary.get("example_local_explanation"), dict):
        return summary["example_local_explanation"]
    return None


def render_explainability_dashboard(summary: dict[str, Any] | None) -> None:
    st.markdown("## Explainability")
    st.markdown(
        '<div class="section-note">Review the global SHAP behavior of the model and the local factors behind an individual prediction.</div>',
        unsafe_allow_html=True,
    )

    top_row = st.columns(2, gap="large")
    with top_row[0]:
        render_plot(
            "SHAP Summary Plot",
            SHAP_SUMMARY_PLOT_PATH,
            caption="Global SHAP summary showing which features push predictions higher or lower.",
        )
    with top_row[1]:
        render_plot(
            "SHAP Global Importance",
            SHAP_BAR_PLOT_PATH,
            caption="Average absolute SHAP value for the most influential BRFSS features.",
        )

    with st.container(border=True):
        st.markdown("#### Global Feature Signals")
        global_importance = summary.get("global_feature_importance", []) if summary else []
        if not global_importance:
            global_artifact = load_json_artifact(str(GLOBAL_EXPLANATION_PATH))
            if isinstance(global_artifact, list):
                global_importance = global_artifact
        render_feature_importance_table(global_importance)

    local_explanation = get_local_explanation(summary)
    st.markdown("### Patient-Level Explanation")
    if not local_explanation:
        st.info("Run a prediction first to view patient-level explanation details.")
        return

    if st.session_state.get("latest_explanation"):
        st.success("Showing the explanation for the most recent prediction.")
    else:
        st.info("Showing a saved example explanation from the artifacts folder.")

    explanation_text = local_explanation.get(
        "explanation_text",
        "The local explanation text is not available yet.",
    )

    st.markdown(
        f"""
        <div class="explanation-card">
            <div class="insight-title">Why This Prediction Was Made</div>
            <div class="section-note">{explanation_text}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    local_left, local_right = st.columns(2, gap="large")
    with local_left:
        render_factor_cards(
            "Top 5 Risk Factors",
            local_explanation.get("top_positive_features", []),
            tone="positive",
        )
    with local_right:
        render_factor_cards(
            "Top 5 Protective Factors",
            local_explanation.get("top_negative_features", []),
            tone="negative",
        )


def render_header(metadata: dict[str, Any] | None, is_ready: bool) -> None:
    dataset_name = metadata["dataset_used"] if metadata else "diabetes_brfss_binary.csv"
    model_name = metadata["selected_model"] if metadata else "Random Forest"
    backend_status = "Connected" if is_ready else "Offline"
    st.markdown(
        f"""
        <div class="hero-card">
            <div class="eyebrow">Final-Year Project Dashboard</div>
            <h1>Diabetes Prediction System</h1>
            <p>
                Presentation-ready BRFSS diabetes screening dashboard with FastAPI prediction services,
                Random Forest modeling, SHAP explainability, and structured evaluation artifacts.
            </p>
            <div class="hero-meta">
                <span class="hero-chip">Dataset: {dataset_name}</span>
                <span class="hero-chip">Model: {model_name}</span>
                <span class="hero-chip">Backend: {backend_status}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar(
    default_backend_url: str,
) -> tuple[str, str, bool, str, dict[str, Any] | None, dict[str, Any] | None]:
    with st.sidebar:
        st.markdown("## Navigation")
        page = st.radio("Select page", PAGE_OPTIONS, label_visibility="collapsed")

        st.markdown("## Backend")
        st.caption("Update this only if the FastAPI server is running on a different address.")
        backend_url = st.text_input("Backend URL", value=default_backend_url, key="backend_url")

        is_ready, status_message = check_backend(backend_url)
        metadata = fetch_metadata(backend_url) if is_ready else None
        summary = fetch_explanation_summary(backend_url) if is_ready else None

        if is_ready:
            st.success(status_message)
        else:
            st.warning(status_message)
            st.code("python main.py\nuvicorn api:app --reload\nstreamlit run app.py")

        if metadata:
            st.caption(f"Dataset: {metadata['dataset_used']}")
            st.caption(f"Model: {metadata['selected_model']}")

        st.markdown("## Dashboard Guide")
        st.caption("Prediction: submit a BRFSS profile and review the result.")
        st.caption("Model Dashboard: inspect evaluation metrics and saved plots.")
        st.caption("Explainability: review SHAP and patient-level reasoning.")

    return page, backend_url, is_ready, status_message, metadata, summary


def main() -> None:
    st.set_page_config(page_title="Diabetes Prediction System", layout="wide")
    inject_styles()

    training_report = load_json_artifact(str(TRAINING_REPORT_PATH))
    if not isinstance(training_report, dict):
        training_report = None

    page, backend_url, is_ready, _, metadata, summary = render_sidebar(DEFAULT_BACKEND_URL)
    render_header(metadata, is_ready)

    if page == "Prediction":
        render_prediction_page(backend_url, is_ready, metadata, training_report)
    elif page == "Model Dashboard":
        render_model_dashboard(summary, training_report)
    else:
        render_explainability_dashboard(summary)


if __name__ == "__main__":
    main()
