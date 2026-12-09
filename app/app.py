"""Streamlit serving application for the Mobile Usage Addiction Prediction MLOps Pipeline.

Features:
- Live model inference with dynamic behavioral feature engineering and risk scoring.
- Production payload and prediction logging for real-time data drift monitoring.
- Model lineage, Optuna trials, and multi-criteria champion benchmark inspector.
- Kolmogorov-Smirnov statistical data drift monitoring dashboard.
"""
import sys
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent if (Path(__file__).resolve().parent / "models").exists() else Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st

from src.monitor_drift import (
    INFERENCE_LOG_PATH,
    REFERENCE_DATA_PATH,
    analyze_drift,
    load_inference_logs,
    log_inference,
    generate_sample_inferences,
)
from src.feature_engineering import engineer_features, SELECTED_FEATURES

MODEL_PATH = PROJECT_ROOT / "models" / "model.pkl"
SELECTION_PATH = PROJECT_ROOT / "reports" / "model_selection.json"
METRICS_PATH = PROJECT_ROOT / "reports" / "metrics.json"

st.set_page_config(
    page_title="Mobile usage insights",
    page_icon=":material/phone_iphone:",
    layout="wide",
    initial_sidebar_state="auto",
)

@st.cache_resource
def load_champion_model():
    if MODEL_PATH.exists():
        try:
            return joblib.load(MODEL_PATH)
        except Exception as exc:
            st.warning(
                "The saved model was created with an incompatible scikit-learn version. "
                "Retraining a compatible model now.",
                icon=":material/warning:",
            )
            print(f"[MODEL] Incompatible saved model at {MODEL_PATH}: {exc}")

    # Retrain with the active environment when the artifact is missing or incompatible.
    from sklearn.ensemble import GradientBoostingRegressor

    X_train_path = PROJECT_ROOT / "data" / "processed" / "X_train.csv"
    y_train_path = PROJECT_ROOT / "data" / "processed" / "y_train.csv"
    if X_train_path.exists() and y_train_path.exists():
        X_tr = pd.read_csv(X_train_path)
        y_tr = pd.read_csv(y_train_path).iloc[:, 0]
    else:
        raw_path = PROJECT_ROOT / "data" / "raw" / "phone_addiction_dataset.csv"
        if not raw_path.exists():
            st.error(
                "No compatible model and no training data are available.",
                icon=":material/error:",
            )
            return None
        df_raw = pd.read_csv(raw_path)
        df_raw.columns = [c.lower() for c in df_raw.columns]
        df_eng = engineer_features(df_raw)
        X_tr = df_eng[SELECTED_FEATURES]
        y_tr = df_raw["addiction_level"]

    fallback_model = GradientBoostingRegressor(
        n_estimators=600,
        learning_rate=0.06955325730232478,
        max_depth=6,
        min_samples_split=10,
        min_samples_leaf=10,
        random_state=42,
    )
    fallback_model.fit(X_tr, y_tr)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(fallback_model, MODEL_PATH)
    st.success(
        "Compatible model trained and saved successfully.",
        icon=":material/check_circle:",
    )
    return fallback_model


@st.cache_data
def load_reports():
    selection, metrics = None, None
    if SELECTION_PATH.exists():
        with open(SELECTION_PATH, "r", encoding="utf-8") as f:
            selection = json.load(f)
    if METRICS_PATH.exists():
        with open(METRICS_PATH, "r", encoding="utf-8") as f:
            metrics = json.load(f)
    return selection, metrics


model = load_champion_model()
selection, metrics = load_reports()

# Sidebar: System Metadata
with st.sidebar:
    st.title("Mobile wellness", icon=":material/phone_iphone:")
    st.caption("Model monitoring workspace")

    if selection and "champion" in selection:
        champ = selection["champion"]
        st.badge("Champion model", color="green", icon=":material/verified:")
        st.markdown(f"**{champ['display_name']}**")
        st.caption(
            f"Validation R² {champ['criteria']['validation_r2_pct']:.2f}% · "
            f"Gap {champ['criteria']['r2_gap_pct']:.2f} pp · "
            f"{champ['criteria']['model_size_mb']:.3f} MB"
        )
    else:
        st.warning("Model selection metadata not found.", icon=":material/warning:")

    st.caption("DVC pipeline · Drift monitoring")

st.title("Mobile usage insights", icon=":material/insights:")
st.caption(
    "Explore usage risk predictions, model quality, and production data health."
)
active_view = st.segmented_control(
    "Workspace",
    ["Predict", "Model quality", "Monitoring"],
    default="Predict",
    label_visibility="collapsed",
    width="stretch",
    key="workspace_view",
)

# ------------------ TAB 1: LIVE INFERENCE ------------------
if active_view == "Predict":
    st.header("Estimate usage risk", icon=":material/psychology:")
    st.write(
        "Enter user smartphone usage habits and behavioral metrics. "
        "The automated pipeline computes the 15 behavioral interaction features in real time."
    )
    with st.container(border=True):
        st.caption("Score guide")
        with st.container(horizontal=True, gap="medium"):
            st.badge("Low · under 4.5", color="green", icon=":material/check_circle:")
            st.badge("Moderate · 4.5 to <7.5", color="orange", icon=":material/monitor_heart:")
            st.badge("Severe · 7.5 and above", color="red", icon=":material/warning:")
        st.caption("This estimate is for informational screening and is not a clinical diagnosis.")

    if model is None:
        st.error(
            "Champion model not found at `models/model.pkl`. Please execute the training pipeline first.",
            icon=":material/error:",
        )
    else:
        with st.form("prediction_form"):
            col1, col2, col3 = st.columns(3, gap="medium", wrap=True)

            with col1:
                with st.container(border=True):
                    st.subheader("Usage patterns", icon=":material/schedule:")
                    daily_usage = st.slider("Daily usage (hours)", 0.5, 14.0, 6.0, step=0.25)
                    weekend_usage = st.slider("Weekend usage (hours)", 0.5, 16.0, 7.5, step=0.25)
                    screen_before_bed = st.slider("Screen time before bed (hours)", 0.0, 4.0, 1.2, step=0.1)
                    phone_checks = st.slider("Phone checks per day", 10, 200, 85, step=5)

            with col2:
                with st.container(border=True):
                    st.subheader("Activity breakdown", icon=":material/category:")
                    social_media = st.slider("Social media (hours)", 0.0, 8.0, 3.0, step=0.25)
                    gaming = st.slider("Gaming (hours)", 0.0, 8.0, 1.5, step=0.25)
                    education = st.slider("Education (hours)", 0.0, 6.0, 1.0, step=0.25)
                    apps_used = st.slider("Apps used daily", 2, 35, 14, step=1)

            with col3:
                with st.container(border=True):
                    st.subheader("Health and wellbeing", icon=":material/self_improvement:")
                    sleep = st.slider("Sleep duration (hours)", 3.0, 11.0, 6.5, step=0.25)
                    exercise = st.slider("Daily exercise (hours)", 0.0, 4.0, 1.0, step=0.25)
                    anxiety = st.slider("Anxiety level (1–10)", 1, 10, 5)
                    depression = st.slider("Depression level (1–10)", 1, 10, 4)
                    self_esteem = st.slider("Self-esteem (1–10)", 1, 10, 6)

            submitted = st.form_submit_button(
                "Generate prediction",
                type="primary",
                icon=":material/arrow_forward:",
                width="stretch",
            )

        if submitted:
            # Raw input dictionary
            raw_input = {
                "daily_usage_hours": daily_usage,
                "weekend_usage_hours": weekend_usage,
                "screen_time_before_bed": screen_before_bed,
                "phone_checks_per_day": phone_checks,
                "time_on_social_media": social_media,
                "time_on_gaming": gaming,
                "time_on_education": education,
                "apps_used_daily": apps_used,
                "sleep_hours": sleep,
                "exercise_hours": exercise,
                "anxiety_level": anxiety,
                "depression_level": depression,
                "self_esteem": self_esteem,
            }

            # Run through feature engineering
            input_df = pd.DataFrame([raw_input])
            engineered_df = engineer_features(input_df)
            X_input = engineered_df[SELECTED_FEATURES]

            # Predict and clamp [1.0, 10.0]
            raw_pred = model.predict(X_input)[0]
            pred = float(np.clip(raw_pred, 1.0, 10.0))

            if pred >= 7.5:
                risk_label = "Severe Addiction Risk"
                risk_color = "red"
                risk_icon = ":material/warning:"
            elif pred >= 4.5:
                risk_label = "Moderate Usage Level"
                risk_color = "orange"
                risk_icon = ":material/monitor_heart:"
            else:
                risk_label = "Healthy / Low Risk"
                risk_color = "green"
                risk_icon = ":material/check_circle:"

            # Log to production monitoring store
            log_inference(X_input, pred, risk_level=risk_label)

            with st.container(border=True):
                res_col1, res_col2 = st.columns(2, gap="large", wrap=True)

                with res_col1:
                    st.metric(
                        "Predicted usage score",
                        f"{pred:.2f} / 10",
                        help="Model estimate on a scale from 1 (low) to 10 (severe).",
                        border=True,
                    )
                    st.badge(risk_label, color=risk_color, icon=risk_icon)
                    st.progress(float((pred - 1.0) / 9.0), text="Score on a 1–10 scale")

                with res_col2:
                    st.subheader("Behavioral indicators", icon=":material/query_stats:")
                    st.write(f"**Apps × daily usage:** {X_input['apps_x_usage'].values[0]:.1f}")
                    st.write(f"**Usage-to-sleep ratio:** {X_input['usage_sleep_ratio'].values[0]:.2f}")
                    st.write(
                        f"**Social + gaming:** {X_input['social_gaming_total'].values[0]:.1f} hours "
                        f"({X_input['leisure_share'].values[0] * 100:.1f}% of daily use)"
                    )
                    st.write(f"**Hourly check rate:** {X_input['checks_per_hour'].values[0]:.1f} checks/hour")

# ------------------ TAB 2: MODEL LINEAGE & METRICS ------------------
elif active_view == "Model quality":
    st.header("Model quality", icon=":material/monitoring:")
    st.write(
        "Candidate regressors were trained with Optuna hyperparameter optimization and cross-validated. "
        "The champion model is selected using strict overfitting limits, validation score, and low-latency tie-breaking."
    )

    comp_csv = PROJECT_ROOT / "reports" / "model_comparison.csv"
    if comp_csv.exists():
        comp_df = pd.read_csv(comp_csv)
        with st.container(border=True):
            st.subheader("Candidate comparison", icon=":material/table_chart:")
            st.dataframe(
                comp_df,
                hide_index=True,
                alt="Comparison of candidate models and validation metrics",
            )
    elif selection:
        st.json(selection)
    else:
        st.info("Run `dvc repro` to generate comparison metrics.", icon=":material/info:")

    if metrics:
        st.subheader("Unseen test set", icon=":material/assessment:")
        metric_cols = st.columns(2, gap="medium", wrap=True)
        metric_cols[0].metric("Test R² score", f"{metrics.get('test_r2', 0.0):.4f}", border=True)
        metric_cols[1].metric("Mean absolute error", f"{metrics.get('test_mae', 0.0):.4f}", border=True)
        metric_cols[0].metric("Root mean squared error", f"{metrics.get('test_rmse', 0.0):.4f}", border=True)
        metric_cols[1].metric(
            "Within ±1.0 point",
            f"{metrics.get('test_accuracy_within_1pt', 0.0) * 100:.1f}%",
            border=True,
        )

# ------------------ TAB 3: DATA DRIFT MONITORING ------------------
else:
    st.header("Production monitoring", icon=":material/query_stats:")
    st.write(
        "Production inference requests are continuously evaluated against baseline training distributions "
        "using the two-sample **Kolmogorov-Smirnov (KS)** statistical hypothesis test."
    )

    col_btn1, col_btn2 = st.columns(2, gap="medium", wrap=True)
    with col_btn1:
        run_check = st.button(
            "Run drift check",
            type="primary",
            icon=":material/refresh:",
            width="stretch",
        )
    with col_btn2:
        if st.button(
            "Generate sample logs",
            icon=":material/science:",
            width="stretch",
        ):
            generate_sample_inferences(n_samples=50, drift=False)
            st.success("Generated 50 sample production records.", icon=":material/check_circle:")
            st.rerun()

    log_df = load_inference_logs(INFERENCE_LOG_PATH)
    if not log_df.empty:
        st.metric("Production records", f"{len(log_df):,}", border=True)

        if run_check or len(log_df) >= 5:
            ref_path = REFERENCE_DATA_PATH if REFERENCE_DATA_PATH.exists() else PROJECT_ROOT / "data" / "processed" / "X_train.csv"
            if ref_path.exists():
                ref_df = pd.read_csv(ref_path)
                report = analyze_drift(ref_df, log_df)

                with st.container(border=True):
                    if report["dataset_drift_detected"]:
                        st.warning("Distribution drift detected.", icon=":material/warning:")
                    else:
                        st.success("No significant distribution drift detected.", icon=":material/check_circle:")
                    st.metric(
                        "Features with drift",
                        f"{report['drifted_features']} / {report['total_features']}",
                        help=f"{report['drift_share_pct']}% of monitored features",
                        border=True,
                    )

                drift_rows = []
                for feat, d in report["features"].items():
                    drift_rows.append({
                        "Feature": feat,
                        "Status": "Drift detected" if d["drift_detected"] else "Healthy",
                        "p-value": round(d["p_value"], 4),
                        "KS Statistic": round(d["ks_statistic"], 4),
                        "Baseline Mean": round(d.get("reference_mean", 0.0), 2),
                        "Production Mean": round(d.get("current_mean", 0.0), 2),
                        "Mean Shift": round(d.get("mean_shift", 0.0), 2),
                    })
                st.dataframe(
                    pd.DataFrame(drift_rows),
                    hide_index=True,
                    alt="Statistical drift results for each monitored feature",
                )

        with st.expander("Recent production logs", icon=":material/history:"):
            st.dataframe(
                log_df.tail(10),
                hide_index=True,
                alt="The ten most recent production inference records",
            )
    else:
        st.info(
            "No production inferences logged yet. Submit a prediction or generate sample logs to begin monitoring.",
            icon=":material/info:",
        )
