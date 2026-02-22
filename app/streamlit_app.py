"""
streamlit_app.py
----------------
Enhanced Streamlit UI for the AI Dropout Prediction System.
Loads a pre-trained model — does NOT retrain on startup.

Run from project root:
    streamlit run app/streamlit_app.py
"""

import sys
import pathlib

# Ensure src/ is importable when run from the app/ directory
ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pandas as pd
import streamlit as st

from src.predict import predict_student, predict_batch, FEATURES
from src.counselling import get_counselling_plan

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AI Dropout Prediction System",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

    html, body, [class*="css"]  { font-family: 'Inter', sans-serif; }

    .risk-card {
        padding: 1.2rem 1.6rem;
        border-radius: 12px;
        margin-bottom: 1rem;
        font-size: 1.4rem;
        font-weight: 700;
        text-align: center;
        letter-spacing: 0.04em;
    }
    .low    { background: #dcfce7; color: #166534; border: 2px solid #86efac; }
    .medium { background: #fef9c3; color: #854d0e; border: 2px solid #fde047; }
    .high   { background: #fee2e2; color: #991b1b; border: 2px solid #fca5a5; }

    .counsel-item {
        background: #f8fafc;
        border-left: 4px solid #6366f1;
        padding: 0.6rem 1rem;
        border-radius: 6px;
        margin-bottom: 0.5rem;
        font-size: 0.95rem;
    }

    .metric-box {
        background: linear-gradient(135deg, #6366f1, #8b5cf6);
        color: white;
        border-radius: 10px;
        padding: 1rem;
        text-align: center;
    }
</style>
""", unsafe_allow_html=True)

# ── Header ────────────────────────────────────────────────────────────────────
st.markdown("""
# 🎓 AI-Based Dropout Prediction & Counselling System
*Enter student details to assess dropout risk and receive tailored support recommendations.*
""")
st.divider()

# ── Tabs ──────────────────────────────────────────────────────────────────────
tab_predict, tab_batch, tab_about = st.tabs(
    ["🔍 Individual Prediction", "📂 Batch Upload", "📖 About"]
)

# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 — Individual Prediction
# ══════════════════════════════════════════════════════════════════════════════
with tab_predict:
    with st.form("student_form"):
        col1, col2 = st.columns(2)

        with col1:
            st.subheader("📚 Academic")
            gpa               = st.slider("GPA (0 – 10)", 0.0, 10.0, 6.0, 0.1)
            attendance        = st.slider("Attendance (%)", 0, 100, 75)
            backlogs          = st.slider("Number of Backlogs", 0, 10, 0)
            assignment_delay  = st.slider("Assignment Delay (days)", 0, 30, 2)
            lms_logins        = st.slider("LMS Logins / Month", 0, 150, 50)

        with col2:
            st.subheader("🌱 Personal & Financial")
            stress_level    = st.slider("Stress Level (1–10)", 1, 10, 5)
            sleep_hours     = st.slider("Sleep Hours / Night", 0.0, 10.0, 7.0, 0.5)
            peer_score      = st.slider("Peer Interaction Score (1–10)", 1, 10, 6)
            family_income   = st.number_input("Monthly Family Income (₹)", 1_000, 1_00_000, 20_000, step=1_000)
            scholarship     = st.selectbox("Scholarship Received?", [("No", 0), ("Yes", 1)], format_func=lambda x: x[0])

        submitted = st.form_submit_button("🔍 Predict Dropout Risk", use_container_width=True, type="primary")

    if submitted:
        student = {
            "GPA": gpa,
            "Attendance": attendance,
            "Backlogs": backlogs,
            "Stress_Level": stress_level,
            "Sleep_Hours": sleep_hours,
            "Family_Income": family_income,
            "Scholarship": scholarship[1],
            "LMS_Logins": lms_logins,
            "Assignment_Delay": assignment_delay,
            "Peer_Score": peer_score,
        }

        try:
            risk_label, probability = predict_student(student)
        except FileNotFoundError as e:
            st.error(str(e))
            st.stop()

        # ── Result cards ──────────────────────────────────────────────────────
        res_col, prob_col = st.columns([2, 1])

        css_class = {"LOW RISK": "low", "MEDIUM RISK": "medium", "HIGH RISK": "high"}[risk_label]
        emoji     = {"LOW RISK": "🟢", "MEDIUM RISK": "🟡", "HIGH RISK": "🔴"}[risk_label]

        with res_col:
            st.markdown(
                f'<div class="risk-card {css_class}">{emoji} {risk_label}</div>',
                unsafe_allow_html=True,
            )

        with prob_col:
            st.metric("Dropout Probability", f"{probability:.1%}")

        # ── Counselling actions ───────────────────────────────────────────────
        st.subheader("🎯 Recommended Counselling Actions")
        actions = get_counselling_plan(student)
        for action in actions:
            st.markdown(f'<div class="counsel-item">{action}</div>', unsafe_allow_html=True)

        # ── SHAP explanation ──────────────────────────────────────────────────
        with st.expander("🔬 Why this prediction? (SHAP Explanation)", expanded=False):
            try:
                from src.explain import get_shap_waterfall_figure
                fig = get_shap_waterfall_figure(student)
                st.pyplot(fig, clear_figure=True)
                st.caption("Each bar shows how much a feature pushed the risk UP (red) or DOWN (blue).")
            except Exception as exc:
                st.warning(f"SHAP plot unavailable: {exc}")

# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 — Batch Prediction
# ══════════════════════════════════════════════════════════════════════════════
with tab_batch:
    st.subheader("📂 Batch Prediction via CSV Upload")
    st.info(
        f"Upload a CSV containing the following columns:\n\n"
        f"`{'`, `'.join(FEATURES)}`"
    )

    uploaded = st.file_uploader("Choose a CSV file", type="csv")

    if uploaded:
        try:
            df_in = pd.read_csv(uploaded)
            missing = set(FEATURES) - set(df_in.columns)
            if missing:
                st.error(f"Missing columns: {missing}")
            else:
                df_out = predict_batch(df_in)
                st.success(f"✅ Processed {len(df_out):,} students")

                # Summary stats
                summary = df_out["Risk_Level"].value_counts().rename("Count")
                c1, c2, c3 = st.columns(3)
                c1.metric("🟢 Low Risk",    summary.get("LOW RISK", 0))
                c2.metric("🟡 Medium Risk", summary.get("MEDIUM RISK", 0))
                c3.metric("🔴 High Risk",   summary.get("HIGH RISK", 0))

                st.dataframe(
                    df_out[FEATURES + ["Dropout_Probability", "Risk_Level"]],
                    use_container_width=True,
                )

                csv_bytes = df_out.to_csv(index=False).encode()
                st.download_button(
                    "📥 Download Results",
                    data=csv_bytes,
                    file_name="dropout_predictions.csv",
                    mime="text/csv",
                )
        except Exception as e:
            st.error(f"Error processing file: {e}")

# ══════════════════════════════════════════════════════════════════════════════
# TAB 3 — About
# ══════════════════════════════════════════════════════════════════════════════
with tab_about:
    st.subheader("ℹ️ About this Application")
    st.markdown("""
    This tool uses a trained **XGBoost** classifier to assess the risk of student dropout
    based on academic and personal factors.

    ### Features analysed
    | Feature | Description |
    |---|---|
    | GPA | Cumulative grade point average |
    | Attendance | % of classes attended |
    | Backlogs | Number of failed/pending subjects |
    | Stress Level | Self-reported on a 1–10 scale |
    | Sleep Hours | Average hours of sleep per night |
    | Family Income | Monthly household income (₹) |
    | Scholarship | Whether the student has a scholarship |
    | LMS Logins | Online learning platform engagement |
    | Assignment Delay | Average days of assignment delay |
    | Peer Score | Social interaction score (1–10) |

    ### Risk Thresholds
    - 🟢 **Low Risk** — Dropout probability < 40%
    - 🟡 **Medium Risk** — 40% ≤ probability < 70%
    - 🔴 **High Risk** — Dropout probability ≥ 70%

    ### Tech Stack
    `Python` · `XGBoost` · `Streamlit` · `SHAP` · `scikit-learn` · `pandas`
    """)
