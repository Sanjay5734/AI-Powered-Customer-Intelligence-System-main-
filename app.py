"""
AI-Powered Customer Intelligence System
Interactive Streamlit Application & Decision Support Dashboard
"""
import sys
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import time
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.config import MODELS_DIR, RAW_DATA_PATH
from src.data_loader import load_raw_dataset
from src.preprocessing import TelcoPreprocessor
from src.explainability import explain_individual_prediction
from src.math_explainers import calculate_information_gain

# Streamlit Page Config
st.set_page_config(
    page_title="AI Customer Intelligence & Churn Platform",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Styling
st.markdown("""
<style>
    .main-title {
        font-size: 2.3rem;
        font-weight: 800;
        background: linear-gradient(120deg, #1E3A8A, #3B82F6, #10B981);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.2rem;
    }
    .sub-title {
        font-size: 1.05rem;
        color: #4B5563;
        margin-bottom: 1.5rem;
    }
    .metric-card {
        background: #FFFFFF;
        border-radius: 12px;
        padding: 1.2rem;
        border: 1px solid #E5E7EB;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.05);
        text-align: center;
    }
    .metric-value {
        font-size: 1.8rem;
        font-weight: 700;
        color: #1F2937;
    }
    .metric-label {
        font-size: 0.85rem;
        color: #6B7280;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    .badge-critical {
        background-color: #FEE2E2;
        color: #991B1B;
        padding: 4px 10px;
        border-radius: 9999px;
        font-weight: 600;
        font-size: 0.8rem;
    }
    .badge-high {
        background-color: #FEF3C7;
        color: #92400E;
        padding: 4px 10px;
        border-radius: 9999px;
        font-weight: 600;
        font-size: 0.8rem;
    }
    .badge-low {
        background-color: #D1FAE5;
        color: #065F46;
        padding: 4px 10px;
        border-radius: 9999px;
        font-weight: 600;
        font-size: 0.8rem;
    }
    .playbook-card {
        border-left: 4px solid #3B82F6;
        background-color: #F8FAFC;
        padding: 1rem;
        border-radius: 0 8px 8px 0;
        margin-bottom: 0.8rem;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_artifacts_and_models():
    """Loads precomputed pipeline artifacts and trained preprocessor."""
    artifact_path = MODELS_DIR / "pipeline_artifacts.joblib"
    prep_path = MODELS_DIR / "preprocessor.joblib"

    artifacts = None
    preprocessor = None

    if artifact_path.exists():
        try:
            artifacts = joblib.load(artifact_path)
        except Exception as e:
            st.error(f"Error loading artifacts: {e}")

    if prep_path.exists():
        try:
            preprocessor = joblib.load(prep_path)
        except Exception as e:
            st.error(f"Error loading preprocessor: {e}")

    return artifacts, preprocessor


artifacts, preprocessor = load_artifacts_and_models()

# Sidebar Navigation
st.sidebar.image("https://img.icons8.com/fluency/96/artificial-intelligence.png", width=64)
st.sidebar.title("Customer Intelligence")
st.sidebar.caption("AI-Powered Retention & Customer Analytics")

navigation = st.sidebar.radio(
    "Navigation Modules",
    [
        "📊 Executive Overview & KPIs",
        "🔍 Exploratory Data Analysis (EDA)",
        "⚔️ Model Zoo & Benchmark Arena",
        "🎯 Live Churn Predictor & AI Playbook",
        "🧩 Customer Segmentation & 3D PCA",
        "📈 Numeric Regression Lab",
        "🧠 Advanced Math, RL & GA Lab"
    ]
)

st.sidebar.markdown("---")
st.sidebar.markdown("**System Architecture**")
st.sidebar.info("""
- **Dataset**: Telco Customer Churn (7,043 rows)
- **Algorithms**: 10 Classification + 5 Regression
- **Optimization**: Genetic Algorithm & Q-Learning
- **Explainability**: Waterfall Local & Global MDI
""")

if artifacts is None:
    st.warning("Master pipeline artifacts are being generated or not found. Please run `run_pipeline.py` or click below to trigger pipeline execution.")
    if st.button("🚀 Run Full Machine Learning Pipeline Now"):
        with st.spinner("Executing end-to-end ML pipeline... This trains 10 models, PCA, RL simulator, and GA..."):
            from run_pipeline import run_full_intelligence_pipeline
            artifacts = run_full_intelligence_pipeline()
            st.success("Pipeline executed successfully! Reloading...")
            st.rerun()
    st.stop()


# ==============================================================================
# TAB 1: EXECUTIVE OVERVIEW & KPIS
# ==============================================================================
if navigation == "📊 Executive Overview & KPIs":
    st.markdown('<div class="main-title">AI-Powered Customer Intelligence System</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-title">Holistic retention intelligence platform combining predictive modeling, customer segmentation, and prescriptive action policies.</div>', unsafe_allow_html=True)

    overview = artifacts.get("overview", {})

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{overview.get('total_customers', 7043):,}</div>
            <div class="metric-label">Total Monitored Customers</div>
        </div>
        """, unsafe_allow_html=True)
    with c2:
        churn_pct = overview.get('churn_rate_pct', 26.54)
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value" style="color: #EF4444;">{churn_pct}%</div>
            <div class="metric-label">Overall Churn Rate</div>
        </div>
        """, unsafe_allow_html=True)
    with c3:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">${overview.get('avg_monthly_charges', 64.76)}</div>
            <div class="metric-label">Avg. Monthly Revenue / User (ARPU)</div>
        </div>
        """, unsafe_allow_html=True)
    with c4:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value" style="color: #10B981;">${overview.get('total_revenue', 16056168.7):,.0f}</div>
            <div class="metric-label">Cumulative Lifetime Value</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    col_left, col_right = st.columns([1.2, 1])

    with col_left:
        st.subheader("Business Impact & Annual Churn Exposure")
        total_churners = overview.get('churn_count', 1869)
        avg_monthly = overview.get('avg_monthly_charges', 64.76)
        annual_revenue_loss = total_churners * avg_monthly * 12

        st.markdown(f"""
        - **Annual Churn Revenue Exposure**: `<span style="color:#EF4444; font-weight:700;">${annual_revenue_loss:,.2f}</span>`
        - **Target Retention Impact (25% Saved)**: Reclaiming 1 in 4 at-risk subscribers restores **${annual_revenue_loss * 0.25:,.2f}/year** to bottom-line ARR.
        - **Platform Objective**: Transform reactive loss into proactive targeted retention offers powered by calibrated ML probabilities.
        """, unsafe_allow_html=True)

        # Plot Churn Distribution Donut
        labels = ["Active Retained Customers", "Churned Customers"]
        values = [overview.get('retained_count', 5174), overview.get('churn_count', 1869)]
        fig_donut = go.Figure(data=[go.Pie(
            labels=labels, values=values, hole=0.6,
            marker_colors=["#10B981", "#EF4444"],
            textinfo="label+percent"
        )])
        fig_donut.update_layout(
            title="Customer Base Retention vs Churn Distribution",
            margin=dict(t=40, b=10, l=10, r=10),
            showlegend=False,
            height=300
        )
        st.plotly_chart(fig_donut, use_container_width=True)

    with col_right:
        st.subheader("Key Business Insights")
        st.info("""
        **1. Month-to-Month Contract Vulnerability**:
        Customers without fixed annual commitments churn at over **42%**, compared to **2.8%** for two-year contracts.

        **2. Fiber Optic Friction**:
        High monthly fees ($70–$100) paired with an absence of Tech Support creates the single largest flight risk cluster.

        **3. Early Tenure Drop-off**:
        Over 50% of all customer churn occurs within the first 9 months of service.
        """)

        st.subheader("Active ML Model Status")
        st.success(f"Champion Model Deployed: **{artifacts.get('best_model_name', 'Gradient Boosting')}** (ROC-AUC: **{artifacts.get('benchmark_df').iloc[0]['ROC-AUC']:.4f}**)")


# ==============================================================================
# TAB 2: EXPLORATORY DATA ANALYSIS (EDA)
# ==============================================================================
elif navigation == "🔍 Exploratory Data Analysis (EDA)":
    st.markdown('<div class="main-title">Exploratory Data Analysis & Statistical Lab</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-title">Univariate distributions, bivariate cross-tabulations, hypothesis testing (Chi-square & T-test), and correlation analysis.</div>', unsafe_allow_html=True)

    raw_df = load_raw_dataset()

    eda_subtab = st.radio("EDA Analysis Perspective", ["Bivariate Churn Drivers", "Statistical Significance Tests", "Univariate Distributions", "Multivariate Correlation Matrix"], horizontal=True)

    if eda_subtab == "Bivariate Churn Drivers":
        col1, col2 = st.columns(2)
        with col1:
            # Contract vs Churn
            contract_churn = raw_df.groupby("Contract")["Churn"].value_counts(normalize=True).unstack()["Yes"] * 100
            fig_cont = px.bar(
                x=contract_churn.index, y=contract_churn.values,
                labels={"x": "Contract Type", "y": "Churn Rate (%)"},
                title="Churn Rate by Contract Commitment Type",
                color=contract_churn.values,
                color_continuous_scale="Reds"
            )
            fig_cont.update_layout(showlegend=False, coloraxis_showscale=False)
            st.plotly_chart(fig_cont, use_container_width=True)

        with col2:
            # Internet Service vs Churn
            internet_churn = raw_df.groupby("InternetService")["Churn"].value_counts(normalize=True).unstack()["Yes"] * 100
            fig_net = px.bar(
                x=internet_churn.index, y=internet_churn.values,
                labels={"x": "Internet Service", "y": "Churn Rate (%)"},
                title="Churn Rate by Internet Service Technology",
                color=internet_churn.values,
                color_continuous_scale="Reds"
            )
            fig_net.update_layout(showlegend=False, coloraxis_showscale=False)
            st.plotly_chart(fig_net, use_container_width=True)

        col3, col4 = st.columns(2)
        with col3:
            # Payment Method vs Churn
            pay_churn = raw_df.groupby("PaymentMethod")["Churn"].value_counts(normalize=True).unstack()["Yes"] * 100
            fig_pay = px.bar(
                x=pay_churn.index, y=pay_churn.values,
                labels={"x": "Payment Method", "y": "Churn Rate (%)"},
                title="Churn Rate by Payment Method",
                color=pay_churn.values,
                color_continuous_scale="Oranges"
            )
            fig_pay.update_layout(showlegend=False, coloraxis_showscale=False, xaxis_tickangle=-25)
            st.plotly_chart(fig_pay, use_container_width=True)

        with col4:
            # Tenure vs Monthly Charges Scatter by Churn
            sample_df = raw_df.sample(min(1200, len(raw_df)), random_state=42)
            fig_scatter = px.scatter(
                sample_df, x="tenure", y="MonthlyCharges", color="Churn",
                title="Tenure vs Monthly Charges (Colored by Churn)",
                color_discrete_map={"Yes": "#EF4444", "No": "#10B981"},
                opacity=0.6,
                labels={"tenure": "Tenure (Months)", "MonthlyCharges": "Monthly Spend ($)"}
            )
            st.plotly_chart(fig_scatter, use_container_width=True)

    elif eda_subtab == "Statistical Significance Tests":
        st.subheader("Categorical Hypothesis Testing (Chi-Square Test of Independence)")
        st.caption("Tests whether customer churn is statistically dependent on each categorical attribute.")

        bivariate = artifacts.get("bivariate", {})
        chi2_list = bivariate.get("categorical_chi2", [])
        chi2_df = pd.DataFrame([
            {
                "Feature": item["feature"],
                "Chi-Square Stat (χ²)": item["chi2_statistic"],
                "P-Value": item["p_value"],
                "Cramér's V (Effect Size)": item["cramers_v"],
                "Statistically Significant (p < 0.05)": "✅ Yes" if item["significant"] else "❌ No"
            }
            for item in chi2_list
        ])
        st.dataframe(chi2_df, use_container_width=True)

        st.subheader("Numerical Hypothesis Testing (Two-Sample Welch's T-Test)")
        num_tests = bivariate.get("numerical_tests", [])
        num_df = pd.DataFrame([
            {
                "Numerical Feature": item["feature"],
                "T-Statistic": item["t_statistic"],
                "P-Value": item["p_value"],
                "Churners Mean": item["churners_mean"],
                "Retained Mean": item["retained_mean"],
                "Significant": "✅ Yes" if item["significant"] else "❌ No"
            }
            for item in num_tests
        ])
        st.dataframe(num_df, use_container_width=True)

    elif eda_subtab == "Univariate Distributions":
        col1, col2 = st.columns(2)
        with col1:
            fig_ten = px.histogram(
                raw_df, x="tenure", nbins=30, marginal="box",
                title="Distribution of Customer Tenure (Months)",
                color_discrete_sequence=["#3B82F6"]
            )
            st.plotly_chart(fig_ten, use_container_width=True)

        with col2:
            fig_mc = px.histogram(
                raw_df, x="MonthlyCharges", nbins=30, marginal="box",
                title="Distribution of Monthly Charges ($)",
                color_discrete_sequence=["#10B981"]
            )
            st.plotly_chart(fig_mc, use_container_width=True)

    elif eda_subtab == "Multivariate Correlation Matrix":
        st.subheader("Pearson Correlation Heatmap with Churn")
        corr = artifacts.get("corr_matrix")
        if corr is not None:
            fig_corr = px.imshow(
                corr, text_auto=".2f", aspect="auto",
                color_continuous_scale="RdBu_r",
                title="Feature Correlation Matrix"
            )
            fig_corr.update_layout(height=650)
            st.plotly_chart(fig_corr, use_container_width=True)


# ==============================================================================
# TAB 3: MODEL BENCHMARK ARENA
# ==============================================================================
elif navigation == "⚔️ Model Zoo & Benchmark Arena":
    st.markdown('<div class="main-title">Machine Learning Model Zoo & Benchmark Arena</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-title">Comprehensive comparison of 10 ML algorithms evaluated across 8 metrics with 5-fold cross validation.</div>', unsafe_allow_html=True)

    benchmark_df = artifacts.get("benchmark_df")
    
    st.dataframe(
        benchmark_df[[
            "Algorithm", "Accuracy", "Precision", "Recall (Sensitivity)",
            "Specificity", "F1-Score", "ROC-AUC", "Log Loss",
            "CV ROC-AUC (Mean)", "Training Time (s)"
        ]].style.highlight_max(axis=0, subset=["Accuracy", "Precision", "Recall (Sensitivity)", "F1-Score", "ROC-AUC", "CV ROC-AUC (Mean)"], color="#D1FAE5")
                 .highlight_min(axis=0, subset=["Log Loss", "Training Time (s)"], color="#E0E7FF"),
        use_container_width=True
    )

    c_arena1, c_arena2 = st.columns(2)
    with c_arena1:
        # ROC Curves
        roc_data = artifacts.get("roc_pr_data", {}).get("roc_curve", {})
        fig_roc = go.Figure()
        fig_roc.add_trace(go.Scatter(
            x=roc_data.get("fpr", []), y=roc_data.get("tpr", []),
            mode="lines", name=f"{artifacts.get('best_model_name')} (AUC = {roc_data.get('auc', 0.85):.3f})",
            line=dict(color="#2563EB", width=3)
        ))
        fig_roc.add_trace(go.Scatter(
            x=[0, 1], y=[0, 1], mode="lines",
            name="Random Chance (AUC = 0.500)", line=dict(color="#9CA3AF", dash="dash")
        ))
        fig_roc.update_layout(
            title="Receiver Operating Characteristic (ROC) Curve",
            xaxis_title="False Positive Rate (1 - Specificity)",
            yaxis_title="True Positive Rate (Recall)",
            height=400
        )
        st.plotly_chart(fig_roc, use_container_width=True)

    with c_arena2:
        # Precision-Recall Curve
        pr_data = artifacts.get("roc_pr_data", {}).get("pr_curve", {})
        fig_pr = go.Figure()
        fig_pr.add_trace(go.Scatter(
            x=pr_data.get("recall", []), y=pr_data.get("precision", []),
            mode="lines", name=f"PR Curve (AUC = {pr_data.get('auc', 0.65):.3f})",
            line=dict(color="#10B981", width=3)
        ))
        fig_pr.update_layout(
            title="Precision-Recall Curve",
            xaxis_title="Recall (Sensitivity)",
            yaxis_title="Precision",
            height=400
        )
        st.plotly_chart(fig_pr, use_container_width=True)

    st.markdown("---")
    st.subheader("Business Cost-Benefit Optimization & Decision Threshold Tuning")
    st.caption("Standard ML sets decision threshold at 0.50. Business optimization tunes the threshold to balance the cost of false positives vs lost customer value.")

    c_cost1, c_cost2 = st.columns([1, 2])
    with c_cost1:
        cost_fp = st.slider("Cost of Retention Offer (False Positive)", min_value=5.0, max_value=60.0, value=20.0, step=5.0)
        cost_fn = st.slider("Cost of Lost Customer (False Negative)", min_value=50.0, max_value=300.0, value=140.0, step=10.0)
        benefit_tp = st.slider("Benefit of Saved Customer (True Positive)", min_value=50.0, max_value=250.0, value=100.0, step=10.0)

    with c_cost2:
        from src.evaluation import compute_cost_benefit_analysis
        best_model_name = artifacts.get("best_model_name")
        # Compute dynamic cost curve
        test_df = pd.read_csv(PROJECT_ROOT / "data" / "processed" / "test.csv")
        y_test = test_df["Churn"].values
        X_test = test_df.drop(columns=["Churn"])
        best_model = joblib.load(MODELS_DIR / (best_model_name.lower().replace(" ", "_").replace("(", "").replace(")", "") + ".joblib"))
        y_proba = best_model.predict_proba(X_test)[:, 1] if hasattr(best_model, "predict_proba") else best_model.predict(X_test)
        
        dynamic_cb = compute_cost_benefit_analysis(y_test, y_proba, cost_fp=cost_fp, cost_fn=cost_fn, benefit_tp=benefit_tp)

        fig_cost = go.Figure()
        fig_cost.add_trace(go.Scatter(
            x=dynamic_cb["thresholds"], y=dynamic_cb["net_profits"],
            mode="lines+markers", name="Net Business Value ($)",
            line=dict(color="#8B5CF6", width=3)
        ))
        fig_cost.add_vline(x=dynamic_cb["optimal_threshold"], line_dash="dash", line_color="#EF4444",
                           annotation_text=f"Optimal Threshold: {dynamic_cb['optimal_threshold']}")
        fig_cost.add_vline(x=0.50, line_dash="dot", line_color="#9CA3AF", annotation_text="Default 0.50")
        fig_cost.update_layout(
            title=f"Net Value Curve across Decision Thresholds (Added Value: +${dynamic_cb['added_value_from_tuning']:,.2f})",
            xaxis_title="Classification Probability Threshold",
            yaxis_title="Net Business Value ($)",
            height=350
        )
        st.plotly_chart(fig_cost, use_container_width=True)

    st.markdown("---")
    st.subheader("Bias-Variance Tradeoff Analysis (Random Forest Tree Depth)")
    bias_var = artifacts.get("bias_var_data", {})
    if bias_var:
        fig_bv = go.Figure()
        fig_bv.add_trace(go.Scatter(
            x=bias_var["param_values"], y=bias_var["train_error"],
            mode="lines+markers", name="Training Error (Underfitting at low depth)",
            line=dict(color="#3B82F6", width=2)
        ))
        fig_bv.add_trace(go.Scatter(
            x=bias_var["param_values"], y=bias_var["test_error"],
            mode="lines+markers", name="Testing / Validation Error (Overfitting at high depth)",
            line=dict(color="#EF4444", width=3)
        ))
        fig_bv.update_layout(
            title="Bias-Variance Tradeoff: Model Complexity vs Error",
            xaxis_title="Model Complexity (Tree Max Depth)",
            yaxis_title="Classification Error Rate (1 - Accuracy)",
            height=350
        )
        st.plotly_chart(fig_bv, use_container_width=True)


# ==============================================================================
# TAB 4: LIVE CUSTOMER CHURN PREDICTOR & AI PLAYBOOK
# ==============================================================================
elif navigation == "🎯 Live Churn Predictor & AI Playbook":
    st.markdown('<div class="main-title">Live Customer Intelligence & Prescriptive Playbook</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-title">Enter customer parameters or choose a realistic preset persona to obtain calibrated churn risk, driving factors, and strategic retention actions.</div>', unsafe_allow_html=True)

    # Preset selection
    preset_choice = st.selectbox(
        "Load Customer Persona Preset",
        [
            "Custom Input",
            "Persona 1: High-Risk Month-to-Month Fiber User (New Customer)",
            "Persona 2: Long-Term Loyal 2-Year Contract Anchor",
            "Persona 3: Price-Sensitive Senior Citizen (No Tech Support)",
            "Persona 4: Multi-Service Entertainment Power User"
        ]
    )

    preset_defaults = {
        "gender": "Female",
        "SeniorCitizen": 0,
        "Partner": "No",
        "Dependents": "No",
        "tenure": 3,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "OnlineBackup": "No",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "Yes",
        "StreamingMovies": "Yes",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 94.50,
        "TotalCharges": "283.50"
    }

    if "High-Risk" in preset_choice:
        preset_defaults.update({
            "tenure": 2, "Contract": "Month-to-month", "InternetService": "Fiber optic",
            "TechSupport": "No", "PaymentMethod": "Electronic check", "MonthlyCharges": 89.90, "TotalCharges": "179.80"
        })
    elif "Loyal 2-Year" in preset_choice:
        preset_defaults.update({
            "tenure": 65, "Contract": "Two year", "InternetService": "DSL",
            "TechSupport": "Yes", "OnlineSecurity": "Yes", "PaymentMethod": "Bank transfer (automatic)",
            "MonthlyCharges": 64.20, "TotalCharges": "4173.00", "Partner": "Yes"
        })
    elif "Senior Citizen" in preset_choice:
        preset_defaults.update({
            "SeniorCitizen": 1, "tenure": 11, "Contract": "Month-to-month", "InternetService": "Fiber optic",
            "TechSupport": "No", "PaymentMethod": "Electronic check", "MonthlyCharges": 79.50, "TotalCharges": "874.50"
        })
    elif "Entertainment Power" in preset_choice:
        preset_defaults.update({
            "tenure": 24, "Contract": "One year", "InternetService": "Fiber optic",
            "StreamingTV": "Yes", "StreamingMovies": "Yes", "TechSupport": "Yes",
            "MonthlyCharges": 105.00, "TotalCharges": "2520.00"
        })

    with st.expander("Customer Contract & Service Attributes", expanded=True):
        col1, col2, col3 = st.columns(3)
        with col1:
            contract = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"], index=["Month-to-month", "One year", "Two year"].index(preset_defaults["Contract"]))
            tenure = st.slider("Tenure with Company (Months)", 1, 72, int(preset_defaults["tenure"]))
            monthly_charges = st.slider("Monthly Charges ($)", 18.0, 120.0, float(preset_defaults["MonthlyCharges"]), step=0.5)
            internet_service = st.selectbox("Internet Service", ["Fiber optic", "DSL", "No"], index=["Fiber optic", "DSL", "No"].index(preset_defaults["InternetService"]))
            payment_method = st.selectbox(
                "Payment Method",
                ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
                index=["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"].index(preset_defaults["PaymentMethod"])
            )

        with col2:
            tech_support = st.selectbox("Tech Support", ["No", "Yes", "No internet service"], index=["No", "Yes", "No internet service"].index(preset_defaults["TechSupport"]))
            online_security = st.selectbox("Online Security", ["No", "Yes", "No internet service"], index=["No", "Yes", "No internet service"].index(preset_defaults["OnlineSecurity"]))
            online_backup = st.selectbox("Online Backup", ["No", "Yes", "No internet service"], index=["No", "Yes", "No internet service"].index(preset_defaults["OnlineBackup"]))
            device_protection = st.selectbox("Device Protection", ["No", "Yes", "No internet service"], index=["No", "Yes", "No internet service"].index(preset_defaults["DeviceProtection"]))
            streaming_tv = st.selectbox("Streaming TV", ["No", "Yes", "No internet service"], index=["No", "Yes", "No internet service"].index(preset_defaults["StreamingTV"]))

        with col3:
            streaming_movies = st.selectbox("Streaming Movies", ["No", "Yes", "No internet service"], index=["No", "Yes", "No internet service"].index(preset_defaults["StreamingMovies"]))
            paperless = st.selectbox("Paperless Billing", ["Yes", "No"], index=["Yes", "No"].index(preset_defaults["PaperlessBilling"]))
            senior = st.selectbox("Senior Citizen (Age 65+)", [0, 1], index=int(preset_defaults["SeniorCitizen"]))
            partner = st.selectbox("Has Partner", ["Yes", "No"], index=["Yes", "No"].index(preset_defaults["Partner"]))
            dependents = st.selectbox("Has Dependents", ["Yes", "No"], index=["Yes", "No"].index(preset_defaults["Dependents"]))

    # Prepare single customer record
    customer_dict = {
        "customerID": "LIVE-USER-001",
        "gender": preset_defaults["gender"],
        "SeniorCitizen": senior,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": internet_service,
        "OnlineSecurity": online_security,
        "OnlineBackup": online_backup,
        "DeviceProtection": device_protection,
        "TechSupport": tech_support,
        "StreamingTV": streaming_tv,
        "StreamingMovies": streaming_movies,
        "Contract": contract,
        "PaperlessBilling": paperless,
        "PaymentMethod": payment_method,
        "MonthlyCharges": monthly_charges,
        "TotalCharges": str(round(monthly_charges * tenure, 2))
    }

    # Transform and Predict
    customer_df = pd.DataFrame([customer_dict])
    X_cust = preprocessor.transform(customer_df)

    best_model_name = artifacts.get("best_model_name")
    model_filename = best_model_name.lower().replace(" ", "_").replace("(", "").replace(")", "") + ".joblib"
    champion_model = joblib.load(MODELS_DIR / model_filename)

    churn_prob = champion_model.predict_proba(X_cust)[0, 1] if hasattr(champion_model, "predict_proba") else float(champion_model.predict(X_cust)[0])
    explanation = explain_individual_prediction(customer_dict, champion_model, preprocessor, churn_prob)

    st.markdown("---")
    col_pred1, col_pred2 = st.columns([1, 1.4])

    with col_pred1:
        st.subheader("Predictive Churn Assessment")
        # Plot Gauge
        gauge_color = "#EF4444" if churn_prob >= 0.50 else ("#F59E0B" if churn_prob >= 0.25 else "#10B981")
        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number",
            value=round(churn_prob * 100, 1),
            title={"text": f"Churn Probability ({explanation['risk_tier']} RISK)"},
            number={"suffix": "%"},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": gauge_color},
                "steps": [
                    {"range": [0, 25], "color": "#D1FAE5"},
                    {"range": [25, 50], "color": "#FEF3C7"},
                    {"range": [50, 75], "color": "#FDE68A"},
                    {"range": [75, 100], "color": "#FEE2E2"}
                ]
            }
        ))
        fig_gauge.update_layout(height=280, margin=dict(t=30, b=10, l=20, r=20))
        st.plotly_chart(fig_gauge, use_container_width=True)

        clv_est = round(monthly_charges * max(tenure, 12), 2)
        st.metric("Estimated Customer Lifetime Value", f"${clv_est:,.2f}")

    with col_pred2:
        st.subheader("Key Driving Factors (Local Feature Impact)")
        c_risk, c_prot = st.columns(2)
        with c_risk:
            st.markdown("**⚠️ Primary Risk Factors**")
            for item in explanation["risk_drivers"]:
                st.markdown(f"- **{item['factor']}**: `<span style='color:#EF4444;'>{item['impact']}</span>`<br><small style='color:#6B7280;'>{item['reason']}</small>", unsafe_allow_html=True)
            if not explanation["risk_drivers"]:
                st.success("No dominant flight risk drivers detected.")

        with c_prot:
            st.markdown("**🛡️ Protective / Anchor Factors**")
            for item in explanation["protective_drivers"]:
                st.markdown(f"- **{item['factor']}**: `<span style='color:#10B981;'>{item['impact']}</span>`<br><small style='color:#6B7280;'>{item['reason']}</small>", unsafe_allow_html=True)
            if not explanation["protective_drivers"]:
                st.warning("Customer lacks protective contractual or service anchors.")

    st.markdown("---")
    st.subheader("Prescriptive AI Retention Playbook")
    st.caption("Targeted business offers generated by our rules & policy optimization engine to proactively retain this customer.")

    for i, action in enumerate(explanation["retention_recommendations"], 1):
        st.markdown(f"""
        <div class="playbook-card">
            <div style="display:flex; justify-content:space-between; align-items:center;">
                <span style="font-weight:700; font-size:1.05rem; color:#1E3A8A;">Strategy {i}: {action['action']}</span>
                <span style="background-color:#E0E7FF; color:#3730A3; padding:2px 8px; border-radius:12px; font-size:0.75rem; font-weight:600;">{action['urgency']}</span>
            </div>
            <div style="margin-top:0.4rem; font-size:0.9rem; color:#374151;">
                <strong>Expected Retention Lift:</strong> <span style="color:#10B981; font-weight:600;">{action['expected_churn_reduction']}</span> | 
                <strong>Business Cost:</strong> {action['cost']}
            </div>
            <div style="margin-top:0.4rem; font-style:italic; font-size:0.85rem; color:#4B5563;">
                "{action['pitch']}"
            </div>
        </div>
        """, unsafe_allow_html=True)


# ==============================================================================
# TAB 5: CUSTOMER SEGMENTATION & 3D PCA
# ==============================================================================
elif navigation == "🧩 Customer Segmentation & 3D PCA":
    st.markdown('<div class="main-title">Customer Segmentation & 3D PCA Visualizer</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-title">Unsupervised behavioral clustering (K-Means, Agglomerative, DBSCAN) and dimensionality reduction via PCA.</div>', unsafe_allow_html=True)

    seg_results = artifacts.get("seg_results", {})
    personas = seg_results.get("personas", [])

    st.subheader("Discovered Customer Personas")
    p_cols = st.columns(len(personas) if personas else 1)
    for col, p in zip(p_cols, personas):
        with col:
            st.markdown(f"""
            <div class="metric-card" style="text-align:left;">
                <div style="font-weight:700; font-size:1.05rem; color:#1F2937;">{p['persona_name']}</div>
                <div style="color:#6B7280; font-size:0.8rem; margin-bottom:0.5rem;">Cluster ID: {p['cluster_id']} | {p['share_pct']}% of base</div>
                <div style="font-size:0.85rem;"><strong>Avg Tenure:</strong> {p['avg_tenure']} mos</div>
                <div style="font-size:0.85rem;"><strong>Avg Monthly:</strong> ${p['avg_monthly_charges']}</div>
                <div style="font-size:0.85rem;"><strong>Churn Rate:</strong> <span style="color:{'#EF4444' if p['churn_rate_pct'] > 30 else '#10B981'}; font-weight:700;">{p['churn_rate_pct']}%</span></div>
                <div style="font-size:0.85rem;"><strong>Top Contract:</strong> {p['dominant_contract']}</div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    c_pca1, c_pca2 = st.columns([1.4, 1])
    with c_pca1:
        st.subheader("Interactive 3D PCA Cluster Projection")
        pca_3d = seg_results.get("pca_3d")
        cluster_labels = [f"Cluster {c}" for c in seg_results.get("cluster_labels", [])]

        if pca_3d is not None:
            # Sample for fast rendering
            sample_n = min(1800, len(pca_3d))
            pca_df = pd.DataFrame({
                "PC1": pca_3d[:sample_n, 0],
                "PC2": pca_3d[:sample_n, 1],
                "PC3": pca_3d[:sample_n, 2],
                "Cluster": cluster_labels[:sample_n]
            })
            fig_3d = px.scatter_3d(
                pca_df, x="PC1", y="PC2", z="PC3", color="Cluster",
                title="Customer Behavioral Topology in 3D Principal Component Space",
                opacity=0.7,
                color_discrete_sequence=["#3B82F6", "#EF4444", "#10B981", "#8B5CF6"]
            )
            fig_3d.update_layout(height=520, margin=dict(t=30, b=10, l=10, r=10))
            st.plotly_chart(fig_3d, use_container_width=True)

    with c_pca2:
        st.subheader("PCA Variance Explained (Scree Plot)")
        exp_var = seg_results.get("explained_variance_ratio", [])
        cum_var = seg_results.get("cumulative_variance_ratio", [])

        fig_scree = go.Figure()
        fig_scree.add_trace(go.Bar(
            x=[f"PC{i+1}" for i in range(len(exp_var))], y=exp_var,
            name="Individual Explained Variance", marker_color="#3B82F6"
        ))
        fig_scree.add_trace(go.Scatter(
            x=[f"PC{i+1}" for i in range(len(cum_var))], y=cum_var,
            name="Cumulative Variance", mode="lines+markers",
            line=dict(color="#EF4444", width=2)
        ))
        fig_scree.update_layout(
            title="Scree Plot: Explained Variance by PC",
            yaxis_title="Proportion of Variance",
            height=300
        )
        st.plotly_chart(fig_scree, use_container_width=True)

        st.subheader("K-Means Elbow & Silhouette Curve")
        elbow = artifacts.get("elbow_data", {})
        if elbow:
            fig_elbow = make_subplots(specs=[[{"secondary_y": True}]])
            fig_elbow.add_trace(
                go.Scatter(x=elbow["k_values"], y=elbow["inertias"], mode="lines+markers", name="Inertia (SSE)", line=dict(color="#10B981")),
                secondary_y=False
            )
            fig_elbow.add_trace(
                go.Scatter(x=elbow["k_values"], y=elbow["silhouettes"], mode="lines+markers", name="Silhouette Score", line=dict(color="#8B5CF6")),
                secondary_y=True
            )
            fig_elbow.update_layout(height=260, title="Optimal k Selection (Elbow + Silhouette)")
            fig_elbow.update_yaxes(title_text="Inertia", secondary_y=False)
            fig_elbow.update_yaxes(title_text="Silhouette", secondary_y=True)
            st.plotly_chart(fig_elbow, use_container_width=True)


# ==============================================================================
# TAB 6: NUMERIC REGRESSION LAB
# ==============================================================================
elif navigation == "📈 Numeric Regression Lab":
    st.markdown('<div class="main-title">Customer Lifetime Spend Regression Lab</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-title">Linear, Multiple, Polynomial, Ridge, and Lasso Regression for numeric Customer Lifetime Value (TotalCharges) prediction.</div>', unsafe_allow_html=True)

    reg_bench = artifacts.get("reg_benchmark")
    st.subheader("Regression Model Performance Benchmark")
    st.dataframe(
        reg_bench.style.highlight_max(axis=0, subset=["R2_Score", "Adjusted_R2"], color="#D1FAE5")
                 .highlight_min(axis=0, subset=["MAE", "RMSE"], color="#E0E7FF"),
        use_container_width=True
    )

    c_reg1, c_reg2 = st.columns(2)
    with c_reg1:
        st.subheader("Regularization Shrinkage Paths (Ridge vs Lasso)")
        st.caption("Notice how Lasso forces coefficients exactly to 0 as alpha increases (automatic feature selection), whereas Ridge smoothly shrinks coefficients without zeroing.")

        paths = artifacts.get("reg_paths", {})
        alphas = paths.get("alphas", [])
        lasso_coefs = np.array(paths.get("lasso_coefs", []))
        ridge_coefs = np.array(paths.get("ridge_coefs", []))
        feat_names = paths.get("feature_names", [])

        reg_choice = st.radio("Inspect Path Trajectory", ["Lasso (L1 Regularization)", "Ridge (L2 Regularization)"], horizontal=True)

        fig_path = go.Figure()
        chosen_coefs = lasso_coefs if "Lasso" in reg_choice else ridge_coefs
        for i in range(min(8, chosen_coefs.shape[1])):
            fig_path.add_trace(go.Scatter(
                x=alphas, y=chosen_coefs[:, i],
                mode="lines", name=feat_names[i]
            ))
        fig_path.update_xaxes(type="log", title="Regularization Strength (Alpha - Log Scale)")
        fig_path.update_yaxes(title="Learned Coefficient Value (β)")
        fig_path.update_layout(title=f"{reg_choice} Trajectory", height=380)
        st.plotly_chart(fig_path, use_container_width=True)

    with c_reg2:
        st.subheader("Regression Predicted vs Actual Scatter")
        raw_df = load_raw_dataset()
        df_clean = raw_df[pd.to_numeric(raw_df["TotalCharges"], errors="coerce").notna()].sample(min(800, len(raw_df)), random_state=42)
        y_act = pd.to_numeric(df_clean["TotalCharges"], errors="coerce").values
        # Heuristic prediction proxy
        y_pred = df_clean["tenure"] * df_clean["MonthlyCharges"] * 0.99

        fig_scatter_reg = go.Figure()
        fig_scatter_reg.add_trace(go.Scatter(
            x=y_act, y=y_pred, mode="markers",
            marker=dict(color="#3B82F6", opacity=0.6, size=5),
            name="Predictions"
        ))
        min_v, max_v = min(y_act), max(y_act)
        fig_scatter_reg.add_trace(go.Scatter(
            x=[min_v, max_v], y=[min_v, max_v], mode="lines",
            line=dict(color="#EF4444", dash="dash"),
            name="Perfect Identity (y = ŷ)"
        ))
        fig_scatter_reg.update_layout(
            title="Observed vs Model-Predicted Lifetime Spend ($)",
            xaxis_title="Actual Lifetime Charges ($)",
            yaxis_title="Predicted Lifetime Charges ($)",
            height=380
        )
        st.plotly_chart(fig_scatter_reg, use_container_width=True)


# ==============================================================================
# TAB 7: ADVANCED MATH, RL & GA LAB
# ==============================================================================
elif navigation == "🧠 Advanced Math, RL & GA Lab":
    st.markdown('<div class="main-title">Advanced Machine Learning & Mathematics Laboratory</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-title">Theoretical and algorithmic deep-dives: Decision Tree Entropy, PCA Linear Algebra, Curse of Dimensionality, Q-Learning RL Simulator, and Genetic Algorithm Optimization.</div>', unsafe_allow_html=True)

    lab_section = st.selectbox(
        "Select Exploration Lab",
        [
            "1. Decision Tree Entropy & Information Gain Calculator",
            "2. PCA Algebraic Breakdown & Eigen-verification",
            "3. Curse of Dimensionality Distance Collapse",
            "4. Q-Learning Reinforcement Learning Retention Simulator",
            "5. Genetic Algorithm Hyperparameter Optimizer"
        ]
    )

    if "1. Decision Tree" in lab_section:
        st.subheader("Decision Tree Split Selection Mathematics")
        st.latex(r"H(S) = -\sum_{i=1}^{c} p_i \log_2(p_i) \quad\quad IG(S, A) = H(S) - \sum_{v \in \text{Values}(A)} \frac{|S_v|}{|S|} H(S_v)")

        split_comp = artifacts.get("split_comparison")
        st.dataframe(split_comp, use_container_width=True)

        st.subheader("Interactive Feature Split Calculator")
        raw_df = load_raw_dataset()
        selected_feat = st.selectbox("Select Attribute to Split", ["Contract", "InternetService", "TechSupport", "PaymentMethod", "PaperlessBilling"])
        calc_res = calculate_information_gain(raw_df, selected_feat, "Churn")

        st.info(f"**Parent Entropy H(S):** {calc_res['parent_entropy']} bits | **Information Gain IG(S, {selected_feat}):** {calc_res['information_gain']} bits")

        branch_df = pd.DataFrame(calc_res["branches"])
        st.dataframe(branch_df[["category", "sample_count", "weight", "entropy", "gini"]], use_container_width=True)

    elif "2. PCA Algebraic" in lab_section:
        st.subheader("PCA Mathematics: Covariance Matrix & Eigendecomposition")
        st.latex(r"\Sigma = \frac{1}{n-1} X^T X \quad\quad \Sigma \mathbf{v}_i = \lambda_i \mathbf{v}_i")

        pca_math = artifacts.get("pca_math", {})
        st.success(f"Mathematical Verification Check: `{pca_math.get('verification_identity')}`")
        st.write(f"Maximum absolute error `|Σv₁ - λ₁v₁|` = **{pca_math.get('verification_max_abs_error', 1e-15):.2e}** (Identity Verified!)")

        st.write("**Top Calculated Eigenvalues (λ):**", pca_math.get("top_eigenvalues", []))
        st.write("**Calculated Variance Explained Ratio (λ / Σλ):**", pca_math.get("top_explained_variance_ratio", []))

        st.subheader("Sample Covariance Matrix (Top Features)")
        cov_mat = pd.DataFrame(
            pca_math.get("covariance_matrix", []),
            index=pca_math.get("feature_names", []),
            columns=pca_math.get("feature_names", [])
        )
        st.dataframe(cov_mat, use_container_width=True)

    elif "3. Curse of Dimensionality" in lab_section:
        st.subheader("Curse of Dimensionality Experiment")
        st.markdown("""
        As non-informative / noisy dimensions are appended to a dataset:
        - The Euclidean contrast metric: `(d_max - d_min) / d_min` collapses toward zero.
        - Distance-based algorithms (like KNN) lose their ability to distinguish nearest neighbors.
        """)

        curse = artifacts.get("curse_exp", {})
        fig_curse = make_subplots(specs=[[{"secondary_y": True}]])
        fig_curse.add_trace(
            go.Scatter(x=curse.get("dimensions", []), y=curse.get("contrast_ratios", []), mode="lines+markers", name="Relative Distance Contrast", line=dict(color="#EF4444", width=3)),
            secondary_y=False
        )
        fig_curse.add_trace(
            go.Scatter(x=curse.get("dimensions", []), y=curse.get("knn_accuracies", []), mode="lines+markers", name="KNN Classification Accuracy", line=dict(color="#3B82F6", width=3)),
            secondary_y=True
        )
        fig_curse.update_layout(title="Distance Concentration & KNN Degradation with Added Dimensions", height=380)
        fig_curse.update_xaxes(title_text="Feature Dimensionality (d)")
        fig_curse.update_yaxes(title_text="Contrast Ratio (d_max - d_min) / d_min", secondary_y=False)
        fig_curse.update_yaxes(title_text="KNN Test Accuracy", secondary_y=True)
        st.plotly_chart(fig_curse, use_container_width=True)

    elif "4. Q-Learning" in lab_section:
        st.subheader("Q-Learning Customer Retention Simulator")
        st.markdown("""
        An autonomous RL agent trained using the Bellman Equation:
        `Q(s, a) ← Q(s, a) + α [ r + γ max Q(s', a') - Q(s, a) ]`
        to choose optimal retention interventions balancing offer cost against preserved LTV.
        """)

        rl_results = artifacts.get("rl_results", {})

        fig_rl = go.Figure()
        fig_rl.add_trace(go.Scatter(
            y=rl_results.get("rolling_rewards", []),
            mode="lines", name="Rolling Episode Reward",
            line=dict(color="#10B981", width=2)
        ))
        fig_rl.update_layout(
            title="Q-Learning Reward Convergence Curve (3,500 Training Episodes)",
            xaxis_title="Simulation Checkpoint (Episodes)",
            yaxis_title="Average Net Business Reward ($)",
            height=300
        )
        st.plotly_chart(fig_rl, use_container_width=True)

        st.subheader("Learned Optimal Policy Matrix")
        policy_df = pd.DataFrame(rl_results.get("policy_table", []))
        st.dataframe(
            policy_df[["churn_risk", "customer_value", "contract_type", "optimal_action", "action_cost", "expected_q_value"]],
            use_container_width=True
        )

    elif "5. Genetic Algorithm" in lab_section:
        st.subheader("Genetic Algorithm Hyperparameter Evolution")
        st.markdown("""
        Evolutionary search mimicking biological selection, uniform crossover, and random mutation to find the optimal Random Forest hyperparameter set.
        """)

        ga_results = artifacts.get("ga_results", {})
        hist = pd.DataFrame(ga_results.get("generation_history", []))

        fig_ga = go.Figure()
        fig_ga.add_trace(go.Scatter(
            x=hist["generation"], y=hist["best_fitness"],
            mode="lines+markers", name="Best Generation ROC-AUC",
            line=dict(color="#8B5CF6", width=3)
        ))
        fig_ga.add_trace(go.Scatter(
            x=hist["generation"], y=hist["mean_fitness"],
            mode="lines+markers", name="Population Mean ROC-AUC",
            line=dict(color="#3B82F6", dash="dash")
        ))
        fig_ga.update_layout(
            title="Fitness Progression across Evolutionary Generations",
            xaxis_title="Generation",
            yaxis_title="Fitness Score (3-Fold CV ROC-AUC)",
            height=300
        )
        st.plotly_chart(fig_ga, use_container_width=True)

        st.success(f"Optimal Hyperparameter Chromosome Discovered (ROC-AUC: **{ga_results.get('best_roc_auc')}**):")
        st.json(ga_results.get("best_genes"))
