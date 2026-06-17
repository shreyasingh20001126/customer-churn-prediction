# ============================================================
# PROJECT 2 — STREAMLIT CHURN PREDICTION APP
# Run: streamlit run app.py
# ============================================================

import streamlit as st
import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
import os

# ── PAGE CONFIG ──────────────────────────────────────────────
st.set_page_config(
    page_title="Customer Churn Predictor",
    page_icon="📉",
    layout="wide"
)

# ── CUSTOM CSS ────────────────────────────────────────────────
st.markdown("""
<style>
    .main { background-color: #0F1F3D; }
    .stApp { background-color: #0F1F3D; }
    .metric-card {
        background: #1A2840;
        border: 1px solid #243554;
        border-radius: 12px;
        padding: 20px;
        text-align: center;
    }
    .high-risk {
        background: #2D1A1A;
        border: 2px solid #EF4444;
        border-radius: 12px;
        padding: 20px;
        text-align: center;
    }
    .low-risk {
        background: #1A2D1A;
        border: 2px solid #10B981;
        border-radius: 12px;
        padding: 20px;
        text-align: center;
    }
</style>
""", unsafe_allow_html=True)

# ── LOAD MODEL ────────────────────────────────────────────────
@st.cache_resource
def load_model():
    if not os.path.exists('churn_model.pkl'):
        return None, None, None
    with open('churn_model.pkl', 'rb') as f:
        model = pickle.load(f)
    with open('scaler.pkl', 'rb') as f:
        scaler = pickle.load(f)
    with open('feature_columns.pkl', 'rb') as f:
        feature_cols = pickle.load(f)
    return model, scaler, feature_cols

model, scaler, feature_cols = load_model()

# ── HEADER ────────────────────────────────────────────────────
st.title("📉 Customer Churn Predictor")
st.markdown("**MSc Data Science Portfolio — Project 2** | Shreya Singh")
st.markdown("---")

if model is None:
    st.error("""
    ⚠️ Model files not found!
    
    Please run the Jupyter notebook first (all 15 cells) to generate:
    - churn_model.pkl
    - scaler.pkl  
    - feature_columns.pkl
    
    Then restart this Streamlit app.
    """)
    st.stop()

# ── SIDEBAR INPUTS ────────────────────────────────────────────
st.sidebar.header("Customer Details")
st.sidebar.markdown("Enter customer information to predict churn risk.")

def user_inputs():
    gender          = st.sidebar.selectbox("Gender", ["Male", "Female"])
    senior          = st.sidebar.selectbox("Senior Citizen", ["No", "Yes"])
    partner         = st.sidebar.selectbox("Has Partner", ["Yes", "No"])
    dependents      = st.sidebar.selectbox("Has Dependents", ["Yes", "No"])
    tenure          = st.sidebar.slider("Tenure (months)", 0, 72, 12)
    phone_service   = st.sidebar.selectbox("Phone Service", ["Yes", "No"])
    multiple_lines  = st.sidebar.selectbox("Multiple Lines", ["No", "Yes", "No phone service"])
    internet        = st.sidebar.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
    online_security = st.sidebar.selectbox("Online Security", ["Yes", "No", "No internet service"])
    online_backup   = st.sidebar.selectbox("Online Backup", ["Yes", "No", "No internet service"])
    device_prot     = st.sidebar.selectbox("Device Protection", ["Yes", "No", "No internet service"])
    tech_support    = st.sidebar.selectbox("Tech Support", ["Yes", "No", "No internet service"])
    streaming_tv    = st.sidebar.selectbox("Streaming TV", ["Yes", "No", "No internet service"])
    streaming_movies= st.sidebar.selectbox("Streaming Movies", ["Yes", "No", "No internet service"])
    contract        = st.sidebar.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
    paperless       = st.sidebar.selectbox("Paperless Billing", ["Yes", "No"])
    payment         = st.sidebar.selectbox("Payment Method", [
        "Electronic check", "Mailed check",
        "Bank transfer (automatic)", "Credit card (automatic)"
    ])
    monthly_charges = st.sidebar.slider("Monthly Charges (£)", 18.0, 120.0, 65.0)
    total_charges   = monthly_charges * tenure

    data = {
        'gender': 1 if gender == 'Male' else 0,
        'SeniorCitizen': 1 if senior == 'Yes' else 0,
        'Partner': 1 if partner == 'Yes' else 0,
        'Dependents': 1 if dependents == 'Yes' else 0,
        'tenure': tenure,
        'PhoneService': 1 if phone_service == 'Yes' else 0,
        'MultipleLines': ['No', 'No phone service', 'Yes'].index(multiple_lines),
        'InternetService': ['DSL', 'Fiber optic', 'No'].index(internet),
        'OnlineSecurity': ['No', 'No internet service', 'Yes'].index(online_security),
        'OnlineBackup': ['No', 'No internet service', 'Yes'].index(online_backup),
        'DeviceProtection': ['No', 'No internet service', 'Yes'].index(device_prot),
        'TechSupport': ['No', 'No internet service', 'Yes'].index(tech_support),
        'StreamingTV': ['No', 'No internet service', 'Yes'].index(streaming_tv),
        'StreamingMovies': ['No', 'No internet service', 'Yes'].index(streaming_movies),
        'Contract': ['Month-to-month', 'One year', 'Two year'].index(contract),
        'PaperlessBilling': 1 if paperless == 'Yes' else 0,
        'PaymentMethod': ['Bank transfer (automatic)', 'Credit card (automatic)',
                          'Electronic check', 'Mailed check'].index(payment),
        'MonthlyCharges': monthly_charges,
        'TotalCharges': total_charges,
    }
    return pd.DataFrame([data]), contract, tenure, monthly_charges

input_df, contract, tenure, monthly_charges = user_inputs()

# ── ALIGN FEATURES ───────────────────────────────────────────
for col in feature_cols:
    if col not in input_df.columns:
        input_df[col] = 0
input_df = input_df[feature_cols]

# ── PREDICT ──────────────────────────────────────────────────
try:
    input_scaled = scaler.transform(input_df)
    prob_churn   = model.predict_proba(input_scaled)[0][1]
    prediction   = model.predict(input_scaled)[0]
except:
    prob_churn = model.predict_proba(input_df)[0][1]
    prediction = model.predict(input_df)[0]

risk_pct = prob_churn * 100

# ── MAIN LAYOUT ───────────────────────────────────────────────
col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Churn Probability", f"{risk_pct:.1f}%")

with col2:
    risk_label = "🔴 HIGH RISK" if risk_pct > 50 else "🟡 MEDIUM RISK" if risk_pct > 30 else "🟢 LOW RISK"
    st.metric("Risk Level", risk_label)

with col3:
    revenue_at_risk = monthly_charges * 12
    st.metric("Annual Revenue at Risk", f"£{revenue_at_risk:,.0f}")

st.markdown("---")

# ── RISK GAUGE ────────────────────────────────────────────────
col_gauge, col_rec = st.columns([1, 1])

with col_gauge:
    st.subheader("Churn Risk Score")
    fig, ax = plt.subplots(figsize=(6, 3),
                           facecolor='#1A2840')
    ax.set_facecolor('#1A2840')

    # Background bar
    ax.barh(['Risk'], [100], color='#243554', edgecolor='none', height=0.4)
    # Risk bar
    bar_color = '#EF4444' if risk_pct > 50 else '#F59E0B' if risk_pct > 30 else '#10B981'
    ax.barh(['Risk'], [risk_pct], color=bar_color, edgecolor='none', height=0.4)
    ax.text(risk_pct + 1, 0, f'{risk_pct:.1f}%',
            va='center', fontsize=16,
            color='#E2EAF4', fontweight='bold')
    ax.set_xlim(0, 110)
    ax.set_xlabel('Churn Probability (%)', color='#8BA3BE')
    ax.tick_params(colors='#8BA3BE')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_color('#243554')
    ax.spines['bottom'].set_color('#243554')
    st.pyplot(fig)

with col_rec:
    st.subheader("Business Recommendations")
    if risk_pct > 50:
        st.error("⚠️ HIGH CHURN RISK — Immediate action needed")
        if contract == "Month-to-month":
            st.write("✅ Offer discounted 1-year contract upgrade")
        if tenure < 12:
            st.write("✅ Assign dedicated account manager")
        if monthly_charges > 70:
            st.write("✅ Review pricing — offer loyalty discount")
        st.write("✅ Priority call from retention team within 48hrs")
    elif risk_pct > 30:
        st.warning("🟡 MEDIUM RISK — Proactive retention recommended")
        st.write("✅ Send satisfaction survey")
        st.write("✅ Offer tech support upgrade")
        st.write("✅ Highlight contract upgrade benefits")
    else:
        st.success("🟢 LOW RISK — Customer appears satisfied")
        st.write("✅ Include in loyalty rewards programme")
        st.write("✅ Good candidate for upsell campaigns")
        st.write("✅ Request referral or review")

st.markdown("---")

# ── KEY INSIGHTS SECTION ─────────────────────────────────────
st.subheader("📊 What Drives Churn? — Model Insights")

col_a, col_b, col_c = st.columns(3)
with col_a:
    st.info("**📋 Contract Type**\nMonth-to-month customers churn at 3× the rate of two-year contract holders.")
with col_b:
    st.info("**⏰ Tenure**\nCustomers in their first 12 months are highest risk. Loyalty builds after 24 months.")
with col_c:
    st.info("**💰 Monthly Charges**\nCustomers paying over £70/month show significantly higher churn rates.")

st.markdown("---")
st.caption("MSc Data Science Portfolio Project 2 | Shreya Singh | Data: IBM Telco Customer Churn Dataset")
