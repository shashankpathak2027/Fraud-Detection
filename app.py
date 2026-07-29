import streamlit as st
import pandas as pd
import numpy as np
import pickle
import datetime
from xgboost import XGBClassifier

# Page Config
st.set_page_config(page_title="Fraud Detection System", page_icon="🛡️", layout="wide")

# Custom CSS
st.markdown("""
<style>
    .reportview-container {
        background: #f0f2f6;
    }
    .main {
        background: #ffffff;
        padding: 2rem;
        border-radius: 10px;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    }
    h1 {
        color: #1f2937;
    }
</style>
""", unsafe_allow_html=True)

# Load Model Artifacts
@st.cache_resource
def load_artifacts():
    try:
        with open('fraud_model.pkl', 'rb') as f:
            artifacts = pickle.load(f)
        return artifacts
    except FileNotFoundError:
        return None

artifacts = load_artifacts()

if artifacts is None:
    st.error("🚨 Model artifacts not found.")
    st.stop()

model = artifacts['model']
label_encoders = artifacts['label_encoders']
feature_cols = artifacts['features']

# Streamlit UI
st.title("🛡️ Advanced Fraud Detection System")
st.markdown("### Real-time Transaction Analysis using XGBoost")
st.info("Enter transaction details below. The system analyzes behavioral patterns like velocity and device changes.")

# Input Form
with st.form("fraud_form"):
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.subheader("Transaction Info")
        amount = st.number_input("Amount (₹)", min_value=0.0, value=2500.0, step=100.0)
        merchant_category = st.selectbox("Merchant Category", label_encoders['merchant_category'].classes_)
        merchant_risk = st.selectbox("Merchant Risk", label_encoders['merchant_risk'].classes_)
        payment_method = st.selectbox("Payment Method", label_encoders['payment_method'].classes_)

        st.markdown("**Merchant Context**")
        merchant_avg_input = st.number_input("Merchant's Avg Transaction (₹)", min_value=1.0, value=2000.0)

    with col2:
        st.subheader("User Context")
        user_avg_spend = st.selectbox("User Spending Profile", label_encoders['user_avg_spend'].classes_)
        avg_amt_input = st.number_input("User's Historical Avg Amount (₹)", min_value=1.0, value=2000.0)

        st.markdown("**Behavioral Flags**")
        velocity_1h = st.number_input("Transactions in last 1 hour", min_value=0, value=1)
        time_diff_hours = st.number_input("Hours since last transaction", min_value=0.0, value=24.0)
        
    with col3:
        st.subheader("Time & Device")
        st.markdown("**Time Details**")
        hour = st.slider("Hour of Day", 0, 23, 14)
        day_of_week = st.slider("Day of Week (0=Mon, 6=Sun)", 0, 6, 2)
        
        st.markdown("**Device & Location**")
        device_change = st.checkbox("New Device Detected?", value=False)
        location_change = st.checkbox("Location Mismatch?", value=False)
        device_user_count = st.number_input("Users seen on this device", min_value=1, value=1)


    submit_button = st.form_submit_button("🛡️ Analyze Transaction")

if submit_button:
    # 1. Feature Engineering (On the fly calculations)
    amount_vs_avg = amount / avg_amt_input
    amount_vs_merchant_avg = amount / merchant_avg_input
    
    # Time features
    hour_sin = np.sin(2 * np.pi * hour/24.0)
    hour_cos = np.cos(2 * np.pi * hour/24.0)
    is_late_night = 1 if 1 <= hour <= 4 else 0
    time_diff_log = np.log1p(time_diff_hours * 3600)  # convert hours to total_seconds
    
    # Interaction features
    new_device_high_amt = int(device_change) * amount_vs_avg
    new_loc_high_amt = int(location_change) * amount_vs_avg

    # 2. Encode Inputs
    try:
        input_data = {
            'amount': amount,
            'merchant_category': label_encoders['merchant_category'].transform([merchant_category])[0],
            'merchant_risk': label_encoders['merchant_risk'].transform([merchant_risk])[0],
            'payment_method': label_encoders['payment_method'].transform([payment_method])[0],
            'user_avg_spend': label_encoders['user_avg_spend'].transform([user_avg_spend])[0],
            'hour_sin': hour_sin,
            'hour_cos': hour_cos,
            'day_of_week': day_of_week,
            'is_late_night': is_late_night,
            'velocity_1h': velocity_1h,
            'amount_vs_avg': amount_vs_avg,
            'device_change': int(device_change),
            'location_change': int(location_change),
            'time_diff_log': time_diff_log,
            'amount_vs_merchant_avg': amount_vs_merchant_avg,
            'device_user_count': device_user_count,
            'new_device_high_amt': new_device_high_amt,
            'new_loc_high_amt': new_loc_high_amt
        }
        
        # Ensure order matches training precisely
        input_df = pd.DataFrame([input_data], columns=feature_cols)
        
        # 3. Predict
        # Convert to numpy array to avoid column name mismatch warnings with XGBoost
        prediction = model.predict(input_df.values)[0]
        prob = model.predict_proba(input_df.values)[0][1]
        
        # 4. Display Results
        st.divider()
        st.subheader("Analysis Results")
        
        col_res1, col_res2 = st.columns([1, 2])
        
        with col_res1:
            if prediction == 1:
                st.error(f"🚨 **FRAUDULENT**")
                st.metric("Risk Score", f"{prob:.2%}", delta="High Risk", delta_color="inverse")
            else:
                st.success(f"✅ **LEGITIMATE**")
                st.metric("Risk Score", f"{prob:.2%}", delta="Safe")
                
        with col_res2:
            st.markdown("#### Explainability (Key Factors)")
            # Simple heuristic explanation (SHAP is too slow for real-time app without optimization)
            explanations = []
            if prob > 0.5:
                if velocity_1h > 3:
                    explanations.append(f"- **High Velocity**: {velocity_1h} transactions in last hour.")
                if device_change:
                    explanations.append("- **New Device**: Unrecognized device used.")
                if location_change:
                    explanations.append("- **Location Mismatch**: Transaction outside home city.")
                if amount_vs_avg > 3:
                    explanations.append(f"- **High Amount**: Transaction is {amount_vs_avg:.1f}x user's average.")
                if merchant_risk == 'high':
                     explanations.append("- **High Risk Merchant**: Merchant has history of fraud.")
                
                if not explanations:
                    explanations.append("- Complex pattern detected by AI model.")
                    
                for exp in explanations:
                    st.write(exp)
            else:
                st.write("- Transaction pattern fits normal user behavior.")
                
    except Exception as e:
        st.error(f"Error processing transaction: {e}")

# Sidebar Info
st.sidebar.title("About")
st.sidebar.info(
    """
    **Fraud Detection System **
    
    This system uses an XGBoost model trained on synthetic data.
    
    **Key Features:**
    - Velocity Checks
    - Behavioral Analysis
    - Real-time Scoring
    """
)
