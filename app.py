import streamlit as st
import pandas as pd
import joblib
import numpy as np
import os

# ==========================
# 1. SETUP & LOADING
# ==========================
st.set_page_config(page_title="Heart Disease Predictor", page_icon="🫀", layout="wide")

try:
    model = joblib.load('model/heart_model.pkl')
    model_columns = joblib.load('model/model_columns.pkl')
except FileNotFoundError:
    st.error("⚠️ Model files not found! Please run the 'train_vitals_model.py' script first.")
    st.stop()

st.title("🫀 Heart Disease Risk Predictor")

# Tabs
tab1, tab2 = st.tabs(["🏥 Patient Prediction", "📊 Model Performance"])

# ==========================
# TAB 1: PATIENT PREDICTION
# ==========================
with tab1:
    st.markdown("Enter the patient's vitals below to assess heart disease risk.")
    
    col1, col2 = st.columns(2)

    with col1:
        age = st.number_input("Age (years)", min_value=20, max_value=100, value=55)
        sex = st.selectbox("Sex", options=["Male", "Female"])
        trestbps = st.number_input("Resting BP (mm Hg)", min_value=80, max_value=200, value=120)
        chol = st.number_input("Cholesterol (mg/dl)", min_value=100, max_value=600, value=200)
        fbs = st.selectbox("Fasting Blood Sugar > 120 mg/dl?", options=["No", "Yes"])

    with col2:
        thalach = st.number_input("Max Heart Rate", min_value=60, max_value=220, value=150)
        exang = st.selectbox("Exercise Induced Angina?", options=["No", "Yes"])
        oldpeak = st.number_input("ST Depression (Oldpeak)", min_value=0.0, max_value=10.0, value=0.0, step=0.1)
        ca = st.slider("Major Vessels Colored by Fluoroscopy (0-3)", 0, 3, 0)

    # --- Preprocessing (Vitals Only) ---
    if st.button("Analyze Risk", type="primary"):
        # 1. Create DataFrame with the exact columns the new model expects
        input_data = pd.DataFrame(columns=model_columns)
        input_data.loc[0] = 0  
        
        # 2. Map Numeric Inputs
        input_data['age'] = age
        input_data['trestbps'] = trestbps
        input_data['chol'] = chol
        input_data['thalach'] = thalach
        input_data['oldpeak'] = oldpeak
        input_data['ca'] = ca
        
        # 3. Map Binary Inputs
        input_data['sex'] = 1 if sex == "Male" else 0
        input_data['fbs'] = 1 if fbs == "Yes" else 0
        input_data['exang'] = 1 if exang == "Yes" else 0

        # Note: We no longer need One-Hot Encoding logic for chest pain, slope, etc.
        # because the new model was trained without them.

        # --- Prediction ---
        prediction = model.predict(input_data)[0]
        probability = model.predict_proba(input_data)[0][1] * 100

        st.divider()
        
        if prediction == 1:
            st.error(f"**HIGH RISK DETECTED**")
            st.write(f"The model predicts a **{probability:.1f}%** probability of Heart Disease.")
            st.write("Suggestion: Consult a cardiologist immediately.")
        else:
            st.success(f"**LOW RISK**")
            st.write(f"The model predicts a **{probability:.1f}%** probability of Heart Disease.")
            st.write("Suggestion: Maintain a healthy lifestyle.")
            
        with st.expander("See Data Sent to Model"):
            st.dataframe(input_data)

# ==========================
# TAB 2: MODEL INSIGHTS
# ==========================
with tab2:
    st.header("Model Performance & Insights")
    
    # 1. Metrics Table
    st.subheader("1. Model Comparison Metrics")
    if os.path.exists("plots/model_metrics.csv"):
        metrics_df = pd.read_csv("plots/model_metrics.csv")
        st.dataframe(metrics_df) 
    else:
        st.warning("model_metrics.csv not found.")

    # 2. Visualizations Gallery
    st.subheader("2. Visualizations")
    col_v1, col_v2 = st.columns(2)
    
    with col_v1:
        st.write("**Feature Importance**")
        if os.path.exists("plots/feature_importance.png"):
            st.image("plots/feature_importance.png", caption="Which vitals matter most?", width=400)
        else:
            st.info("Feature importance plot not found.")

    with col_v2:
        st.write("**Confusion Matrix**")
        if os.path.exists("plots/confusion_matrix.png"):
            st.image("plots/confusion_matrix.png", caption="Prediction Accuracy Breakdown", width=400)
        else:
            st.info("Confusion matrix plot not found.")

    # 3. Clustering
    st.subheader("3. Unsupervised Clustering (K-Means)")
    st.write("We applied K-Means to see if patients naturally separate into groups.")
    
    if os.path.exists("plots/cluster_plot.png"):
        st.image("plots/cluster_plot.png", caption="2D Projection of Patient Clusters", width=500)
    else:
        st.warning("Cluster plot not found. Please run 'generate_cluster_plot.py'.")

    # 3. Decision Tree
    st.write("---")
    st.write("**Decision Tree Logic**")
    if os.path.exists("plots/decision_tree_plot.png"):
        st.image("plots/decision_tree_plot.png", caption="Decision Tree Visualization", width=750)
    else:
        st.info("Decision Tree plot not available.")