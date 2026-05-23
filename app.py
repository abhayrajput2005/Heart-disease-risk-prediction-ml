import streamlit as st
import numpy as np
import joblib
import os

# 📂 Load model & scaler safely
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

model = joblib.load(os.path.join(BASE_DIR, "model.pkl"))
scaler = joblib.load(os.path.join(BASE_DIR, "scaler.pkl"))

# 🎨 Page config
st.set_page_config(page_title="Heart Disease Predictor", layout="centered")

st.title("🫀 Heart Disease Prediction App")
st.write("Enter patient clinical details below:")

# 🎯 Threshold control (NEW 🔥)
threshold = st.slider("Select Decision Threshold", 0.3, 0.9, 0.6, 0.05)

# 🧾 Input fields (with realistic defaults)
age = st.number_input("Age", 1, 120, value=45)
sex = st.selectbox("Sex (0 = Female, 1 = Male)", [0, 1])
cp = st.selectbox("Chest Pain Type (0–3)", [0, 1, 2, 3])
trestbps = st.number_input("Resting Blood Pressure", value=120)
chol = st.number_input("Cholesterol", value=200)
fbs = st.selectbox("Fasting Blood Sugar > 120 (1 = Yes)", [0, 1])
restecg = st.selectbox("Rest ECG (0–2)", [0, 1, 2])
thalach = st.number_input("Max Heart Rate", value=150)
exang = st.selectbox("Exercise Induced Angina", [0, 1])
oldpeak = st.number_input("Oldpeak (ST depression)", value=1.0)
slope = st.selectbox("Slope (0–2)", [0, 1, 2])
ca = st.selectbox("Number of vessels (0–3)", [0, 1, 2, 3])
thal = st.selectbox("Thal (0–3)", [0, 1, 2, 3])

# 🔮 Prediction
if st.button("Predict"):
    try:
        # Prepare input
        data = np.array([[age, sex, cp, trestbps, chol,
                          fbs, restecg, thalach, exang,
                          oldpeak, slope, ca, thal]])

        # Apply scaling
        data_scaled = scaler.transform(data)

        # Get probability
        prob = model.predict_proba(data_scaled)[0][1]

        # Apply custom threshold
        prediction = 1 if prob > threshold else 0

        st.subheader("🧠 Prediction Result")

        # 🎯 Result
        if prediction == 1:
            st.error("⚠️ Disease Detected")
        else:
            st.success("✅ No Disease")

        # 📊 Confidence Section
        st.subheader("📊 Confidence Level")

        st.progress(float(prob))
        st.write(f"Risk Probability: {prob*100:.2f}%")
        st.write(f"Decision Threshold Used: {threshold}")

        # 🩺 Risk Level
        st.subheader("🩺 Risk Level")

        if prob > 0.7:
            st.error("🚨 High Risk - Immediate medical attention recommended")
        elif prob > 0.4:
            st.warning("⚠️ Moderate Risk - Monitor health regularly")
        else:
            st.success("✅ Low Risk - Healthy condition")

    except Exception as e:
        st.error(f"Error: {e}")