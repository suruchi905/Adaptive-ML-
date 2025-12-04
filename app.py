# app.py
import streamlit as st
import pandas as pd
from catboost import CatBoostClassifier

# ------------------------------
# 🧠 Streamlit Setup
# ------------------------------
st.set_page_config(page_title="Pediatric Disease Predictor", page_icon="🩺", layout="centered")
st.title("👶 Pediatric Disease Risk Predictor")
st.caption("Adaptive ML model (pre-trained on synthetic data)")

# ------------------------------
# 🔹 Initial Synthetic Data
# ------------------------------
ages = list(range(0, 19))  # 0 to 18 months
weights = [2.5 + i*0.8 for i in ages]  # weight grows with age
temperatures = [37.0 + (i % 3) * 0.2 for i in ages]  # slight variation
symptoms = ["Fever", "Cough", "Rash", "Vomiting", "Other",
            "Fever", "Cough", "Rash", "Vomiting", "Other",
            "Fever", "Cough", "Rash", "Vomiting", "Other",
            "Fever", "Cough", "Rash", "Vomiting"][:len(ages)]

# Labels for demo: 1 = Disease, 0 = Healthy
labels = [1 if i % 2 == 0 else 0 for i in range(len(ages))]

initial_data = pd.DataFrame({
    "age_months": ages,
    "weight_kg": weights,
    "temperature_c": temperatures,
    "symptom": symptoms
})

# ------------------------------
# 🧩 Train CatBoost Model
# ------------------------------
model = CatBoostClassifier(
    iterations=100,
    depth=6,
    learning_rate=0.1,
    verbose=False,
    random_seed=42,
    loss_function='Logloss'
)
model.fit(initial_data, labels, cat_features=["symptom"], verbose=False)

# ------------------------------
# 🧾 Patient Input Form
# ------------------------------
with st.form("patient_form"):
    st.subheader("Enter Patient Information")
    age = st.number_input("Age (in months)", min_value=0, max_value=18, value=12)
    weight = st.number_input("Weight (kg)", min_value=1.0, max_value=20.0, value=8.0, step=0.1)
    temp = st.number_input("Temperature (°C)", min_value=35.0, max_value=42.0, value=37.0, step=0.1)
    symptom = st.selectbox("Primary Symptom", ["Fever", "Cough", "Rash", "Vomiting", "Other"])
    submitted = st.form_submit_button("Predict Disease Risk")

# ------------------------------
# 🔍 Prediction
# ------------------------------
if submitted:
    x = pd.DataFrame([{
        "age_months": age,
        "weight_kg": weight,
        "temperature_c": temp,
        "symptom": symptom
    }])

    y_prob = model.predict_proba(x)[0][1]
    y_label = model.predict(x)[0]
    result = "Disease" if y_label == 1 else "Healthy"

    st.subheader("Predicted Disease Risk")
    st.write(f"**Prediction:** {result}")
    st.write(f"**Probability:** {y_prob:.2%}")

st.divider()
st.caption("Built with ❤️ using Streamlit and CatBoost")
