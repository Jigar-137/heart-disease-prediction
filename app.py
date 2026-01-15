import streamlit as st
import pandas as pd
import joblib

# -----------------------------
# Page Config
# -----------------------------
st.set_page_config(
    page_title="Heart Disease Prediction",
    page_icon="❤️",
    layout="centered"
)

# -----------------------------
# Load Model
# -----------------------------
@st.cache_resource
def load_model():
    model = joblib.load("model/xgboost_heart_disease_model.pkl")
    scaler = joblib.load("model/scaler.pkl")
    return model, scaler

model, scaler = load_model()

# -----------------------------
# Title & Description
# -----------------------------
st.markdown(
    "<h1 style='text-align:center; color:#e63946;'>❤️ Heart Disease Prediction System</h1>",
    unsafe_allow_html=True
)

st.write(
    """
    This application predicts the **risk of heart disease** based on patient medical details.
    Please enter the values carefully.
    """
)

st.info("⚠️ This tool is for educational purposes only and not a medical diagnosis.")

st.divider()

# -----------------------------
# Input Form
# -----------------------------
with st.form("patient_form"):
    st.subheader("🧑‍⚕️ Enter Patient Medical Information")

    age = st.number_input(
        "Age (in years)",
        min_value=1,
        max_value=120,
        value=45
    )

    sex = st.selectbox(
        "Gender",
        ["Male", "Female"]
    )

    chest_pain = st.selectbox(
        "Chest Pain Type",
        [
            "Typical Angina",
            "Atypical Angina",
            "Non-anginal Pain",
            "Asymptomatic"
        ]
    )

    resting_bp = st.number_input(
        "Resting Blood Pressure (mm Hg)",
        value=120
    )

    cholesterol = st.number_input(
        "Serum Cholesterol (mg/dl)",
        value=200
    )

    fasting_bs = st.selectbox(
        "Fasting Blood Sugar > 120 mg/dl",
        ["No", "Yes"]
    )

    rest_ecg = st.selectbox(
        "Resting ECG Result",
        [
            "Normal",
            "ST-T wave abnormality",
            "Left ventricular hypertrophy"
        ]
    )

    max_hr = st.number_input(
        "Maximum Heart Rate Achieved",
        value=150
    )

    exercise_angina = st.selectbox(
        "Exercise Induced Angina",
        ["No", "Yes"]
    )

    oldpeak = st.number_input(
        "ST Depression (Oldpeak value)",
        value=1.0,
        step=0.1
    )

    slope = st.selectbox(
        "Slope of Peak Exercise ST Segment",
        [
            "Upsloping",
            "Flat",
            "Downsloping"
        ]
    )

    vessels = st.selectbox(
        "Number of Major Vessels (0–3)",
        [0, 1, 2, 3]
    )

    thal = st.selectbox(
        "Thalassemia Type",
        [
            "Normal",
            "Fixed Defect",
            "Reversible Defect"
        ]
    )

    submit = st.form_submit_button("🔍 Predict Heart Disease Risk")

# -----------------------------
# Prediction
# -----------------------------
if submit:
    sex_val = 1 if sex == "Male" else 0
    fbs_val = 1 if fasting_bs == "Yes" else 0
    exang_val = 1 if exercise_angina == "Yes" else 0

    cp_map = {
        "Typical Angina": 0,
        "Atypical Angina": 1,
        "Non-anginal Pain": 2,
        "Asymptomatic": 3
    }

    restecg_map = {
        "Normal": 0,
        "ST-T wave abnormality": 1,
        "Left ventricular hypertrophy": 2
    }

    slope_map = {
        "Upsloping": 0,
        "Flat": 1,
        "Downsloping": 2
    }

    thal_map = {
        "Normal": 1,
        "Fixed Defect": 2,
        "Reversible Defect": 3
    }

    input_data = pd.DataFrame([[
        age,
        sex_val,
        cp_map[chest_pain],
        resting_bp,
        cholesterol,
        fbs_val,
        restecg_map[rest_ecg],
        max_hr,
        exang_val,
        oldpeak,
        slope_map[slope],
        vessels,
        thal_map[thal]
    ]], columns=[
        'age', 'sex', 'cp', 'trestbps', 'chol', 'fbs',
        'restecg', 'thalach', 'exang', 'oldpeak',
        'slope', 'ca', 'thal'
    ])

    input_scaled = scaler.transform(input_data)
prediction = model.predict(input_scaled)[0]

# IMPORTANT: probability of DISEASE (class 0)
probability = model.predict_proba(input_scaled)[0][0]

st.divider()
st.subheader("📊 Prediction Result")

# In UCI Heart Dataset:
# 0 = Disease Present
# 1 = No Disease

if prediction == 0:
    st.error(
        f"""
        ❌ **High Risk of Heart Disease Detected**

        **Risk Probability:** {probability*100:.2f}%

        👉 Please consult a medical professional.
        """
    )
else:
    st.success(
        f"""
        ✅ **Low Risk of Heart Disease**

        **Risk Probability:** {probability*100:.2f}%

        👍 Maintain a healthy lifestyle.
        """
    )


# -----------------------------
# Footer
# -----------------------------
st.divider()
st.caption("Heart Disease Prediction | Streamlit + XGBoost | Internship Project")
