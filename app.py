from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).parent
STUDENT_TYPES = {"School": 0, "College": 1, "Working student": 2}

st.set_page_config(page_title="Student Stress Predictor", page_icon="🎓")


@st.cache_resource
def load_artifacts():
    model = joblib.load(BASE_DIR / "student_stress_model.pkl")
    scaler = joblib.load(BASE_DIR / "scaler.pkl")
    return model, scaler


st.title("🎓 Student Stress Predictor")
st.write("Enter a student’s daily habits to estimate their stress level.")

try:
    model, scaler = load_artifacts()
except FileNotFoundError:
    st.error("Put student_stress_model.pkl and scaler.pkl in the same folder as app.py.")
    st.stop()

with st.form("student"):
    student_type = st.selectbox("Student type", list(STUDENT_TYPES))
    left, right = st.columns(2)
    with left:
        sleep = st.slider("Sleep hours per day", 2.0, 10.0, 6.5, 0.1)
        study = st.slider("Study hours per day", 0.0, 16.0, 4.5, 0.1)
        social = st.slider("Social media hours per day", 0.0, 10.0, 3.5, 0.1)
    with right:
        attendance = st.slider("Attendance (%)", 0.0, 100.0, 82.0, 1.0)
        exam = st.slider("Exam pressure (1–10)", 1, 10, 5)
        family = st.slider("Family support (1–10)", 1, 10, 6)
    submitted = st.form_submit_button("Predict stress level")

if submitted:
    # Raw values only: the scaler is applied once, below.
    row = pd.DataFrame([{
        "Student_Type": STUDENT_TYPES[student_type],
        "Sleep_Hours": sleep,
        "Study_Hours": study,
        "Social_Media_Hours": social,
        "Attendance": attendance,
        "Exam_Pressure": exam,
        "Family_Support": family,
    }])
    scaled = pd.DataFrame(scaler.transform(row), columns=row.columns)
    prediction = model.predict(scaled)[0]
    high_probability = model.predict_proba(scaled)[0][1]

    if prediction == 1:
        st.error("High stress")
    else:
        st.success("Low stress")
    st.metric("Probability of high stress", f"{high_probability:.1%}")
    st.progress(float(high_probability))
    st.caption("This is a model estimate for learning purposes, not a medical assessment.")
