import streamlit as st
import pandas as pd
import pickle
import os

st.set_page_config(page_title="Salary Prediction App", layout="centered")

st.title("💼 Salary Prediction using Ensemble Learning")
st.write("Enter employee details below to predict salary.")

st.write("App is starting...")

# -----------------------
# Load Model Safely
# -----------------------

model_path = "salary_prediction_model.pkl"

if not os.path.exists(model_path):
    st.error("❌ Model file not found! Please retrain the model.")
    st.stop()

try:
    model = pickle.load(open(model_path, "rb"))
    st.success("✅ Model loaded successfully!")
except Exception as e:
    st.error(f"❌ Model loading failed: {e}")
    st.stop()

# -----------------------
# User Inputs
# -----------------------

education = st.selectbox("Education", ["High School", "Bachelor", "Master", "PhD"])
experience = st.slider("Years of Experience", 1, 30, 5)
location = st.selectbox("Location", ["Urban", "Suburban", "Rural"])
job_title = st.selectbox("Job Title", ["Manager", "Director", "Analyst", "Engineer"])
age = st.slider("Age", 20, 65, 30)
gender = st.selectbox("Gender", ["Male", "Female"])

# -----------------------
# Prediction
# -----------------------

if st.button("Predict Salary"):

    input_data = pd.DataFrame({
        "Education": [education],
        "Experience": [experience],
        "Location": [location],
        "Job_Title": [job_title],
        "Age": [age],
        "Gender": [gender]
    })

    try:
        prediction = model.predict(input_data)[0]
        st.success(f"💰 Predicted Salary: ₹ {prediction:,.2f}")
        st.info("Prediction generated using Gradient Boosting Regressor.")
    except Exception as e:
        st.error(f"Prediction failed: {e}")