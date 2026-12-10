
import streamlit as st
import pandas as pd
import numpy as np
import tensorflow as tf
import joblib
import json

# Load trained model and supporting files
model = tf.keras.models.load_model(
    "/content/multi_disease_mlp_model (1).keras",
    compile=False
)

preprocessor = joblib.load(
    "/content/multi_disease_preprocessor (1).pkl"
)

with open("/content/disease_thresholds (1).json", "r") as file:
    disease_thresholds = json.load(file)

input_features = [
    "Age", "Sex", "BMI", "Systolic_BP",
    "Diastolic_BP", "Fasting_Glucose", "HbA1c",
    "Total_Cholesterol", "HDL", "LDL",
    "Heart_Rate", "Smoking_Status",
    "Lifetime_Alcohol_Use", "Physical_Activity",
    "Sleep_Hours", "Hypertension_History"
]

target_columns = [
    "diabetes_label",
    "heart_disease_label",
    "stroke_label"
]

def predict_diseases(patient_data):
    patient_df = pd.DataFrame(
        [patient_data],
        columns=input_features
    )

    processed_data = preprocessor.transform(patient_df)
    probabilities = model.predict(
        processed_data, verbose=0
    )[0]

    results = {}

    for i, disease in enumerate(target_columns):
        probability = float(probabilities[i])
        threshold = float(disease_thresholds[disease])

        results[disease] = {
            "prediction": (
                "Positive" if probability >= threshold
                else "Negative"
            ),
            "probability": probability * 100,
            "threshold": threshold
        }

    return results


# Page configuration
st.set_page_config(
    page_title="Multi-Disease Prediction System",
    page_icon="🏥",
    layout="wide"
)

st.title("🏥 Multi-Disease Prediction System")
st.write(
    "Explainable Deep Learning-Based Multi-Disease "
    "Prediction System"
)

st.info(
    "Enter patient information to generate predictions "
    "for Diabetes, Heart Disease and Stroke."
)

# Sidebar
st.sidebar.title("Navigation")
page = st.sidebar.radio(
    "Select Page",
    ["Dashboard", "Patient Prediction", "About System"]
)

if page == "Dashboard":
    st.subheader("System Dashboard")
    st.write("Welcome to the Multi-Disease Prediction System.")

    col1, col2, col3 = st.columns(3)
    col1.metric("Prediction Models", "1 MLP")
    col2.metric("Input Features", "16")
    col3.metric("Diseases", "3")

elif page == "Patient Prediction":

    st.subheader("Patient Information")

    with st.form("patient_form"):

        col1, col2 = st.columns(2)

        with col1:
            age = st.number_input("Age (years)", 1, 120, 50)
            sex = st.selectbox("Sex", [1, 2])
            bmi = st.number_input("BMI", 0.0, 100.0, 25.0)
            systolic = st.number_input("Systolic BP", 0.0, 300.0, 120.0)
            diastolic = st.number_input("Diastolic BP", 0.0, 200.0, 80.0)
            glucose = st.number_input("Fasting Glucose", 0.0, 600.0, 100.0)
            hba1c = st.number_input("HbA1c", 0.0, 30.0, 5.5)
            cholesterol = st.number_input("Total Cholesterol", 0.0, 1000.0, 180.0)

        with col2:
            hdl = st.number_input("HDL", 0.0, 300.0, 50.0)
            ldl = st.number_input("LDL", 0.0, 500.0, 100.0)
            heart_rate = st.number_input("Heart Rate", 0.0, 250.0, 75.0)
            smoking = st.selectbox("Smoking Status", [0, 1, 2])
            alcohol = st.selectbox("Lifetime Alcohol Use", [1, 2])
            activity = st.selectbox("Physical Activity", [0, 1])
            sleep = st.number_input("Sleep Hours", 0.0, 24.0, 7.0)
            hypertension = st.selectbox("Hypertension History", [0, 1])

        submitted = st.form_submit_button(
            "Predict Diseases",
            use_container_width=True
        )

    if submitted:

        patient_data = {
            "Age": age,
            "Sex": sex,
            "BMI": bmi,
            "Systolic_BP": systolic,
            "Diastolic_BP": diastolic,
            "Fasting_Glucose": glucose,
            "HbA1c": hba1c,
            "Total_Cholesterol": cholesterol,
            "HDL": hdl,
            "LDL": ldl,
            "Heart_Rate": heart_rate,
            "Smoking_Status": smoking,
            "Lifetime_Alcohol_Use": alcohol,
            "Physical_Activity": activity,
            "Sleep_Hours": sleep,
            "Hypertension_History": hypertension
        }

        results = predict_diseases(patient_data)

        st.subheader("Prediction Results")

        names = [
            ("diabetes_label", "Diabetes"),
            ("heart_disease_label", "Heart Disease"),
            ("stroke_label", "Stroke")
        ]

        cols = st.columns(3)

        for col, (key, name) in zip(cols, names):
            result = results[key]

            with col:
                st.markdown(f"### {name}")

                if result["prediction"] == "Positive":
                    st.error("Positive")
                else:
                    st.success("Negative")

                st.metric(
                    "Model Probability",
                    f"{result['probability']:.2f}%"
                )

                st.caption(
                    f"Threshold: {result['threshold']:.4f}"
                )

elif page == "About System":
    st.subheader("About the System")
    st.write(
        "This research prototype uses a Multi-Layer Perceptron "
        "(MLP) model to generate predictions for three diseases."
    )

    st.write("Input features: 16")
    st.write("Prediction targets: Diabetes, Heart Disease and Stroke")

st.divider()
st.caption(
    "Research prototype only. Predictions are not medical diagnoses."
)
