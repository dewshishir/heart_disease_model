import streamlit as st
import pandas as pd
import joblib

# Load the trained model and the expected column names
model = joblib.load("heart_disease_model.pkl")
model_columns = joblib.load("heart_model_columns.pkl")

st.set_page_config(page_title="Heart Disease Prediction", layout="centered")
st.title("Heart Disease Prediction Using Machine Learning")

st.write("""
This app predicts the likelihood of heart disease based on your health metrics.
Please fill out the details below:
""")

def user_input_features():
    Age = st.slider("Age", 20, 100, 50)
    Sex = st.selectbox("Sex", options=[1, 0], format_func=lambda x: "Male" if x == 1 else "Female")
    Chest_pain_type = st.selectbox(
        "Chest pain type (0-3)", options=[0, 1, 2, 3],
        help="0: Typical Angina, 1: Atypical Angina, 2: Non-anginal Pain, 3: Asymptomatic"
    )
    BP = st.slider("BP (Resting Blood Pressure mm Hg)", 80, 200, 120)
    Cholesterol = st.slider("Cholesterol (mg/dl)", 100, 600, 200)
    FBS_over_120 = st.selectbox("FBS over 120 (Fasting Blood Sugar > 120 mg/dl)", options=[1, 0])
    EKG_results = st.selectbox("EKG results (0-2)", options=[0, 1, 2])
    Max_HR = st.slider("Max HR (Max Heart Rate Achieved)", 60, 220, 150)
    Exercise_angina = st.selectbox("Exercise angina (1 = yes; 0 = no)", options=[1, 0])
    ST_depression = st.slider("ST depression induced by exercise", 0.0, 6.0, 1.0, step=0.1)
    Slope_of_ST = st.selectbox("Slope of ST (0-2)", options=[0, 1, 2])
    Number_of_vessels_fluro = st.selectbox("Number of vessels fluro (0-4)", options=[0, 1, 2, 3, 4])
    Thallium = st.selectbox("Thallium (1 = normal; 2 = fixed defect; 3 = reversible defect)", options=[1, 2, 3])

    data = {
        "Age": Age,
        "Sex": Sex,
        "Chest pain type": Chest_pain_type,
        "BP": BP,
        "Cholesterol": Cholesterol,
        "FBS over 120": FBS_over_120,
        "EKG results": EKG_results,
        "Max HR": Max_HR,
        "Exercise angina": Exercise_angina,
        "ST depression": ST_depression,
        "Slope of ST": Slope_of_ST,
        "Number of vessels fluro": Number_of_vessels_fluro,
        "Thallium": Thallium,
    }

    features = pd.DataFrame(data, index=[0])
    return features

input_df = user_input_features()

# Make sure the input columns are in the same order as the model expects
input_df = input_df[model_columns]

if st.button("Predict Heart Disease"):
    prediction = model.predict(input_df)[0]

    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(input_df)[0][prediction]
    else:
        proba = None

    if prediction == 1:
        if proba is not None:
            st.error(f"⚠️ High risk of heart disease! (Confidence: {proba*100:.2f}%)")
        else:
            st.error("⚠️ High risk of heart disease!")
    else:
        if proba is not None:
            st.success(f"✅ Low risk of heart disease. (Confidence: {proba*100:.2f}%)")
        else:
            st.success("✅ Low risk of heart disease.")

st.subheader("Your Input Data")
st.dataframe(input_df)
