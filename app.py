# app.py
import streamlit as st
import joblib
import json
import numpy as np
import pandas as pd

# Load model + features
model = joblib.load("model_min.joblib")
with open("feature_list.json", "r") as f:
    features = json.load(f)

st.title("🚢 Titanic Survival Prediction")
st.write("Fill in the passenger details and predict survival probability")

# User inputs
pclass = st.radio("Passenger Class", [1, 2, 3])
sex = st.radio("Sex", ["male", "female"])
age = st.slider("Age", 0, 80, 25)
sibsp = st.number_input("Number of Siblings/Spouses Aboard", 0, 10, 0)
parch = st.number_input("Number of Parents/Children Aboard", 0, 10, 0)
embarked = st.radio("Port of Embarkation", ["S", "C", "Q"])

# Predict button
if st.button("Predict"):
    input_df = pd.DataFrame({
        "Pclass": [pclass],
        "Sex": [sex],
        "Age": [age],
        "SibSp": [sibsp],
        "Parch": [parch],
        "Embarked": [embarked]
    })

    prediction = model.predict(input_df)[0]
    prob = model.predict_proba(input_df)[0][1]

    st.success(f"Predicted Survival: {'✅ Survived' if prediction == 1 else '❌ Not Survived'}")
    st.info(f"Survival Probability: {prob:.2f}")
