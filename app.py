import streamlit as st
import pickle
import numpy as np
import pandas as pd

st.title("🎓 Academic Warning Prediction")

# Load model
with open("academic_warning_model.pkl", "rb") as f:
    bundle = pickle.load(f)

lgb = bundle["lgb_model"]
xgb = bundle["xgb_model"]
weight = bundle["weight"]
threshold = bundle["threshold"]
features = bundle["features"]

st.write("Nhập thông tin sinh viên")

input_data = {}

for feature in features:
    input_data[feature] = st.number_input(feature, value=0.0)

if st.button("Predict"):

    df = pd.DataFrame([input_data])

    lgb_proba = lgb.predict_proba(df)
    xgb_proba = xgb.predict_proba(df)

    proba = weight * lgb_proba + (1 - weight) * xgb_proba
    pred = np.argmax(proba, axis=1)

    # Apply thresholds
    if proba[0][2] > threshold[1]:
        pred[0] = 2
    elif proba[0][1] > threshold[0]:
        pred[0] = 1

    classes = ["Normal", "Warning", "Dropout"]

    st.success(f"Prediction: {classes[pred[0]]}")