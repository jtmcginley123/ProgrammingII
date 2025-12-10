import streamlit as st
import pandas as pd
import joblib
import numpy as np

model = joblib.load("linkedin_model.pkl")
features = joblib.load("features.pkl")

st.title("LinkedIn Usage Predictior App")
st.write("Enter the user's demographic info to estimate the probability of LinkedIn use.")


income = st.selectbox("Income (1–9):", list(range(1, 10)))
education = st.selectbox("Education Level (1–8):", list(range(1, 9)))
parent = st.selectbox("Parent Status:", [0, 1])
married = st.selectbox("Married Status:", [0, 1])
female = st.selectbox("Female:", [0, 1])
age = st.slider("Age:", 1, 98, 30)


input_data = pd.DataFrame([[
    income, education, parent, married, female, age
]], columns=features)


if st.button("Predict LinkedIn Usage"):

    prob = model.predict_proba(input_data)[0][1]

    prediction = model.predict(input_data)[0]

    st.subheader("Prediction Results")
    st.write(f"**Predicted Class:** {'LinkedIn User (1)' if prediction == 1 else 'Non-User (0)'}")
    st.write(f"**Probability of LinkedIn Use:** {prob:.4f}")

    st.subheader("Probability Visualization")
    st.bar_chart(pd.DataFrame({
        "Probability": [prob, 1 - prob]
    }, index=["LinkedIn User", "Non-User"]))

    st.subheader("Feature Values Used")
    st.write(input_data)