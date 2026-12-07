import streamlit as st
import pandas as pd
import joblib

st.title("Customer Churn Prediction")

model = joblib.load("model.pkl")
columns = joblib.load("columns.pkl")

tenure = st.number_input("Tenure (months)", 0, 100, 12)
monthly = st.number_input("Monthly charges", 0.0, 200.0, 70.0)
contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])

if st.button("Predict"):
    row = pd.DataFrame([{"tenure": tenure, "MonthlyCharges": monthly, "Contract": contract}])
    row = pd.get_dummies(row).reindex(columns=columns, fill_value=0)   # match training columns
    pred = model.predict(row)[0]
    proba = model.predict_proba(row)[0][1]
    st.write("Customer will churn" if pred == 1 else "Customer will stay")
    st.write(f"Churn probability: {proba:.1%}")