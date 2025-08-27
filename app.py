import streamlit as st 
import pandas as pd
from joblib import load

st.set_page_config(page_title="Loan Approval Prediction", page_icon=":bank:", layout="wide")
st.title('Loan Approval Prediction App')
st.markdown("""
This app predicts whether a loan application will be approved 
based on applicant details using a trained machine learning model.
""")
st.sidebar.header('Applicant Input Features')  # Changed from sidebar to main area

# Load trained model pipeline (includes preprocessing)
model = load("./Loan_Status_Model.joblib")

# MAIN PAGE FORM INPUTS - removed '.sidebar'
gender = st.selectbox('Gender', ['Male', 'Female'], index=0)
married = st.selectbox('Married', ['Yes', 'No'], index=0)
dependents = st.selectbox('Dependents', ['0', '1', '2', '3+'], index=0)
education = st.selectbox('Education', ['Graduate', 'Not Graduate'], index=0)
self_employed = st.selectbox('Self Employed', ['Yes', 'No'], index=1)
applicant_income = st.number_input('Applicant Income', min_value=0, max_value=100000, value=5000)
coapplicant_income = st.number_input('Coapplicant Income', min_value=0.0, max_value=50000.0, value=0.0)
loan_amount = st.number_input('Loan Amount in Dollars', min_value=0.0, max_value=1000.0, value=100.0)
loan_amount_term = st.number_input('Loan Amount Term (months)', min_value=12.0, max_value=480.0, value=360.0)
credit_history = st.selectbox('Credit History', [1.0, 0.0], index=0)
property_area = st.selectbox('Property Area', ['Urban', 'Semiurban', 'Rural'], index=0)

# Predict button
if st.button('Predict Loan Approval'):  # Removed sidebar here
    input_df = pd.DataFrame([{
        'Gender': gender,
        'Married': married,
        'Dependents': dependents,
        'Education': education,
        'Self_Employed': self_employed,
        'ApplicantIncome': applicant_income,
        'CoapplicantIncome': coapplicant_income,
        'LoanAmount': loan_amount,
        'Loan_Amount_Term': loan_amount_term,
        'Credit_History': credit_history,
        'Property_Area': property_area
    }])

    prediction = model.predict(input_df)[0]

    if prediction == 1:
        st.success("Loan Approved!")
    else:
        st.error("Loan Not Approved.")
