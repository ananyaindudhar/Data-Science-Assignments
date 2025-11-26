import streamlit as st
import joblib
import pandas as pd
import numpy as np

# ------------------------------------------------------------
# Load Trained Artifacts
# ------------------------------------------------------------
model = joblib.load('logistic_model.pkl')
scaler = joblib.load('scaler.pkl')
le_sex = joblib.load('label_encoder_sex.pkl')

# ------------------------------------------------------------
# Page Title
# ------------------------------------------------------------
st.title("Titanic Survival Prediction")
st.markdown(
    """
    Provide passenger details below to estimate the likelihood of survival 
    based on the Titanic dataset logistic regression model.
    """
)

# ------------------------------------------------------------
# Input Section (Organized Layout)
# ------------------------------------------------------------
st.subheader("Passenger Information")

col1, col2 = st.columns(2)

with col1:
    pclass = st.selectbox("Ticket Class", options=[1, 2, 3], index=2)
    sex = st.selectbox("Sex", options=['male', 'female'])
    age = st.number_input("Age (Years)", min_value=0, max_value=90, value=30)

with col2:
    sibsp = st.number_input("Number of Siblings/Spouses Aboard", min_value=0, max_value=10, value=0)
    parch = st.number_input("Number of Parents/Children Aboard", min_value=0, max_value=10, value=0)
    fare = st.number_input("Ticket Fare", min_value=0.0, max_value=600.0, value=32.0)

embarked = st.selectbox("Port of Embarkation", options=['Southampton (S)', 'Cherbourg (C)', 'Queenstown (Q)'])

# ------------------------------------------------------------
# Encode Embarked dummies
# ------------------------------------------------------------
embarked_code = embarked[0]   # Extract first letter (S, C, Q)

emb_Q = 1 if embarked_code == 'Q' else 0
emb_S = 1 if embarked_code == 'S' else 0

# ------------------------------------------------------------
# Convert Inputs to DataFrame
# ------------------------------------------------------------
input_data = pd.DataFrame({
    'Pclass': [pclass],
    'Sex': [le_sex.transform([sex])[0]],
    'Age': [age],
    'SibSp': [sibsp],
    'Parch': [parch],
    'Fare': [fare],
    'Emb_Q': [emb_Q],
    'Emb_S': [emb_S]
})

# Scale Numerical Features
input_data[['Age', 'Fare']] = scaler.transform(input_data[['Age', 'Fare']])

# ------------------------------------------------------------
# Prediction
# ------------------------------------------------------------
st.subheader("Prediction Result")

if st.button("Predict Survival"):
    probability = model.predict_proba(input_data)[0][1]
    prediction = model.predict(input_data)[0]

    st.metric("Estimated Survival Probability", f"{probability:.1%}")

    if prediction == 1:
        st.success("Model Prediction: Survives")
    else:
        st.error("Model Prediction: Does Not Survive")
