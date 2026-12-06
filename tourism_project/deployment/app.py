
import os
import streamlit as st
import pandas as pd
import joblib

# Load the trained model
model_path = os.path.join(os.path.dirname(__file__), "best_tourism_model_v1.joblib")
model = joblib.load(model_path)

# Display application title and description
st.title("Wellness Tourism Package Prediction")
st.write("Predict whether a customer is likely to purchase the Wellness Tourism Package.")

# Collect customer details
st.subheader("Customer Details")
col1, col2 = st.columns(2)

with col1:
    age = st.number_input("Age", 18, 100, 35)
    type_of_contact = st.selectbox("Type of Contact", ["Self Enquiry", "Company Invited"])
    city_tier = st.selectbox("City Tier", [1, 2, 3])
    occupation = st.selectbox("Occupation", ["Salaried", "Small Business", "Large Business", "Free Lancer"])
    gender = st.selectbox("Gender", ["Male", "Female"])
    marital_status = st.selectbox("Marital Status", ["Single", "Married", "Divorced", "Unmarried"])
    designation = st.selectbox("Designation", ["Executive", "Manager", "Senior Manager", "AVP", "VP"])

with col2:
    monthly_income = st.number_input("Monthly Income", 1000.0, 200000.0, 20000.0, 500.0)
    num_persons = st.number_input("Number of Persons Visiting", 1, 10, 3)
    num_children = st.number_input("Number of Children Visiting (below 5)", 0, 5, 0)
    num_trips = st.number_input("Number of Trips (per year)", 0, 25, 2)
    preferred_star = st.selectbox("Preferred Property Star", [3, 4, 5])
    passport = st.selectbox("Has Passport", ["Yes", "No"])
    own_car = st.selectbox("Owns Car", ["Yes", "No"])

# Collect interaction details
st.subheader("Interaction Details")
col3, col4 = st.columns(2)

with col3:
    product_pitched = st.selectbox("Product Pitched", ["Basic", "Standard", "Deluxe", "Super Deluxe", "King"])
    duration_of_pitch = st.number_input("Duration of Pitch (min)", 1, 150, 15)

with col4:
    num_followups = st.number_input("Number of Follow-ups", 0, 10, 3)
    pitch_score = st.slider("Pitch Satisfaction Score", 1, 5, 3)

# Convert customer inputs into a DataFrame
input_data = pd.DataFrame([{
    "Age": age,
    "TypeofContact": type_of_contact,
    "CityTier": city_tier,
    "DurationOfPitch": duration_of_pitch,
    "Occupation": occupation,
    "Gender": gender,
    "NumberOfPersonVisiting": num_persons,
    "NumberOfFollowups": num_followups,
    "ProductPitched": product_pitched,
    "PreferredPropertyStar": preferred_star,
    "MaritalStatus": marital_status,
    "NumberOfTrips": num_trips,
    "Passport": 1 if passport == "Yes" else 0,
    "PitchSatisfactionScore": pitch_score,
    "OwnCar": 1 if own_car == "Yes" else 0,
    "NumberOfChildrenVisiting": num_children,
    "Designation": designation,
    "MonthlyIncome": monthly_income,
}])

# Generate prediction when the button is clicked
if st.button("Predict"):
    classification_threshold = 0.45

    # Calculate purchase probability
    proba = model.predict_proba(input_data)[0][1]

    st.subheader("Prediction Result:")

    # Display prediction based on the classification threshold
    if proba >= classification_threshold:
        st.success(f"Likely to purchase the Wellness Tourism Package (probability: {proba:.2%})")
    else:
        st.warning(f"Unlikely to purchase the Wellness Tourism Package (probability: {proba:.2%})")
