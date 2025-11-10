import streamlit as st
import numpy as np
import joblib

# Load model
model = joblib.load('models/crop_recommendation.pkl')

st.set_page_config(page_title="Crop Recommender", layout="centered")
st.title("🌾 Crop Recommendation System")

st.write("Enter the soil and environment values below:")

N = st.number_input("Nitrogen (N)", 0, 200, 90)
P = st.number_input("Phosphorus (P)", 0, 200, 42)
K = st.number_input("Potassium (K)", 0, 200, 43)
temperature = st.number_input("Temperature (°C)", 0.0, 50.0, 26.0)
humidity = st.number_input("Humidity (%)", 0.0, 100.0, 50.0)
ph = st.number_input("pH Value", 0.0, 14.0, 6.5)
rainfall = st.number_input("Rainfall (mm)", 0.0, 400.0, 200.0)

if st.button("Predict Crop"):
    input_data = np.array([[N, P, K, temperature, humidity, ph, rainfall]])
    pred = model.predict(input_data)
    st.success(f"🌱 Recommended Crop: **{pred[0]}**")