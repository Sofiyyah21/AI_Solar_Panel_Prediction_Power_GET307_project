import streamlit as st
import pandas as pd
import joblib

# 1. Load the trained model
model = joblib.load('solar_model.pkl')

# 2. App Title and Description
st.title("☀️ Solar Power Generation Predictor")
st.write("Enter current weather conditions to predict solar energy output.")

# 3. Create Input Fields for the User
col1, col2 = st.columns(2)

with col1:
    temp = st.number_input("Temperature (°C)", min_value=-10.0, max_value=60.0, value=25.0)
    humidity = st.number_input("Humidity (%)", min_value=0.0, max_value=100.0, value=50.0)

with col2:
    wind = st.number_input("Wind Speed (km/h)", min_value=0.0, max_value=100.0, value=10.0)
    irradiance = st.number_input("Solar Irradiance (W/m²)", min_value=0.0, max_value=1400.0, value=800.0)

# 4. Prediction Logic
if st.button("Predict Power Output"):
    # Create a dataframe matching the training input
    input_data = pd.DataFrame({
        'Temperature': [temp],
        'Humidity': [humidity],
        'WindSpeed': [wind],
        'SolarIrradiance': [irradiance]
    })
    
    # Make prediction
    prediction = model.predict(input_data)[0]
    
    # Display Result
    st.success(f"Estimated Power Generation: {prediction:.2f} Watts")
    
    # Visual gauge (optional simple bar)
    st.progress(min(prediction/1000, 1.0)) # Assuming max power is roughly 1000W for scale