import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
import joblib

# 1. Generate Synthetic Data (Replace this with pd.read_csv('your_data.csv') for real data)
# We assume the relationship: Solar Power depends on Temperature, Humidity, Wind, and Irradiance
np.random.seed(42)
n_samples = 1000

data = {
    'Temperature': np.random.uniform(20, 40, n_samples),      # degrees Celsius
    'Humidity': np.random.uniform(30, 90, n_samples),         # percentage
    'WindSpeed': np.random.uniform(0, 20, n_samples),         # km/h
    'SolarIrradiance': np.random.uniform(0, 1000, n_samples)  # W/m^2
}

df = pd.DataFrame(data)

# Simulate Power Generation (Target Variable)
# Formula: Irradiance is the main driver; Temp decreases efficiency slightly; Humidity scatters light
df['PowerGenerated'] = (
    (df['SolarIrradiance'] * 0.5) + 
    (df['Temperature'] * 1.5) - 
    (df['Humidity'] * 0.2) - 
    (df['WindSpeed'] * 0.1)
) + np.random.normal(0, 10, n_samples) # Add noise

# 2. Split Data
X = df[['Temperature', 'Humidity', 'WindSpeed', 'SolarIrradiance']]
y = df['PowerGenerated']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 3. Train Model (Random Forest is robust for this)
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# 4. Evaluate
predictions = model.predict(X_test)
print(f"Model Trained. MAE: {mean_absolute_error(y_test, predictions):.2f} Watts")

# 5. Save the Model
joblib.dump(model, 'solar_model.pkl')
print("Model saved as 'solar_model.pkl'")