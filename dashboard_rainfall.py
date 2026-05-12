import streamlit as st
import pandas as pd
import numpy as np
import xgboost as xgb
import os
import json
from sklearn.metrics import r2_score, mean_squared_error

st.set_page_config(page_title="Rainfall Prediction System", layout="wide")

st.title("🌦️ Smart Rainfall Prediction & Analytics Dashboard")

# =========================
# LOAD MODEL
# =========================
model = xgb.XGBRegressor()
model.load_model("models/rainfall_model.json")

# =========================
# LOAD TRAINING COLUMNS (IMPORTANT FIX)
# =========================
with open("models/columns.json", "r") as f:
    model_columns = json.load(f)

# Extract location names for dropdown
location_cols = [col for col in model_columns if col.startswith("Location_")]
location_names = [col.replace("Location_", "") for col in location_cols]

# =========================
# INPUT SECTION
# =========================
st.header("🔮 Predict Rainfall")

col1, col2 = st.columns(2)

with col1:
    MinTemp = st.number_input("Min Temp", 0.0, 50.0, 15.0)
    MaxTemp = st.number_input("Max Temp", 0.0, 50.0, 28.0)
    Humidity9am = st.number_input("Humidity 9am", 0, 100, 60)
    Humidity3pm = st.number_input("Humidity 3pm", 0, 100, 55)
    Pressure9am = st.number_input("Pressure 9am", 900, 1100, 1012)

with col2:
    Pressure3pm = st.number_input("Pressure 3pm", 900, 1100, 1010)
    WindSpeed9am = st.number_input("Wind Speed 9am", 0, 100, 15)
    WindSpeed3pm = st.number_input("Wind Speed 3pm", 0, 100, 12)
    Temp9am = st.number_input("Temp 9am", 0.0, 50.0, 20.0)
    Temp3pm = st.number_input("Temp 3pm", 0.0, 50.0, 25.0)

RainToday = st.selectbox("Rain Today?", ["No", "Yes"])
RainToday_val = 1 if RainToday == "Yes" else 0

Location_name = st.selectbox("Location", location_names)

# =========================
# PREPARE INPUT (FIXED)
# =========================
input_df = pd.DataFrame(columns=model_columns)
input_df.loc[0] = 0  # initialize all to 0

# Fill numeric values
input_df.at[0, 'MinTemp'] = MinTemp
input_df.at[0, 'MaxTemp'] = MaxTemp
input_df.at[0, 'Humidity9am'] = Humidity9am
input_df.at[0, 'Humidity3pm'] = Humidity3pm
input_df.at[0, 'Pressure9am'] = Pressure9am
input_df.at[0, 'Pressure3pm'] = Pressure3pm
input_df.at[0, 'WindSpeed9am'] = WindSpeed9am
input_df.at[0, 'WindSpeed3pm'] = WindSpeed3pm
input_df.at[0, 'Temp9am'] = Temp9am
input_df.at[0, 'Temp3pm'] = Temp3pm
input_df.at[0, 'RainToday'] = RainToday_val

# Set selected location
loc_col = f"Location_{Location_name}"
if loc_col in input_df.columns:
    input_df.at[0, loc_col] = 1

# =========================
# PREDICTION
# =========================
if st.button("Predict"):
    pred = model.predict(input_df)[0]
    st.success(f"🌧️ Predicted Rainfall: {pred:.2f} mm")

# =========================
# TIME SERIES
# =========================
st.header("📈 Time-Series Rainfall")

ts_df = pd.read_csv("data/time_series_rainfall.csv")
ts_df['Date'] = pd.to_datetime(ts_df['Date'])

loc = st.selectbox("Select Location for Trend", ts_df['Location'].unique())

filtered = ts_df[ts_df['Location'] == loc]
st.line_chart(filtered.set_index('Date')['Rainfall'])

# =========================
# GEOSPATIAL
# =========================
st.header("🌍 Rainfall by Location")

geo_df = pd.read_csv("data/geospatial_rainfall.csv")
st.bar_chart(geo_df.set_index('Location'))

# =========================
# ACTUAL VS PREDICTED
# =========================
st.header("📊 Actual vs Predicted")

pred_df = pd.read_csv("data/predictions_rainfall.csv")
st.line_chart(pred_df[['ActualRainfall', 'PredictedRainfall']].head(100))

# =========================
# MODEL PERFORMANCE
# =========================
st.header("📉 Model Performance")

r2 = r2_score(pred_df['ActualRainfall'], pred_df['PredictedRainfall'])
mse = mean_squared_error(pred_df['ActualRainfall'], pred_df['PredictedRainfall'])

col1, col2 = st.columns(2)

with col1:
    st.metric("R² Score", f"{r2:.2f}")

with col2:
    st.metric("MSE", f"{mse:.2f}")

# =========================
# LOSS CURVE
# =========================
st.header("📉 Training Loss Over Iterations")

if os.path.exists("data/loss_curve.csv"):
    loss_df = pd.read_csv("data/loss_curve.csv")
    st.line_chart(loss_df)
else:
    st.warning("Loss curve not available. Run training again.")

# =========================
# PROJECT INFO
# =========================
st.header("⚙️ System Information")

st.subheader("MLflow")
st.write("✔ Tracks experiments, parameters, and metrics")

st.subheader("DVC")
st.write("✔ Version controls datasets and models")

st.subheader("CI/CD")
st.write("✔ Automated pipeline using GitHub Actions")