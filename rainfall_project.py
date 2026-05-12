# ==============================
# 1. Import Libraries
# ==============================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
from xgboost import XGBRegressor

import mlflow
import mlflow.sklearn

mlflow.set_tracking_uri("file:./mlruns")
mlflow.set_experiment("Rainfall Prediction")

# ==============================
# 2. Load Dataset
# ==============================
df = pd.read_csv("data/weatherAUS_rainfall_prediction_dataset_cleaned.csv")

# ==============================
# 3. Data Preprocessing
# ==============================
df['Date'] = pd.to_datetime(df['Date'])

features = [
    'MinTemp','MaxTemp','Humidity9am','Humidity3pm',
    'Pressure9am','Pressure3pm','WindSpeed9am','WindSpeed3pm',
    'Temp9am','Temp3pm','Location','RainToday'
]
target = 'Rainfall'

X = df[features]
y = df[target]

X = pd.get_dummies(X, columns=['Location'], drop_first=True)
import json

with open("models/columns.json", "w") as f:
    json.dump(list(X.columns), f)
X['RainToday'] = X['RainToday'].map({'Yes':1,'No':0})

# ==============================
# 4. Train-Test Split
# ==============================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ==============================
# 5. MLflow Experiment & Training
# ==============================
with mlflow.start_run():
    
    # Initialize model
    model = XGBRegressor(
        n_estimators=800,
        learning_rate=0.05,
        max_depth=8,
        subsample=0.9,
        colsample_bytree=0.9,
        gamma=0.1,
        reg_lambda=1,
        random_state=42,
        n_jobs=-1
    )
    
    # Train
    model.fit(
        X_train, y_train,
        eval_set=[(X_train, y_train), (X_test, y_test)],
        verbose=False
    )

    # ==============================
    # Save Loss Curve (Epoch-wise)
    # ==============================
    results = model.evals_result()

    train_loss = results['validation_0']['rmse']
    val_loss = results['validation_1']['rmse']

    loss_df = pd.DataFrame({
        "Train Loss": train_loss,
        "Validation Loss": val_loss
    })

    loss_df.to_csv("data/loss_curve.csv", index=False)
    
    # Predict
    y_pred = model.predict(X_test)
    
    # Metrics
    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    
    # Log params and metrics
    mlflow.log_param("n_estimators", 800)
    mlflow.log_param("learning_rate", 0.05)
    mlflow.log_param("max_depth", 8)
    mlflow.log_metric("MSE", mse)
    mlflow.log_metric("R2", r2)
    
    # Log model
    mlflow.sklearn.log_model(model, "xgboost_rainfall_model")
    
    print(f"MLflow run complete. MSE={mse}, R2={r2}")

    

# After training your model (let’s say it’s called 'model')
import os

# Make sure models folder exists
os.makedirs('models', exist_ok=True)

# Save XGBoost model
model.save_model('models/rainfall_model.json')

# ==============================
# 6. Feature Importance Visualization
# ==============================
importance = pd.Series(model.feature_importances_, index=X.columns).sort_values(ascending=False)
plt.figure(figsize=(10,6))
importance.head(10).plot(kind='bar')
plt.title("Top 10 Feature Importance")
plt.xlabel("Features")
plt.ylabel("Importance")
plt.tight_layout()
plt.show()

# ==============================
# 7. Save Outputs (DVC-tracked)
# ==============================
# Time-series CSV
time_series_df = df.groupby([pd.Grouper(key='Date', freq='M'), 'Location'])['Rainfall'].mean().reset_index()
time_series_df.to_csv('data/time_series_rainfall.csv', index=False)

# Geospatial CSV
geo_df = df.groupby('Location')['Rainfall'].mean().reset_index()
geo_df.to_csv('data/geospatial_rainfall.csv', index=False)

# Predictions CSV
predictions_df = X_test.copy()
predictions_df['ActualRainfall'] = y_test.values
predictions_df['PredictedRainfall'] = y_pred
predictions_df['Date'] = df.loc[y_test.index, 'Date'].values
predictions_df['Location'] = df.loc[y_test.index, 'Location'].values
predictions_df.to_csv("data/predictions_rainfall.csv", index=False)

print("\nAll outputs saved and experiment tracked successfully!")