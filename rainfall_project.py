# ==============================
# 1. Import Libraries
# ==============================

# Data handling
import pandas as pd
import numpy as np

# Visualization (for feature importance)
import matplotlib.pyplot as plt
import seaborn as sns

# Ignore warnings
import warnings
warnings.filterwarnings("ignore")

# ==============================
# 2. Load Dataset
# ==============================

df = pd.read_csv("data/weatherAUS_rainfall_prediction_dataset_cleaned.csv")

print("First 5 rows of dataset:")
print(df.head())

print("\nDataset Info:")
print(df.info())

print("\nBasic Statistics:")
print(df.describe())

print("\nMissing Values:")
print(df.isnull().sum())

# ==============================
# 3. Data Preprocessing
# ==============================

# Convert Date column to datetime
df['Date'] = pd.to_datetime(df['Date'])

# Select features
features = [
    'MinTemp','MaxTemp','Humidity9am','Humidity3pm',
    'Pressure9am','Pressure3pm','WindSpeed9am','WindSpeed3pm',
    'Temp9am','Temp3pm','Location','RainToday'
]

target = 'Rainfall'

X = df[features]
y = df[target]

# Encode Location column
X = pd.get_dummies(X, columns=['Location'], drop_first=True)

# Convert RainToday Yes/No to 1/0
X['RainToday'] = X['RainToday'].map({'Yes':1,'No':0})

print("\nFeature matrix shape:", X.shape)
print("Target vector shape:", y.shape)

# ==============================
# 4. Train-Test Split
# ==============================

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

print("\nTraining samples:", X_train.shape[0])
print("Testing samples:", X_test.shape[0])

# ==============================
# 5. Train Random Forest Model
# ==============================

# from sklearn.ensemble import RandomForestRegressor

# rf_model = RandomForestRegressor(
#     n_estimators=50,   # fewer trees = faster
#     max_depth=10,      # limit depth
#     random_state=42,
#     n_jobs=1           # safe if other models running
# )

# print("\nTraining Random Forest model...")
# rf_model.fit(X_train, y_train)
# print("Training completed!")

from xgboost import XGBRegressor

from xgboost import XGBRegressor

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

print("\nTraining XGBoost model...")
model.fit(X_train, y_train)

print("Training completed!")

y_pred = model.predict(X_test)

# ==============================
# 6. Model Testing
# ==============================

from sklearn.metrics import mean_squared_error, r2_score

y_pred = model.predict(X_test)

mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\nModel Performance")
print("Mean Squared Error:", mse)
print("R² Score:", r2)

# ==============================
# 7. Feature Importance
# ==============================

importance = pd.Series(
    model.feature_importances_,
    index=X.columns
).sort_values(ascending=False)

print("\nTop 10 Important Features:")
print(importance.head(10))

# Plot feature importance
plt.figure(figsize=(10,6))
importance.head(10).plot(kind='bar')
plt.title("Top 10 Feature Importance")
plt.xlabel("Features")
plt.ylabel("Importance")
plt.tight_layout()
plt.show()

# ==============================
# 8. Time-Series CSV
# ==============================

time_series_df = df.groupby(
    [pd.Grouper(key='Date', freq='M'), 'Location']
)['Rainfall'].mean().reset_index()

time_series_df.to_csv('data/time_series_rainfall.csv', index=False)

print("\nTime-series CSV saved: data/time_series_rainfall.csv")

# ==============================
# 9. Geospatial CSV
# ==============================

geo_df = df.groupby('Location')['Rainfall'].mean().reset_index()

geo_df.to_csv('data/geospatial_rainfall.csv', index=False)

print("Geospatial CSV saved: data/geospatial_rainfall.csv")

# ==============================
# 10. Predictions CSV
# ==============================

test_df = X_test.copy()

# Add actual rainfall
test_df['ActualRainfall'] = y_test.values

# Add predicted rainfall
test_df['PredictedRainfall'] = y_pred

# Add Date and Location
test_df['Date'] = df.loc[y_test.index, 'Date'].values
test_df['Location'] = df.loc[y_test.index, 'Location'].values

# Select only first 500 rows
test_df_small = test_df.head(500)

# Save predictions
test_df_small.to_csv('data/predictions_rainfall(2).csv', index=False)

print("Predictions CSV saved: data/predictions_rainfall.csv")

print("\nAll outputs generated successfully!")