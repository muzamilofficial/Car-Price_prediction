import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestRegressor
import pickle
import os
import numpy as np

# --- Configuration ---
CSV_FILE = "Clean_Data_pakwheels.csv"
MODEL_FILE = "price_model.pkl"

# Features used for training (based on your original logic and CSV)
features = [
    "Company Name", "Model Name", "Model Year", "Mileage", "Engine Type",
    "Engine Capacity", "Color", "Body Type", "Transmission Type",
    "Location", "Assembly", "Registration Status" # Added features from the CSV snippet
]

print(f"Loading data from '{CSV_FILE}'...")
try:
    df = pd.read_csv(CSV_FILE)
except FileNotFoundError:
    print(f"Error: '{CSV_FILE}' not found. Please ensure it is in the same directory.")
    exit()

# Clean up/prepare data before training
df.dropna(inplace=True) # Simple missing data handling
df = df[(df['Price'] > 0)] # Remove zero price entries

X = df[features]
y = df["Price"]

# --- 1. Encode text columns and save encoders ---
print("Encoding categorical features...")
encoders = {}
for col in X.select_dtypes(include="object").columns:
    enc = LabelEncoder()
    # Fit on all unique values from the column
    X[col] = enc.fit_transform(X[col].astype(str))
    encoders[col] = enc

# --- 2. Train Model ---
print("Training RandomForestRegressor model...")
# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train model
model = RandomForestRegressor(random_state=42)
model.fit(X_train, y_train)

# --- 3. Save Model + Encoders ---
with open(MODEL_FILE, "wb") as f:
    pickle.dump({"model": model, "encoders": encoders, "features": features}, f)

print(f"\nModel and encoders saved successfully as '{MODEL_FILE}'.")
print("You can now run 'python app.py'")