import pandas as pd
import joblib
import os
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.preprocessing import LabelEncoder

# =========================
# 1. Load Dataset
# =========================
file_path = "crack_bacteria_strength_dataset_augmented.xlsx"
df = pd.read_excel(file_path)

# Create a folder to save models
os.makedirs("models", exist_ok=True)

# Store encoders if categorical columns exist
encoders = {}

# =========================
# 2. Loop over each column
# =========================
for target_col in df.columns:
    print(f"\n🔹 Training model for target: {target_col}")

    # Define X (inputs) and y (target)
    X = df.drop(columns=[target_col])
    y = df[target_col]

    # Encode categorical target if needed
    if y.dtype == "object":
        le = LabelEncoder()
        y = le.fit_transform(y)
        encoders[target_col] = le
        model = RandomForestClassifier(n_estimators=200, random_state=42)
    else:
        model = RandomForestRegressor(n_estimators=200, random_state=42)

    # Encode categorical features in X
    X = X.copy()
    for col in X.select_dtypes(include=["object"]).columns:
        le_x = LabelEncoder()
        X[col] = le_x.fit_transform(X[col])
        encoders[col] = le_x

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Train model
    model.fit(X_train, y_train)

    # Save model
    model_filename = f"models/{target_col}_model.pkl"
    joblib.dump(model, model_filename)
    print(f"✅ Saved {target_col} model → {model_filename}")

# Save encoders
joblib.dump(encoders, "models/encoders.pkl")
print("\n🎉 Training complete. All models and encoders saved in 'models/' folder.")
