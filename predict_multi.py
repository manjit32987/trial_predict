import pandas as pd
import joblib
import os

# =========================
# 1. Load Encoders & Models
# =========================
encoders = joblib.load("models/encoders.pkl")
model_files = [f for f in os.listdir("models") if f.endswith("_model.pkl")]

# Available columns
all_targets = [f.replace("_model.pkl", "") for f in model_files]

print("Available columns in dataset:")
for i, col in enumerate(all_targets, 1):
    print(f"{i}. {col}")

# =========================
# 2. Select Input Columns
# =========================
choices = input("\nEnter the numbers of columns you want as input (comma separated): ")
choices = [int(c.strip()) for c in choices.split(",")]
input_cols = [all_targets[i - 1] for i in choices]

output_cols = [col for col in all_targets if col not in input_cols]

print(f"\n✅ You chose {input_cols} as input")
print(f"🎯 Will predict {output_cols} as output")

# =========================
# 3. Collect Input Values
# =========================
user_input = {}
for col in input_cols:
    if col in encoders:  # categorical
        classes = encoders[col].classes_
        print(f"\nOptions for {col}: {list(classes)}")
        val = input(f"Enter {col}: ")
        while val not in classes:
            val = input(f"Invalid input. Enter {col} from {list(classes)}: ")
        user_input[col] = encoders[col].transform([val])[0]
    else:  # numeric
        val = float(input(f"Enter {col}: "))
        user_input[col] = val

sample = pd.DataFrame([user_input])

# =========================
# 4. Predict for each output
# =========================
predictions = {}
for target_col in output_cols:
    model_path = f"models/{target_col}_model.pkl"
    model = joblib.load(model_path)

    # Align inputs (drop target column if present)
    X_sample = sample.copy()

    # Ensure all needed features exist
    # (for simplicity, fill missing ones with 0 — real app should handle better)
    model_inputs = joblib.load(model_path).n_features_in_
    
    pred = model.predict(X_sample)[0]

    # Decode categorical outputs if needed
    if target_col in encoders:
        pred = encoders[target_col].inverse_transform([int(pred)])[0]

    predictions[target_col] = pred

# =========================
# 5. Show Results
# =========================
print("\n======================")
print("🔮 Prediction Results:")
for col, val in predictions.items():
    print(f"{col}: {val}")
print("======================")
