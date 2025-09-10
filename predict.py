import pandas as pd
import joblib

# 1. Load Models

clf_species = joblib.load("species_model.pkl")
reg_conc = joblib.load("concentration_model.pkl")
reg_age = joblib.load("age_model.pkl")
le = joblib.load("species_label_encoder.pkl")

# 2. User Input

# You can change these values anytime OR make them interactive with input()
init_crack = float(input("Enter Initial Crack Width (mm): "))
final_crack = float(input("Enter Final Crack Width (mm): "))
healing_eff = float(input("Enter Healing Efficiency (%): "))

# Format input
new_sample = pd.DataFrame({
    'Initial Crack Width (mm)': [init_crack],
    'Final Crack Width (mm)': [final_crack],
    'Healing Efficiency (%)': [healing_eff]
})


# Predict Species
pred_species = clf_species.predict(new_sample)
species_name = le.inverse_transform(pred_species)[0]

# Predict Concentration
pred_conc = reg_conc.predict(new_sample)[0]

# Predict Age
pred_age = reg_age.predict(new_sample)[0]


# 4. Results
print("\n🔎 Prediction Results")
print(f"Predicted Species        : {species_name}")
print(f"Predicted Concentration  : {pred_conc:.2f} cells/ml")
print(f"Predicted Age            : {pred_age:.1f} days")
