import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, mean_absolute_error, r2_score


# 1. Load Dataset
file_path = "crack_bacteria_strength_dataset_augmented.xlsx"
data = pd.read_excel(file_path, sheet_name="Sheet1")

# 2. Define Features & Targets
X = data[['Initial Crack Width (mm)', 'Final Crack Width (mm)', 'Healing Efficiency (%)']]

y_species = data['Species']
y_concentration = data['Concentration (cells/ml)']
y_age = data['Age (days)']

# Encode Species (text → numbers)
le = LabelEncoder()
y_species_encoded = le.fit_transform(y_species)

# 3. Split Dataset
X_train, X_test, ys_train, ys_test, yc_train, yc_test, ya_train, ya_test = train_test_split(
    X, y_species_encoded, y_concentration, y_age, test_size=0.2, random_state=42
)


# Species Classifier
clf_species = RandomForestClassifier(n_estimators=100, random_state=42)
clf_species.fit(X_train, ys_train)

# Concentration Regressor
reg_conc = RandomForestRegressor(n_estimators=100, random_state=42)
reg_conc.fit(X_train, yc_train)

# Age Regressor
reg_age = RandomForestRegressor(n_estimators=100, random_state=42)
reg_age.fit(X_train, ya_train)

# Species Accuracy
y_pred_species = clf_species.predict(X_test)
print("Species Classification Report:\n", classification_report(ys_test, y_pred_species))
print("Species Accuracy:", accuracy_score(ys_test, y_pred_species))

# Concentration Performance
y_pred_conc = reg_conc.predict(X_test)
print("\nConcentration MAE:", mean_absolute_error(yc_test, y_pred_conc))
print("Concentration R²:", r2_score(yc_test, y_pred_conc))

# Age Performance
y_pred_age = reg_age.predict(X_test)
print("\nAge MAE:", mean_absolute_error(ya_test, y_pred_age))
print("Age R²:", r2_score(ya_test, y_pred_age))

#save model
joblib.dump(clf_species, "species_model.pkl")
joblib.dump(reg_conc, "concentration_model.pkl")
joblib.dump(reg_age, "age_model.pkl")
joblib.dump(le, "species_label_encoder.pkl")

print("\n✅ Training completed. Models saved!")
