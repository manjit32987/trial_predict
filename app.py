import streamlit as st
import pandas as pd
import joblib

# Load trained models
clf_species = joblib.load("species_model.pkl")
reg_conc = joblib.load("concentration_model.pkl")
reg_age = joblib.load("age_model.pkl")
le = joblib.load("species_label_encoder.pkl")

# Streamlit UI
st.set_page_config(page_title="Concrete Healing Predictor", layout="centered")

st.title("🧪 Concrete Crack Healing Predictor")

st.markdown("""
Enter the crack details below and get predictions for:
- **Species**
- **Concentration**
- **Age of Specimen**
""")

# Inputs
init_crack = st.number_input("Initial Crack Width (mm)", min_value=0.0, max_value=10.0, value=0.7, step=0.1)
final_crack = st.number_input("Final Crack Width (mm)", min_value=0.0, max_value=10.0, value=0.3, step=0.1)
healing_eff = st.number_input("Healing Efficiency (%)", min_value=0.0, max_value=100.0, value=65.0, step=1.0)

if st.button("🔍 Predict"):
    # Format input
    new_sample = pd.DataFrame({
        'Initial Crack Width (mm)': [init_crack],
        'Final Crack Width (mm)': [final_crack],
        'Healing Efficiency (%)': [healing_eff]
    })

    # Predictions
    pred_species = clf_species.predict(new_sample)
    species_name = le.inverse_transform(pred_species)[0]
    pred_conc = reg_conc.predict(new_sample)[0]
    pred_age = reg_age.predict(new_sample)[0]

    # Results
    st.success(f"✅ Predicted Species: **{species_name}**")
    st.info(f"📊 Predicted Concentration: **{pred_conc:.2f} cells/ml**")
    st.warning(f"⏳ Predicted Age: **{pred_age:.1f} days**")
