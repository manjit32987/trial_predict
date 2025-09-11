import streamlit as st
import pandas as pd
import joblib
import os
import matplotlib.pyplot as plt

# =========================
# 1. Load Encoders & Models
# =========================
encoders = joblib.load("models/encoders.pkl")
model_files = [f for f in os.listdir("models") if f.endswith("_model.pkl")]

# Available columns
all_targets = [f.replace("_model.pkl", "") for f in model_files]

st.title("🧠 Crack Healing Prediction App")
st.write("Choose input features → get predictions for all the remaining columns")

# =========================
# 2. Select Input Columns
# =========================
input_cols = st.multiselect("Select input features", all_targets)

if input_cols:
    output_cols = [col for col in all_targets if col not in input_cols]
    st.success(f"✅ You chose {input_cols} as input")
    st.info(f"🎯 The model will predict {output_cols} as output")

    # =========================
    # 3. Collect Input Values
    # =========================
    user_input = {}
    st.write("### Enter Input Values")
    for col in input_cols:
        if col in encoders:  # categorical
            val = st.selectbox(f"Select {col}", encoders[col].classes_)
            user_input[col] = encoders[col].transform([val])[0]
        else:  # numeric
            val = st.number_input(
                f"Enter {col}",
                value=0.0,
                step=0.1
            )
            user_input[col] = val

    sample = pd.DataFrame([user_input])

    # =========================
    # 4. Predict Outputs
    # =========================
    if st.button("🔮 Predict"):
        predictions = {}
        st.write("## 🔎 Prediction Results")

        for target_col in output_cols:
            model_path = f"models/{target_col}_model.pkl"
            model = joblib.load(model_path)

            # Predict
            pred = model.predict(sample)[0]

            # For categorical output → show probabilities
            if target_col in encoders:
                probas = model.predict_proba(sample)[0]
                classes = encoders[target_col].classes_

                # Decode categorical prediction
                pred = encoders[target_col].inverse_transform([int(pred)])[0]
                predictions[target_col] = pred

                # Plot probabilities
                st.subheader(f"{target_col} Prediction")
                fig, ax = plt.subplots()
                ax.bar(classes, probas)
                ax.set_ylabel("Probability")
                ax.set_title(f"Prediction Confidence for {target_col}")
                st.pyplot(fig)

            else:  # Numeric output
                predictions[target_col] = pred

                # Plot bar graph for numeric output
                st.subheader(f"{target_col} Prediction")
                fig, ax = plt.subplots()
                ax.bar([target_col], [pred], color="skyblue")
                ax.set_ylabel("Predicted Value")
                ax.set_title(f"Predicted {target_col}")
                st.pyplot(fig)

        # =========================
        # 5. Show Final Results
        # =========================
        st.write("### 📊 Final Predicted Values")
        st.write(pd.DataFrame([predictions]))
