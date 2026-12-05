
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

st.set_page_config(
    page_title="Titanic Survival Predictor",
    page_icon="🚢",
    layout="centered"
)

FEATURES = ["pclass", "sex", "age", "fare"]

@st.cache_resource
def load_model():
    return joblib.load("model.joblib")

st.title("🚢 Titanic Survival Predictor")
st.subheader("Machine Learning Prediction App")

st.write(
    "Enter passenger details below to estimate "
    "the survival probability using a Decision Tree model."
)

st.divider()

st.header("Passenger Details")

pclass = st.selectbox(
    "Ticket Class",
    [1, 2, 3]
)

sex = st.radio(
    "Sex",
    ["Female", "Male"],
    horizontal=True
)

age = st.slider(
    "Passenger Age",
    min_value=1,
    max_value=80,
    value=30
)

fare = st.slider(
    "Ticket Fare",
    min_value=0,
    max_value=500,
    value=30
)

if st.button("Predict Survival", type="primary"):

    try:
        if not Path("model.joblib").exists():
            st.error("Model file is missing. Please add model.joblib.")
            st.stop()

        model = load_model()

        sex_value = 1 if sex == "Female" else 0

        input_data = pd.DataFrame(
            [[pclass, sex_value, age, fare]],
            columns=FEATURES
        )

        probability = model.predict_proba(input_data)[0][1]
        prediction = model.predict(input_data)[0]

        st.divider()
        st.header("Prediction Result")

        st.metric(
            "Estimated Survival Probability",
            f"{probability:.1%}"
        )

        if prediction == 1:
            st.success("Model Prediction: Survived")
        else:
            st.warning("Model Prediction: Not Survived")

        st.progress(float(probability))

    except FileNotFoundError:
        st.error("Model file not found. Please check your project folder.")

    except Exception:
        st.error("Unable to generate prediction. Please check the input and model.")

st.divider()

st.caption(
    "Educational machine learning project using the historical Titanic dataset. "
    "This prediction is not a real-world assessment."
)
