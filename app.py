import streamlit as st
import numpy as np
import pandas as pd
from tensorflow.keras.models import load_model
import joblib


@st.cache_resource
def load_artifacts():
    model = load_model("model.h5")
    scaler = joblib.load("scaler.pkl")  
    encoder = joblib.load("encoder.pkl")
    return model, scaler, encoder

model, scaler, encoder = load_artifacts()

st.set_page_config(page_title="Iris Flower Classifier", layout="centered")

st.title("🌸 Iris Flower Deep Learning Classifier")
st.write("Enter flower measurements and the model will predict the species.")

st.divider()


col1, col2 = st.columns(2)

with col1:
    sepal_length = st.number_input("Sepal Length", min_value=0.0, step=0.1)
    petal_length = st.number_input("Petal Length", min_value=0.0, step=0.1)

with col2:
    sepal_width = st.number_input("Sepal Width", min_value=0.0, step=0.1)
    petal_width = st.number_input("Petal Width", min_value=0.0, step=0.1)

if st.button("Predict", use_container_width=True):

    features = np.array([[sepal_length, sepal_width, petal_length, petal_width]])

    
    features_scaled = scaler.transform(features)

    prediction = model.predict(features_scaled)

    predicted_index = np.argmax(prediction)
    confidence = np.max(prediction)

    predicted_label = encoder.inverse_transform([predicted_index])[0]

    st.success(f"Prediction: **{predicted_label}**")
    st.progress(float(confidence))
    st.write(f"Confidence: **{confidence*100:.2f}%**")


