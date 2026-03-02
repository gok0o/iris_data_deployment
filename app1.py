# app.py
import streamlit as st
import pickle
import numpy as np

# Load trained model (file is in project root)
with open("../iris_model.pkl", "rb") as f:
    model = pickle.load(f)

st.title("🌸 Iris Flower Classifier")
st.write("Enter flower measurements to predict the species.")

# Input fields
sepal_length = st.number_input("Sepal Length (cm)", min_value=0.0, max_value=10.0, step=0.1)
sepal_width = st.number_input("Sepal Width (cm)", min_value=0.0, max_value=10.0, step=0.1)
petal_length = st.number_input("Petal Length (cm)", min_value=0.0, max_value=10.0, step=0.1)
petal_width = st.number_input("Petal Width (cm)", min_value=0.0, max_value=10.0, step=0.1)

# Prediction
if st.button("Predict"):
    features = np.array([[sepal_length, sepal_width, petal_length, petal_width]])
    prediction = model.predict(features)[0]
    species = ["Setosa", "Versicolor", "Virginica"]
    st.success(f"Predicted Species: {species[prediction]}")
