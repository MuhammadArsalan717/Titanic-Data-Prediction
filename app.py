import streamlit as st
import pickle
import pandas as pd

# Load trained model
with open("titanic_model.pkl", "rb") as file:
    model = pickle.load(file)

st.title("Titanic Survival Prediction")

st.write("Welcome to Titanic Prediction App!")
