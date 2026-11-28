
import streamlit as st
import pandas as pd
import joblib

# Load trained model
model = joblib.load("titanic_model.pkl")

# App title
st.title("🚢 Titanic Survival Prediction")

st.write("Welcome to Titanic Prediction App!")

st.subheader("Enter Passenger Information")

# Passenger inputs
pclass = st.selectbox("Passenger Class", [1, 2, 3])
sex = st.selectbox("Gender", ["male", "female"])
age = st.number_input("Age", min_value=0.0, max_value=100.0, value=25.0)
sibsp = st.number_input("Siblings / Spouses", min_value=0, max_value=10, value=0)
parch = st.number_input("Parents / Children", min_value=0, max_value=10, value=0)
fare = st.number_input("Ticket Fare", min_value=0.0, value=30.0)
embarked = st.selectbox("Boarding Port", ["S", "C", "Q"])

title = st.selectbox(
    "Passenger Title",
    ["Mr", "Mrs", "Miss", "Master", "Dr", "Rev", "Other"]
)

deck = st.selectbox(
    "Cabin Deck",
    ["Unknown", "A", "B", "C", "D", "E", "F", "G", "T"]
)

ticket_prefix = st.text_input("Ticket Prefix", value="NUMERIC")

# Prediction button
if st.button("Predict Survival"):

    family_size = sibsp + parch + 1
    is_alone = 1 if family_size == 1 else 0
    fare_per_person = fare / family_size

    input_data = pd.DataFrame([{
        "Pclass": pclass,
        "Sex": sex,
        "Age": age,
        "SibSp": sibsp,
        "Parch": parch,
        "Fare": fare,
        "Embarked": embarked,
        "Family_Size": family_size,
        "Is_Alone": is_alone,
        "Title": title,
        "Deck": deck,
        "Fare_Per_Person": fare_per_person,
        "Ticket_Prefix": ticket_prefix.strip().upper()
    }])

    prediction = model.predict(input_data)[0]

    st.subheader("Prediction Result")

    if prediction == 1:
        st.success("🎉 Passenger is predicted to SURVIVE!")
    else:
        st.error("Passenger is predicted NOT TO SURVIVE.")

    probabilities = model.predict_proba(input_data)[0]

    st.write(f"Survival Probability: {probabilities[1] * 100:.2f}%")
    st.write(f"Non-Survival Probability: {probabilities[0] * 100:.2f}%")

