

import streamlit as st
import pandas as pd
import joblib
import plotly.express as px
import os

# ---------------- PAGE SETTINGS ----------------
st.set_page_config(
    page_title="Titanic 3D Dashboard",
    page_icon="🚢",
    layout="wide"
)

# ---------------- 3D STYLE DESIGN ----------------
st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #080d1c, #151b35, #24163d);
    color: white;
}
h1, h2, h3, p, label {
    color: white !important;
}
[data-testid="stMetric"] {
    background: linear-gradient(135deg, #202c50, #35245b);
    padding: 22px;
    border-radius: 16px;
    border: 1px solid #6578c8;
    box-shadow: 0 8px 25px rgba(0,0,0,0.4);
}
.stButton > button {
    background: linear-gradient(90deg, #6555e8, #00b8d9);
    color: white;
    border: none;
    border-radius: 10px;
    padding: 10px 25px;
}
</style>
""", unsafe_allow_html=True)

# ---------------- LOAD MODEL ----------------
@st.cache_resource
def load_model():
    return joblib.load("titanic_model.pkl")

model = load_model()

# ---------------- LOAD DATASET ----------------
@st.cache_data
def load_data():
    return pd.read_csv("Titanic-Dataset.csv")

df = None

if os.path.exists("Titanic-Dataset.csv"):
    df = load_data()

# ---------------- SIDEBAR ----------------
st.sidebar.title("🚢 Titanic Project")

page = st.sidebar.radio(
    "Dashboard Navigation",
    ["Overview", "3D Visualization", "Survival Analysis", "Prediction"]
)

st.title("🚢 TITANIC SURVIVAL DASHBOARD")
st.caption("Interactive Machine Learning & Data Visualization")

# ---------------- OVERVIEW ----------------
if page == "Overview":

    st.header("📊 Project Overview")

    if df is not None:

        total = len(df)
        survived = int(df["Survived"].sum())
        not_survived = total - survived
        survival_rate = survived / total * 100

        col1, col2, col3, col4 = st.columns(4)

        col1.metric("Total Passengers", total)
        col2.metric("Survived", survived)
        col3.metric("Not Survived", not_survived)
        col4.metric("Survival Rate", f"{survival_rate:.1f}%")

        st.subheader("Passenger Dataset")
        st.dataframe(df.head(10), use_container_width=True)

    else:
        st.warning(
            "Upload Titanic-Dataset.csv to your GitHub repository "
            "to display dashboard statistics and charts."
        )

    st.info("Your trained Random Forest model is connected.")

# ---------------- 3D VISUALIZATION ----------------
elif page == "3D Visualization":

    st.header("🌐 Interactive 3D Passenger Visualization")

    if df is not None:

        chart_data = df.dropna(
            subset=["Age", "Fare", "Pclass", "Survived"]
        ).copy()

        chart_data["Survival Status"] = chart_data["Survived"].map(
            {0: "Not Survived", 1: "Survived"}
        )

        fig = px.scatter_3d(
            chart_data,
            x="Age",
            y="Fare",
            z="Pclass",
            color="Survival Status",
            hover_data=["Sex"],
            title="Titanic Passenger 3D Analysis",
            opacity=0.8
        )

        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            height=650,
            scene=dict(
                xaxis_title="Passenger Age",
                yaxis_title="Ticket Fare",
                zaxis_title="Passenger Class",
                bgcolor="rgba(10,15,35,0)"
            )
        )

        st.plotly_chart(fig, use_container_width=True)

        st.caption(
            "Drag the chart to rotate it and use your mouse wheel to zoom."
        )

    else:
        st.warning("Please upload Titanic-Dataset.csv to view the 3D chart.")

# ---------------- SURVIVAL ANALYSIS ----------------
elif page == "Survival Analysis":

    st.header("📈 Passenger Survival Analysis")

    if df is not None:

        col1, col2 = st.columns(2)

        with col1:
            fig1 = px.pie(
                df,
                names="Survived",
                title="Survival Distribution",
                hole=0.45,
                color="Survived",
                color_discrete_map={
                    0: "#ff5c75",
                    1: "#00d4aa"
                }
            )
            fig1.update_layout(template="plotly_dark")
            st.plotly_chart(fig1, use_container_width=True)

        with col2:
            fig2 = px.histogram(
                df,
                x="Sex",
                color="Survived",
                barmode="group",
                title="Gender-wise Survival",
                color_discrete_sequence=["#ff5c75", "#00d4aa"]
            )
            fig2.update_layout(template="plotly_dark")
            st.plotly_chart(fig2, use_container_width=True)

        fig3 = px.histogram(
            df,
            x="Pclass",
            color="Survived",
            barmode="group",
            title="Class-wise Survival",
            color_discrete_sequence=["#ff5c75", "#00d4aa"]
        )
        fig3.update_layout(template="plotly_dark")
        st.plotly_chart(fig3, use_container_width=True)

    else:
        st.warning("Upload Titanic-Dataset.csv to view survival analysis.")

# ---------------- PREDICTION ----------------
elif page == "Prediction":

    st.header("🤖 Titanic Survival Prediction")
    st.write("Enter passenger information below.")

    with st.form("prediction_form"):

        col1, col2 = st.columns(2)

        with col1:
            pclass = st.selectbox("Passenger Class", [1, 2, 3])
            sex = st.selectbox("Gender", ["male", "female"])
            age = st.number_input(
                "Age", min_value=0.0, max_value=100.0, value=25.0
            )
            sibsp = st.number_input(
                "Siblings / Spouses", min_value=0, max_value=10, value=0
            )
            parch = st.number_input(
                "Parents / Children", min_value=0, max_value=10, value=0
            )

        with col2:
            fare = st.number_input(
                "Ticket Fare", min_value=0.0, value=30.0
            )
            embarked = st.selectbox("Boarding Port", ["S", "C", "Q"])
            title = st.selectbox(
                "Passenger Title",
                ["Mr", "Mrs", "Miss", "Master", "Dr", "Rev", "Other"]
            )
            deck = st.selectbox(
                "Cabin Deck",
                ["Unknown", "A", "B", "C", "D", "E", "F", "G", "T"]
            )
            ticket_prefix = st.text_input(
                "Ticket Prefix", value="NUMERIC"
            )

        submitted = st.form_submit_button("🚀 Predict Survival")

    if submitted:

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
        probabilities = model.predict_proba(input_data)[0]

        st.subheader("Prediction Result")

        if prediction == 1:
            st.success("🎉 Passenger is predicted to SURVIVE!")
        else:
            st.error("Passenger is predicted NOT TO SURVIVE.")

        col1, col2 = st.columns(2)

        col1.metric(
            "Survival Probability",
            f"{probabilities[1] * 100:.2f}%"
        )

        col2.metric(
            "Non-Survival Probability",
            f"{probabilities[0] * 100:.2f}%"
        )

