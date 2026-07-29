# ==========================================
# HEART DISEASE PREDICTION APP
# Random Forest + Streamlit
# ==========================================

import streamlit as st
import plotly.express as px
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Heart Disease Prediction",
    page_icon="❤️",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==========================================
# LOAD DATASET AND MODEL
# ==========================================

model = joblib.load("random_forest.pkl")
encoders = joblib.load("encoders.pkl")
data = pd.read_csv("dataset.csv")


# ==========================================
# MAIN TITLE
# ==========================================

st.title("❤️ Heart Disease Prediction System")

st.markdown(
    """
Welcome to the **Heart Disease Prediction Dashboard**.

This application uses a **Random Forest Machine Learning Model**
to predict whether a patient is at risk of developing heart disease
based on selected health indicators.

Use the menu on the left to navigate through the dashboard.
"""
)


# ==========================================
# SIDEBAR
# ==========================================

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select a Page",
    [
        "🏠 Home",
        "📊 Dataset",
        "📈 Visualization",
        "🤖 Prediction",
        "ℹ️ About"
    ]
)


# ==========================================
# HOME PAGE
# ==========================================

if page == "🏠 Home":

    st.header("Welcome")

    st.image(
        "https://images.unsplash.com/photo-1576091160550-2173dba999ef?w=1200",
        use_container_width=True
    )

    st.write(
        """
This dashboard demonstrates a complete Machine Learning workflow
using the Random Forest Classifier.

### Features

- View Dataset
- Explore Visualizations
- Predict Heart Disease
- Interactive Dashboard

### Machine Learning Algorithm

Random Forest Classifier

### Dataset

Synthetic Healthcare Dataset
(1000 observations)

### Target Variable

HeartDisease

0 = No Disease

1 = Heart Disease
"""
    )

    # =====================================
# DATASET PAGE
# =====================================

elif page == "📊 Dataset":

    st.header("📊 Dataset")

    st.subheader("First Five Rows")

    st.dataframe(data.head())

    st.subheader("Dataset Shape")

    st.write(data.shape)

    st.subheader("Column Names")

    st.write(data.columns)

    st.subheader("Data Types")

    st.write(data.dtypes)

    st.subheader("Missing Values")

    st.write(data.isnull().sum())

    st.subheader("Summary Statistics")

    st.dataframe(data.describe())

    # =====================================
# VISUALIZATION PAGE
# =====================================

elif page == "📈 Visualization":

    st.title("📈 Exploratory Data Analysis (EDA)")
    st.markdown("Explore the synthetic healthcare dataset using interactive visualizations.")

    # =============================
    # Distribution of Heart Disease
    # =============================
    st.subheader("1. Heart Disease Distribution")

    fig = px.histogram(
        data,
        x="HeartDisease",
        color="HeartDisease",
        title="Distribution of Heart Disease",
        text_auto=True
    )

    st.plotly_chart(fig, use_container_width=True)

    # =============================
    # Age Distribution
    # =============================
    st.subheader("2. Age Distribution")

    fig = px.histogram(
        data,
        x="Age",
        nbins=20,
        color_discrete_sequence=["royalblue"]
    )

    st.plotly_chart(fig, use_container_width=True)

    # =============================
    # BMI Distribution
    # =============================
    st.subheader("3. BMI Distribution")

    fig = px.histogram(
        data,
        x="BMI",
        nbins=20,
        color_discrete_sequence=["green"]
    )

    st.plotly_chart(fig, use_container_width=True)

    # =============================
    # Gender Distribution
    # =============================
    st.subheader("4. Gender Distribution")

    fig = px.pie(
        data,
        names="Gender",
        title="Gender Distribution"
    )

    st.plotly_chart(fig, use_container_width=True)

    # =============================
    # Smoking Status
    # =============================
    st.subheader("5. Smoking Status")

    fig = px.bar(
        data["Smoking"].value_counts().reset_index(),
        x="Smoking",
        y="count",
        labels={"count": "Count"},
        title="Smoking Status"
    )

    st.plotly_chart(fig, use_container_width=True)

    # =============================
    # Physical Activity
    # =============================
    st.subheader("6. Physical Activity")

    fig = px.bar(
        data["PhysicalActivity"].value_counts().reset_index(),
        x="PhysicalActivity",
        y="count",
        labels={"count": "Count"},
        title="Physical Activity Levels"
    )

    st.plotly_chart(fig, use_container_width=True)

    # =============================
    # Cholesterol vs Age
    # =============================
    st.subheader("7. Age vs Cholesterol")

    fig = px.scatter(
        data,
        x="Age",
        y="Cholesterol",
        color="HeartDisease",
        title="Age vs Cholesterol"
    )

    st.plotly_chart(fig, use_container_width=True)

    # =============================
    # BMI vs Blood Pressure
    # =============================
    st.subheader("8. BMI vs Blood Pressure")

    fig = px.scatter(
        data,
        x="BMI",
        y="BloodPressure",
        color="HeartDisease",
        title="BMI vs Blood Pressure"
    )

    st.plotly_chart(fig, use_container_width=True)

    # =============================
    # Boxplot
    # =============================
    st.subheader("9. BMI by Heart Disease")

    fig = px.box(
        data,
        x="HeartDisease",
        y="BMI",
        color="HeartDisease"
    )

    st.plotly_chart(fig, use_container_width=True)

    # =============================
    # Correlation Heatmap
    # =============================
    st.subheader("10. Correlation Heatmap")

    numeric = data.select_dtypes(include="number")

    corr = numeric.corr()

    fig = px.imshow(
        corr,
        text_auto=True,
        color_continuous_scale="RdBu_r",
        aspect="auto"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.success("Visualization completed successfully!")



# ==================================================
# PREDICTION PAGE
# ==================================================

elif page == "🤖 Prediction":

    st.title("🎯 Heart Disease Prediction")

    st.markdown("### Enter Patient Information")

    col1, col2 = st.columns(2)

    with col1:

        age = st.slider(
            "Age",
            min_value=20,
            max_value=80,
            value=45
        )

        gender = st.selectbox(
            "Gender",
            ["Male", "Female"]
        )

        bmi = st.number_input(
            "BMI",
            min_value=10.0,
            max_value=50.0,
            value=25.0,
            step=0.1
        )

        blood_pressure = st.number_input(
            "Blood Pressure",
            min_value=80,
            max_value=220,
            value=120
        )

        cholesterol = st.number_input(
            "Cholesterol",
            min_value=100,
            max_value=400,
            value=200
        )

    with col2:

        glucose = st.number_input(
            "Glucose",
            min_value=50,
            max_value=300,
            value=110
        )

        heart_rate = st.number_input(
            "Heart Rate",
            min_value=40,
            max_value=180,
            value=75
        )

        smoking = st.selectbox(
            "Smoking",
            ["Yes", "No"]
        )

        activity = st.selectbox(
            "Physical Activity",
            ["Low", "Medium", "High"]
        )

        family = st.selectbox(
            "Family History",
            ["Yes", "No"]
        )

    st.write("")

    if st.button("Predict Heart Disease"):

        # Encode categorical variables
        gender = encoders["Gender"].transform([gender])[0]
        smoking = encoders["Smoking"].transform([smoking])[0]
        activity = encoders["PhysicalActivity"].transform([activity])[0]
        family = encoders["FamilyHistory"].transform([family])[0]

        # Create DataFrame
        patient = pd.DataFrame({

            "Age":[age],
            "Gender":[gender],
            "BMI":[bmi],
            "BloodPressure":[blood_pressure],
            "Cholesterol":[cholesterol],
            "Glucose":[glucose],
            "HeartRate":[heart_rate],
            "Smoking":[smoking],
            "PhysicalActivity":[activity],
            "FamilyHistory":[family]

        })

        # Prediction
        prediction = model.predict(patient)[0]

        probability = model.predict_proba(patient)[0][1]

        st.divider()

        st.subheader("Prediction Result")

        if prediction == 1:

            st.error("⚠️ High Risk of Heart Disease")

        else:

            st.success("✅ Low Risk of Heart Disease")

        st.metric(
            "Probability",
            f"{probability*100:.2f}%"
        )

        st.progress(float(probability))

        st.subheader("Clinical Recommendation")

        if probability < 0.30:

            st.success("""
Maintain a healthy lifestyle.

• Exercise regularly.

• Eat balanced meals.

• Monitor weight.

• Attend annual medical check-ups.
""")

        elif probability < 0.70:

            st.warning("""
Moderate Risk

• Reduce cholesterol intake.

• Increase physical activity.

• Monitor blood pressure.

• Schedule routine health screening.
""")

        else:

            st.error("""
High Risk

• Consult a cardiologist immediately.

• Follow medical advice.

• Reduce salt and cholesterol intake.

• Exercise under professional supervision.

• Monitor blood pressure regularly.
""")



# ==================================================
# ABOUT PAGE
# ==================================================

elif page == "ℹ️ About":

    st.title("ℹ️ About This Project")

    st.markdown("---")

    st.header("Heart Disease Prediction System")

    st.write("""
This application demonstrates the use of a **Random Forest Machine Learning Model**
to predict the likelihood of heart disease using patient health information.
""")

    st.subheader("Dataset")

    st.write("""
Synthetic Healthcare Dataset

• 1000 Patient Records

• 10 Predictor Variables

• Binary Target Variable
""")

    st.subheader("Machine Learning Algorithm")

    st.success("Random Forest Classifier")

    st.subheader("Features Used")

    st.write("""
- Age
- Gender
- BMI
- Blood Pressure
- Cholesterol
- Glucose
- Heart Rate
- Smoking
- Physical Activity
- Family History
""")

    st.subheader("Python Libraries")

    st.code("""
streamlit
pandas
numpy
scikit-learn
plotly
joblib
""")

    st.subheader("Developer")

    st.info("""
Developed using Python and Streamlit.

This project demonstrates:

✔ Data Visualization

✔ Random Forest Classification

✔ Machine Learning Deployment

✔ Interactive Dashboard
""")

    st.markdown("---")

    st.caption("© 2026 Heart Disease Prediction Dashboard")

    