
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="AgroSense | Crop Yield Prediction",
    page_icon="🌾",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "models" / "best_crop_yield_model.pkl"
DATA_PATH = BASE_DIR / "data" / "processed" / "featured_crop_yield.csv"


# --------------------------------------------------
# LOAD MODEL AND DATA
# --------------------------------------------------

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)


try:
    saved_model = load_model()
    df = load_data()

    model = saved_model["model"]
    model_name = saved_model["model_name"]
    metrics = saved_model["metrics"]
    features = saved_model["features"]

except Exception as e:
    st.error(f"Application loading error: {e}")
    st.stop()


# --------------------------------------------------
# HEADER
# --------------------------------------------------

st.title("🌾 AgroSense")
st.subheader("Smart Crop Yield Prediction System")

st.markdown(
    """
    Predict agricultural crop yield using machine learning
    and historical agricultural data.

    Select your farming conditions below to estimate crop yield.
    """
)

st.divider()


# --------------------------------------------------
# MODEL PERFORMANCE
# --------------------------------------------------

st.subheader("📊 Model Performance")

col1, col2, col3, col4 = st.columns(4)

col1.metric("Best Model", model_name)
col2.metric("R² Score", f"{metrics['R2_Score']:.4f}")
col3.metric("MAE", f"{metrics['MAE']:.2f}")
col4.metric("RMSE", f"{metrics['RMSE']:.2f}")

st.divider()


# --------------------------------------------------
# INPUT SECTION
# --------------------------------------------------

st.subheader("🌱 Enter Agricultural Details")

col1, col2 = st.columns(2)

with col1:
    crop = st.selectbox(
        "Select Crop",
        sorted(df["Crop"].dropna().unique())
    )

    state = st.selectbox(
        "Select State",
        sorted(df["State"].dropna().unique())
    )

    season = st.selectbox(
        "Select Season",
        sorted(df["Season"].dropna().unique())
    )

    crop_year = st.number_input(
        "Crop Year",
        min_value=1990,
        max_value=2035,
        value=2024
    )

    area = st.number_input(
        "Cultivated Area",
        min_value=0.01,
        value=100.0
    )

with col2:
    rainfall = st.number_input(
        "Annual Rainfall",
        min_value=0.0,
        value=1000.0
    )

    fertilizer = st.number_input(
        "Fertilizer Usage",
        min_value=0.0,
        value=5000.0
    )

    pesticide = st.number_input(
        "Pesticide Usage",
        min_value=0.0,
        value=100.0
    )

    rainfall_category = st.selectbox(
        "Rainfall Category",
        ["Low", "Medium", "High"]
    )

    crop_age = st.number_input(
        "Crop Age Year",
        min_value=0,
        max_value=100,
        value=0
    )


# --------------------------------------------------
# PREDICTION
# --------------------------------------------------

st.divider()

if st.button("🔍 Predict Crop Yield", type="primary"):

    if area <= 0:
        st.error("Cultivated area must be greater than zero.")

    else:
        input_data = pd.DataFrame([{
            "Crop": crop,
            "Crop_Year": crop_year,
            "Season": season,
            "State": state,
            "Area": area,
            "Annual_Rainfall": rainfall,
            "Fertilizer": fertilizer,
            "Pesticide": pesticide,
            "Fertilizer_per_Area": fertilizer / area,
            "Pesticide_per_Area": pesticide / area,
            "Rainfall_Category": rainfall_category,
            "Crop_Age_Year": crop_age
        }])

        try:
            input_data = input_data[features]
            prediction = model.predict(input_data)[0]

            st.success("Prediction generated successfully!")

            st.subheader("🌾 Predicted Crop Yield")

            st.metric(
                "Estimated Yield",
                f"{prediction:,.2f}"
            )

            st.caption(
                "This is a machine learning estimate, "
                "not a guaranteed agricultural outcome."
            )

        except Exception as e:
            st.error(f"Prediction error: {e}")


# --------------------------------------------------
# DATASET OVERVIEW
# --------------------------------------------------

st.divider()

st.subheader("📁 Dataset Overview")

col1, col2, col3 = st.columns(3)

col1.metric("Total Records", f"{len(df):,}")
col2.metric("Number of Crops", df["Crop"].nunique())
col3.metric("Number of States", df["State"].nunique())

with st.expander("View Dataset Sample"):
    st.dataframe(df.head(10), use_container_width=True)

st.caption("AgroSense | Machine Learning Crop Yield Prediction")