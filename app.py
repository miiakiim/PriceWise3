import joblib
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from sklearn.datasets import fetch_california_housing



# 1. Page Setup
st.set_page_config(
    page_title="PriceWise",
    page_icon="🏠",
    layout="centered"
)

st.title("PriceWise — House Price Prediction")
st.caption("Adjust the features below to estimate a California house price.")

compare_mode = st.toggle("Compare two houses")



# 2. Load Model and Dataset
@st.cache_resource
def load_model():
    """Load the trained Random Forest model once."""
    try:
        return joblib.load("price_model.joblib")
    except FileNotFoundError:
        st.error("Model file not found. Please check price_model.joblib.")
        st.stop()


@st.cache_data
def load_housing_data():
    """Load the California Housing dataset."""
    return fetch_california_housing(as_frame=True).frame


model = load_model()
housing_data = load_housing_data()



# 3. House Input Function
def house_inputs(prefix):
    """Collect input features for one house."""

    st.subheader(f"House {prefix}")

    med_inc = st.slider(
        "Median Income",
        0.4999, 15.0001, 1.68, 0.0001,
        key=f"{prefix}_med_inc"
    )

    house_age = st.slider(
        "House Age",
        1.0, 52.0, 25.0, 1.0,
        key=f"{prefix}_house_age"
    )

    ave_rooms = st.slider(
        "Average Rooms",
        0.888889, 141.909091, 4.19, 0.01,
        key=f"{prefix}_ave_rooms"
    )

    ave_bedrms = st.slider(
        "Average Bedrooms",
        0.333333, 25.636364, 1.02, 0.01,
        key=f"{prefix}_ave_bedrms"
    )

    population = st.slider(
        "Population",
        3, 35682, 1392, 1,
        key=f"{prefix}_population"
    )

    ave_occup = st.slider(
        "Average Occupation",
        0.692308, 1243.333333, 3.87, 0.01,
        key=f"{prefix}_ave_occup"
    )

    latitude = st.slider(
        "Latitude",
        32.55, 41.95, 36.06, 0.01,
        key=f"{prefix}_latitude"
    )

    longitude = st.slider(
        "Longitude",
        -124.35, -114.31, -119.01, 0.01,
        key=f"{prefix}_longitude"
    )

    return {
        "MedInc": med_inc,
        "HouseAge": house_age,
        "AveRooms": ave_rooms,
        "AveBedrms": ave_bedrms,
        "Population": population,
        "AveOccup": ave_occup,
        "Latitude": latitude,
        "Longitude": longitude,
    }



# 4. User Inputs
st.subheader("House Features")

if compare_mode:
    col1, col2 = st.columns(2)

    with col1:
        house_a = house_inputs("A")

    with col2:
        house_b = house_inputs("B")

else:
    house_a = house_inputs("A")



# 5. Prepare Model Inputs
input_data_a = pd.DataFrame([house_a])

if compare_mode:
    input_data_b = pd.DataFrame([house_b])



# 6. Prediction and Validation
st.subheader("Prediction")

valid_a = house_a["AveBedrms"] <= house_a["AveRooms"]
valid_b = True

if compare_mode:
    valid_b = house_b["AveBedrms"] <= house_b["AveRooms"]

if not valid_a:
    st.warning("House A: Average bedrooms cannot exceed average rooms.")

if compare_mode and not valid_b:
    st.warning("House B: Average bedrooms cannot exceed average rooms.")


# Store prices only when predictions are valid
price_a = None
price_b = None
price_dollars = None

if valid_a and valid_b:

    prediction_a = model.predict(input_data_a)[0]
    price_a = prediction_a * 100_000

    if compare_mode:
        prediction_b = model.predict(input_data_b)[0]
        price_b = prediction_b * 100_000

        col1, col2 = st.columns(2)

        with col1:
            st.metric("House A", f"${price_a:,.2f}")

        with col2:
            st.metric("House B", f"${price_b:,.2f}")

        difference = abs(price_a - price_b)

        st.metric("Price Difference", f"${difference:,.2f}")

    else:
        price_dollars = price_a

        st.metric(
            label="Estimated House Price",
            value=f"${price_dollars:,.2f}"
        )



# 7. House Price Distribution
st.subheader("House Price Distribution")

fig, ax = plt.subplots(figsize=(10, 5))

ax.hist(
    housing_data["MedHouseVal"] * 100_000,
    bins=50,
    edgecolor="black"
)

if valid_a and valid_b:

    if compare_mode:
        ax.axvline(
            price_a,
            color="red",
            linestyle="--",
            label="House A"
        )

        ax.axvline(
            price_b,
            color="green",
            linestyle="--",
            label="House B"
        )

    else:
        ax.axvline(
            price_dollars,
            color="red",
            linestyle="--",
            label="Your Prediction"
        )

ax.set_xlabel("House Price ($)")
ax.set_ylabel("Frequency")
ax.set_title("California House Price Distribution")
ax.legend()

st.pyplot(fig)
