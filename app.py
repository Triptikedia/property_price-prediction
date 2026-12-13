import streamlit as st
import pandas as pd
import joblib

# --------------------------------
# 1. Load saved model and columns
# --------------------------------

model = joblib.load("random_forest_model.pkl")
model_columns = joblib.load("model_columns.pkl")

# --------------------------------
# 2. Page configuration
# --------------------------------

st.set_page_config(
    page_title="House Price Prediction",
    page_icon="🏠",
    layout="centered"
)

st.title("🏠 House Price Prediction")
st.write("Predict property prices using Machine Learning.")

st.divider()

# --------------------------------
# 3. Property details
# --------------------------------

st.header("Enter Property Details")

col1, col2 = st.columns(2)

with col1:
    posted_by = st.selectbox(
        "Posted By",
        ["Owner", "Dealer", "Builder"]
    )

    bhk_or_rk = st.selectbox(
        "Property Type",
        ["BHK", "RK"]
    )

    bhk_no = st.number_input(
        "Number of Bedrooms",
        min_value=1,
        max_value=20,
        value=2
    )

    square_ft = st.number_input(
        "Area (Square Feet)",
        min_value=1.0,
        value=1200.0,
        step=50.0
    )

    location = st.selectbox(
        "City / Region",
        sorted(pd.unique(
            pd.Series(model_columns).str.extract(
                r"^(?:CITY|REGION)_(.*)$"
            )[0].dropna()
        ))
    )

with col2:
    under_construction = st.selectbox(
        "Under Construction?",
        [0, 1],
        format_func=lambda x: "Yes" if x == 1 else "No"
    )

    rera = st.selectbox(
        "RERA Approved?",
        [0, 1],
        format_func=lambda x: "Yes" if x == 1 else "No"
    )

    ready_to_move = st.selectbox(
        "Ready to Move?",
        [1, 0],
        format_func=lambda x: "Yes" if x == 1 else "No"
    )

    resale = st.selectbox(
        "Resale Property?",
        [1, 0],
        format_func=lambda x: "Yes" if x == 1 else "No"
    )

    longitude = st.number_input(
        "Longitude",
        value=77.0,
        format="%.6f"
    )

    latitude = st.number_input(
        "Latitude",
        value=28.0,
        format="%.6f"
    )

# --------------------------------
# 4. Prediction button
# --------------------------------

if st.button("Predict House Price", type="primary"):

    # Create input DataFrame
    input_data = pd.DataFrame([{
        "POSTED_BY": posted_by,
        "UNDER_CONSTRUCTION": under_construction,
        "RERA": rera,
        "BHK_NO.": bhk_no,
        "BHK_OR_RK": bhk_or_rk,
        "SQUARE_FT": square_ft,
        "READY_TO_MOVE": ready_to_move,
        "RESALE": resale,
        "LONGITUDE": longitude,
        "LATITUDE": latitude,
        "CITY": location,
        "REGION": location
    }])

    # Apply the same one-hot encoding
    input_encoded = pd.get_dummies(
        input_data,
        columns=["POSTED_BY", "BHK_OR_RK", "CITY", "REGION"],
        drop_first=True,
        dtype=int
    )

    # Match training columns and their order
    input_encoded = input_encoded.reindex(
        columns=model_columns,
        fill_value=0
    )

    # Predict price
    prediction = model.predict(input_encoded)

    # Display result
    st.success(
        f"Estimated House Price: ₹ {prediction[0]:.2f} Lakhs"
    )
