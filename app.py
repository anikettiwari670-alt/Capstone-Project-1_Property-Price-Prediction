from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = APP_DIR / "Property_Price_Prediction.pkl"
SCALER_PATH = APP_DIR / "Scaler.pkl"
COLUMNS_PATH = APP_DIR / "Model_columns.pkl"
TRANSFORMER_PATH = APP_DIR / "PowerTransformer.pkl"

st.set_page_config(page_title="Property Price Predictor", page_icon="🏠", layout="wide")
st.title("🏠 Property Price Predictor")
st.write("Estimate a property price using the features and preprocessing used in the training notebook.")
st.info("This is a model estimate, not a formal valuation, appraisal, or property-market quote.")

@st.cache_resource
def load_artifacts():
    required = [MODEL_PATH, SCALER_PATH, COLUMNS_PATH, TRANSFORMER_PATH]
    missing = [path.name for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Missing artifact(s): " + ", ".join(missing) +
            ". Re-run the training notebook after saving the fitted PowerTransformer as PowerTransformer.pkl."
        )
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    columns = list(joblib.load(COLUMNS_PATH))
    transformer = joblib.load(TRANSFORMER_PATH)
    if len(getattr(transformer, "lambdas_", [])) != 2:
        raise ValueError("The saved PowerTransformer must contain the two fitted columns: SQUARE_FT and TARGET(PRICE_IN_LACS).")
    return model, scaler, columns, transformer

try:
    model, scaler, model_columns, transformer = load_artifacts()
except Exception as exc:
    st.error("The property model artifacts are incomplete or incompatible.")
    st.warning(str(exc))
    st.stop()

with st.sidebar:
    st.header("Property details")
    posted_by = st.selectbox("Posted by", ["Owner", "Dealer", "Builder"])
    under_construction = st.selectbox("Under construction", ["No", "Yes"])
    rera = st.selectbox("RERA approved", ["No", "Yes"])
    bhk_no = st.number_input("Number of BHK", min_value=1, max_value=20, value=2)
    bhk_or_rk = st.selectbox("Property type", ["BHK", "RK"])
    square_ft = st.number_input("Area (square feet)", min_value=1.0, value=1000.0, step=50.0)
    ready_to_move = st.selectbox("Ready to move", ["Yes", "No"])
    resale = st.selectbox("Resale", ["No", "Yes"])
    longitude = st.number_input("Longitude", min_value=-180.0, max_value=180.0, value=77.2, format="%.6f")
    latitude = st.number_input("Latitude", min_value=-90.0, max_value=90.0, value=28.6, format="%.6f")

input_values = {
    "POSTED_BY_Dealer": int(posted_by == "Dealer"),
    "POSTED_BY_Owner": int(posted_by == "Owner"),
    "UNDER_CONSTRUCTION": int(under_construction == "Yes"),
    "RERA": int(rera == "Yes"),
    "BHK_NO.": int(bhk_no),
    "BHK_OR_RK_RK": int(bhk_or_rk == "RK"),
    "SQUARE_FT": float(square_ft),
    "READY_TO_MOVE": int(ready_to_move == "Yes"),
    "RESALE": int(resale == "Yes"),
    "LONGITUDE": float(longitude),
    "LATITUDE": float(latitude),
}

st.caption("Enter the property's location coordinates and physical details. Predictions outside the training data range may be unreliable.")

if st.button("Predict property price", type="primary", use_container_width=True):
    try:
        raw = pd.DataFrame([input_values])
        # The notebook fitted one Yeo-Johnson transformer to
        # [SQUARE_FT, TARGET(PRICE_IN_LACS)] and then cast the encoded
        # feature table to integers before scaling/model fitting.
        transformed_area = transformer.transform(np.array([[square_ft, 0.0]], dtype=float))[0, 0]
        raw["SQUARE_FT"] = int(transformed_area)
        X = raw.reindex(columns=model_columns, fill_value=0)
        X = X.apply(pd.to_numeric, errors="raise")
        X_scaled = scaler.transform(X)
        transformed_prediction = float(np.asarray(model.predict(X_scaled)).reshape(-1)[0])
        # Invert only the target column; the first dummy column is ignored.
        price_lakhs = float(transformer.inverse_transform(np.array([[0.0, transformed_prediction]]))[0, 1])
        if not np.isfinite(price_lakhs):
            raise ValueError("The model returned a non-finite prediction.")
        st.success(f"Estimated property price: ₹{price_lakhs:,.2f} lakhs")
        st.caption("The prediction has been inverse-transformed from the Yeo-Johnson target scale used during training.")
    except Exception as exc:
        st.error(f"Prediction could not be completed: {exc}")

with st.expander("About this prediction"):
    st.write(
        "The training notebook uses one-hot encoded property categories, "
        "a Yeo-Johnson transformation for square footage and the target, "
        "the saved feature-column order, and a fitted scaler. This application "
        "uses those saved preprocessing artifacts rather than simulated market charts."
    )
