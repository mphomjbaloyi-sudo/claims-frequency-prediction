from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import streamlit as st

MODEL_PATH = Path("hybrid_claims_model.pkl")

st.set_page_config(
    page_title="Claims Frequency Predictor",
    page_icon="🚗",
    layout="wide",
)


@st.cache_resource
def load_artifacts(path: Path):
    if not path.exists():
        raise FileNotFoundError(
            f"Model file not found at '{path.resolve()}'. Run your training script first."
        )
    return joblib.load(path)


def compute_age_to_exp_ratio(age: float, experience: float) -> float:
    """Matches the training script's ratio logic."""
    if experience == 0 or np.isnan(experience):
        return float(age)
    return float(age / experience)


def build_feature_row(inputs: dict, artifacts: dict) -> pd.DataFrame:
    """Aligns user inputs with the exact columns used during model training."""
    exog_vars = artifacts["exog_vars"]
    feature_columns = artifacts["feature_columns"]

    row = {col: 0.0 for col in exog_vars}
    for key, val in inputs.items():
        if key in row:
            row[key] = float(val)

    df = pd.DataFrame([row])
    df["const"] = 1.0

    # Reindex to match exact training columns (handles dropped constant/collinear cols)
    df = df.reindex(columns=feature_columns, fill_value=0.0).astype(float)
    return df


st.title("Insurance Claims Frequency Predictor")
st.caption("Hybrid Poisson Regression + Linear SVR Residual Model")

try:
    artifacts = load_artifacts(MODEL_PATH)
except FileNotFoundError as exc:
    st.error(str(exc))
    st.stop()

poisson_model = artifacts["poisson_model"]
svr_model = artifacts["svr_model"]
scaler = artifacts["scaler"]

with st.form("claims_frequency_form"):
    col1, col2, col3 = st.columns(3)

    with col1:
        st.subheader("Driver & Policy")
        customer_age = st.number_input(
            "Customer Age (years)", min_value=16.0, max_value=100.0, value=35.0, step=1.0
        )
        driver_exp = st.number_input(
            "Driver Experience (years)", min_value=0.0, max_value=80.0, value=10.0, step=1.0
        )
        manual_ratio = st.checkbox("Enter Age-to-Experience Ratio manually", value=False)
        if manual_ratio:
            age_exp_ratio = st.number_input(
                "Age-to-Experience Ratio", min_value=0.0, value=3.5, step=0.1
            )
        else:
            age_exp_ratio = compute_age_to_exp_ratio(customer_age, driver_exp)
            st.metric("Calculated Age/Exp Ratio", f"{age_exp_ratio:.2f}")

        annual_premium = st.number_input(
            "Annual Premium (KES)", min_value=0.0, value=45000.0, step=1000.0
        )
        policy_term_months = st.number_input(
            "Policy Term (Months)", min_value=1.0, max_value=120.0, value=12.0, step=1.0
        )

    with col2:
        st.subheader("Vehicle & Region")
        engine_capacity = st.number_input(
            "Vehicle Engine Capacity (cc)", min_value=0.0, value=1500.0, step=50.0
        )
        region_mombasa = int(st.checkbox("Region: Mombasa", value=False))
        region_thika = int(st.checkbox("Region: Thika", value=False))
        vehicle_type_psv = int(st.checkbox("Vehicle Type: PSV", value=False))
        use_purpose_personal = int(st.checkbox("Use Purpose: Personal", value=True))

    with col3:
        st.subheader("Accident Cause Indicators")
        st.caption("Set indicators based on risk profile / historical cause flags.")
        cause_speeding = int(st.checkbox("Accident Cause: Speeding", value=False))
        cause_theft = int(st.checkbox("Accident Cause: Theft", value=False))
        cause_weather = int(st.checkbox("Accident Cause: Weather", value=False))

    submitted = st.form_submit_button("Predict Claims Frequency", type="primary")

if submitted:
    user_inputs = {
        "Vehicle_Engine_Capacity": engine_capacity,
        "Annual_Premium_KES": annual_premium,
        "Policy_Term_Months": policy_term_months,
        "Region_Mombasa": region_mombasa,
        "Region_Thika": region_thika,
        "Vehicle_Type_PSV": vehicle_type_psv,
        "Use_Purpose_Personal": use_purpose_personal,
        "Accident_Cause_Speeding": cause_speeding,
        "Accident_Cause_Theft": cause_theft,
        "Accident_Cause_Weather": cause_weather,
        "Age_to_Experience_ratio": age_exp_ratio,
    }

    X_input = build_feature_row(user_inputs, artifacts)

    poisson_pred = float(np.asarray(poisson_model.predict(X_input), dtype=float)[0])
    X_scaled = scaler.transform(X_input)
    svr_resid_pred = float(svr_model.predict(X_scaled)[0])
    hybrid_pred = float(max(0.0, poisson_pred + svr_resid_pred))

    st.divider()
    st.subheader("Prediction Results")

    m1, m2, m3 = st.columns(3)
    m1.metric("Hybrid Predicted Frequency", f"{hybrid_pred:.4f}")
    m2.metric("Poisson Baseline Prediction", f"{poisson_pred:.4f}")
    m3.metric("SVR Residual Adjustment", f"{svr_resid_pred:+.4f}")

    with st.expander("Inspect Model Input Vector (Aligned to Training Columns)"):
        st.dataframe(X_input, use_container_width=True)
