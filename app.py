from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, median_absolute_error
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


def compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Computes standard error and bias metrics for count/regression predictions."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mse = float(mean_squared_error(y_true, y_pred))
    rmse = float(np.sqrt(mse))
    mae = float(mean_absolute_error(y_true, y_pred))
    medae = float(median_absolute_error(y_true, y_pred))
    mean_bias = float(np.mean(y_pred - y_true))
    return {
        "MSE": mse,
        "RMSE": rmse,
        "MAE": mae,
        "MedAE": medae,
        "Mean Bias": mean_bias,
    }


def predict_hybrid(df_features: pd.DataFrame, poisson_model, svr_model, scaler):
    """Returns Poisson predictions, SVR residual predictions, and clipped hybrid predictions."""
    poisson_pred = np.asarray(poisson_model.predict(df_features), dtype=float)
    X_scaled = scaler.transform(df_features)
    svr_resid_pred = np.asarray(svr_model.predict(X_scaled), dtype=float)
    hybrid_pred = np.maximum(0.0, poisson_pred + svr_resid_pred)
    return poisson_pred, svr_resid_pred, hybrid_pred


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
        vehicle_type_choice = st.selectbox(
            "Vehicle Type",
            options=["Non-PSV (Baseline)", "PSV"],
            index=0,
        )
        use_purpose_choice = st.selectbox(
            "Use Purpose",
            options=["Personal", "Other / Commercial (Baseline)"],
            index=0,
        )
        region_choice = st.selectbox(
            "Region",
            options=["Baseline / Other", "Mombasa", "Thika"],
            index=0,
        )

    with col3:
        st.subheader("Accident Cause")
        accident_cause_choice = st.selectbox(
            "Primary Accident Cause",
            options=["None / Baseline", "Speeding", "Theft", "Weather"],
            index=0,
        )

    submitted = st.form_submit_button("Predict Claims Frequency", type="primary")

if submitted:
    user_inputs = {
        "Vehicle_Engine_Capacity": engine_capacity,
        "Annual_Premium_KES": annual_premium,
        "Policy_Term_Months": policy_term_months,
        "Region_Mombasa": 1.0 if region_choice == "Mombasa" else 0.0,
        "Region_Thika": 1.0 if region_choice == "Thika" else 0.0,
        "Vehicle_Type_PSV": 1.0 if vehicle_type_choice == "PSV" else 0.0,
        "Use_Purpose_Personal": 1.0 if use_purpose_choice == "Personal" else 0.0,
        "Accident_Cause_Speeding": 1.0 if accident_cause_choice == "Speeding" else 0.0,
        "Accident_Cause_Theft": 1.0 if accident_cause_choice == "Theft" else 0.0,
        "Accident_Cause_Weather": 1.0 if accident_cause_choice == "Weather" else 0.0,
        "Age_to_Experience_ratio": age_exp_ratio,
    }

    X_input = build_feature_row(user_inputs, artifacts)
    poisson_pred, svr_resid_pred, hybrid_pred = predict_hybrid(
        X_input, poisson_model, svr_model, scaler
    )

    st.divider()
    st.subheader("Prediction Results")

    m1, m2, m3 = st.columns(3)
    m1.metric("Hybrid Predicted Frequency", f"{hybrid_pred[0]:.4f}")
    m2.metric("Poisson Baseline Prediction", f"{poisson_pred[0]:.4f}")
    m3.metric("SVR Residual Adjustment", f"{svr_resid_pred[0]:+.4f}")

    with st.expander("Inspect Model Input Vector (Aligned to Training Columns)"):
        st.dataframe(X_input, use_container_width=True)

# ==========================================
# Model Accuracy & Fit Measures
# ==========================================
st.divider()
st.subheader("Model Accuracy & Fit Measures")

stored_metrics = artifacts.get("metrics")

with st.expander("Poisson GLM Specification Fit (Training Set)"):
    glm_cols = st.columns(3)
    if hasattr(poisson_model, "aic"):
        glm_cols[0].metric("Poisson AIC", f"{float(poisson_model.aic):.2f}")
    if hasattr(poisson_model, "bic_llf"):
        glm_cols[1].metric("Poisson BIC", f"{float(poisson_model.bic_llf):.2f}")
    if hasattr(poisson_model, "llf"):
        glm_cols[2].metric("Log-Likelihood", f"{float(poisson_model.llf):.2f}")

if isinstance(stored_metrics, pd.DataFrame) and not stored_metrics.empty:
    st.markdown("**Saved Test Set Evaluation Metrics**")
    st.dataframe(stored_metrics, use_container_width=True)
elif isinstance(stored_metrics, dict) and stored_metrics:
    st.markdown("**Saved Test Set Evaluation Metrics**")
    st.dataframe(pd.DataFrame(stored_metrics).T, use_container_width=True)
else:
    st.info(
        "No precomputed test metrics found inside `hybrid_claims_model.pkl`. "
        "Add a `metrics` dictionary when saving `model_artifacts`, or upload a labeled dataset below."
    )

uploaded_eval = st.file_uploader(
    "Optional: Upload labeled evaluation data (CSV or XLSX) containing `Claims_Frequency`",
    type=["csv", "xlsx"],
)

if uploaded_eval is not None:
    eval_df = (
        pd.read_csv(uploaded_eval)
        if uploaded_eval.name.lower().endswith(".csv")
        else pd.read_excel(uploaded_eval)
    )
    target_col = "Claims_Frequency"
    if target_col not in eval_df.columns:
        st.error(f"Column '{target_col}' is required to compute accuracy metrics.")
    else:
        eval_clean = eval_df.dropna().copy()
        if (
            "Age_to_Experience_ratio" not in eval_clean.columns
            and "Customer_Age" in eval_clean.columns
            and "Driver_Experience_Years" in eval_clean.columns
        ):
            safe_exp = eval_clean["Driver_Experience_Years"].replace(0, np.nan)
            eval_clean["Age_to_Experience_ratio"] = (
                eval_clean["Customer_Age"] / safe_exp
            ).fillna(eval_clean["Customer_Age"])

        if eval_clean.select_dtypes(include=["object", "category"]).shape[1] > 0:
            eval_clean = pd.get_dummies(eval_clean, drop_first=True, dtype=float)

        X_eval = eval_clean.reindex(columns=artifacts["exog_vars"], fill_value=0.0).astype(float)
        X_eval["const"] = 1.0
        X_eval = X_eval.reindex(columns=artifacts["feature_columns"], fill_value=0.0).astype(float)
        y_eval = eval_clean[target_col].to_numpy(dtype=float)

        p_pred, _, h_pred = predict_hybrid(X_eval, poisson_model, svr_model, scaler)
        metrics_table = pd.DataFrame(
            {
                "Poisson GLM": compute_regression_metrics(y_eval, p_pred),
                "Hybrid (Poisson + SVR)": compute_regression_metrics(y_eval, h_pred),
            }
        ).T

        st.markdown("**Evaluation Metrics on Uploaded Dataset**")
        st.dataframe(metrics_table.round(6), use_container_width=True)
