import math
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
    raw_sum = poisson_pred + svr_resid_pred
    hybrid_pred = np.maximum(0.0, raw_sum)
    return poisson_pred, svr_resid_pred, hybrid_pred, raw_sum


def poisson_pmf(k: int, lam: float) -> float:
    """P(Y = k) for Poisson(lam)."""
    if lam < 0 or k < 0:
        return 0.0
    if lam == 0.0:
        return 1.0 if k == 0 else 0.0
    return math.exp(k * math.log(lam) - lam - math.lgamma(k + 1))


def poisson_cdf(k: int, lam: float) -> float:
    """P(Y <= k) for Poisson(lam)."""
    if k < 0:
        return 0.0
    return sum(poisson_pmf(i, lam) for i in range(k + 1))


def prob_next_integer_count(
    lam: float, prob_threshold: float = 0.50, max_steps: int = 10
) -> tuple[int, int, float, float]:
    """
    Steps up from floor(lam) to the next integer whenever P(Y >= target) >= prob_threshold.
    Returns (count_pred, next_int, prob_ge_next, prob_eq_next).
    """
    lam = max(0.0, float(lam))
    base_floor = int(math.floor(lam))
    next_int = base_floor + 1
    prob_ge_next = max(0.0, min(1.0, 1.0 - poisson_cdf(base_floor, lam)))
    prob_eq_next = max(0.0, min(1.0, poisson_pmf(next_int, lam)))

    count_pred = base_floor
    for step in range(1, max_steps + 1):
        target = base_floor + step
        p_ge = max(0.0, min(1.0, 1.0 - poisson_cdf(target - 1, lam)))
        if p_ge >= prob_threshold:
            count_pred = target
        else:
            break

    return count_pred, next_int, prob_ge_next, prob_eq_next


def percentile_rank(dist: np.ndarray, value: float) -> float:
    """Returns percentile (0-100) of `value` within a 1D reference distribution."""
    arr = np.asarray(dist, dtype=float)
    if arr.size == 0:
        return np.nan
    return float(np.mean(arr <= value) * 100.0)


def build_ood_table(x_row: pd.DataFrame, ref_stats: dict) -> pd.DataFrame:
    """Compares current numeric inputs against training summary statistics."""
    numeric_cols = ref_stats.get("numeric_cols", [])
    feature_summary = ref_stats.get("feature_summary", {})
    rows = []

    for col in numeric_cols:
        if col not in x_row.columns or col not in feature_summary:
            continue
        val = float(x_row[col].iloc[0])
        stats = feature_summary[col]
        t_min = float(stats["min"])
        t_max = float(stats["max"])
        t_mean = float(stats["mean"])
        t_std = float(stats["std"])
        q25 = float(stats["25%"])
        q75 = float(stats["75%"])
        iqr = q75 - q25

        z_score = (val - t_mean) / t_std if t_std > 0 else 0.0
        outside_minmax = (val < t_min) or (val > t_max)
        outside_iqr = iqr > 0 and ((val < q25 - 1.5 * iqr) or (val > q75 + 1.5 * iqr))

        if outside_minmax:
            status = "Outside Min-Max (Extrapolation)"
        elif outside_iqr or abs(z_score) > 3.0:
            status = "Extreme Tail / High Z-score"
        else:
            status = "Within Typical Range"

        rows.append(
            {
                "Feature": col,
                "Input Value": round(val, 4),
                "Train Min": round(t_min, 4),
                "Train Median": round(float(stats["50%"]), 4),
                "Train Max": round(t_max, 4),
                "Z-Score": round(z_score, 2),
                "Range Check": status,
            }
        )

    return pd.DataFrame(rows)


def build_sensitivity_table(
    base_inputs: dict, artifacts: dict, poisson_model, svr_model, scaler
) -> pd.DataFrame:
    """Tests local stability by perturbing key numeric inputs one at a time."""
    perturbations = [
        ("Annual_Premium_KES", "Annual Premium (-20%)", lambda v: max(0.0, v * 0.8)),
        ("Annual_Premium_KES", "Annual Premium (+20%)", lambda v: v * 1.2),
        ("Policy_Term_Months", "Policy Term (6 months)", lambda _v: 6.0),
        ("Policy_Term_Months", "Policy Term (24 months)", lambda _v: 24.0),
        ("Vehicle_Engine_Capacity", "Engine Capacity (-15%)", lambda v: max(0.0, v * 0.85)),
        ("Vehicle_Engine_Capacity", "Engine Capacity (+15%)", lambda v: v * 1.15),
        ("Age_to_Experience_ratio", "Age/Exp Ratio (-15%)", lambda v: max(0.0, v * 0.85)),
        ("Age_to_Experience_ratio", "Age/Exp Ratio (+15%)", lambda v: v * 1.15),
    ]

    _, _, base_hybrid, _ = predict_hybrid(
        build_feature_row(base_inputs, artifacts), poisson_model, svr_model, scaler
    )
    base_val = float(base_hybrid[0])

    results = []
    for col, label, fn in perturbations:
        if col not in base_inputs:
            continue
        modified = dict(base_inputs)
        new_x = fn(float(base_inputs[col]))
        modified[col] = new_x
        _, _, pert_hybrid, _ = predict_hybrid(
            build_feature_row(modified, artifacts), poisson_model, svr_model, scaler
        )
        pert_val = float(pert_hybrid[0])
        diff = pert_val - base_val
        pct_change = (diff / base_val * 100.0) if base_val > 0 else np.nan

        results.append(
            {
                "Perturbation": label,
                "New Feature Value": round(new_x, 4),
                "Predicted Frequency": round(pert_val, 4),
                "Change vs. Base": round(diff, 4),
                "% Change": round(pct_change, 2) if not np.isnan(pct_change) else None,
            }
        )

    return pd.DataFrame(results)


def build_global_risk_factors_table(
    poisson_model, svr_model, feature_columns: list[str]
) -> pd.DataFrame:
    """Extracts Poisson GLM coefficients, IRRs, p-values, and Linear SVR weights."""
    params = pd.Series(poisson_model.params, index=feature_columns)
    pvalues = (
        pd.Series(poisson_model.pvalues, index=feature_columns)
        if hasattr(poisson_model, "pvalues")
        else pd.Series(np.nan, index=feature_columns)
    )

    svr_weights = pd.Series(0.0, index=feature_columns)
    if hasattr(svr_model, "coef_"):
        coef_arr = np.asarray(svr_model.coef_, dtype=float).ravel()
        if coef_arr.size == len(feature_columns):
            svr_weights = pd.Series(coef_arr, index=feature_columns)

    rows = []
    for col in feature_columns:
        if col == "const":
            continue
        beta = float(params[col])
        irr = float(np.exp(np.clip(beta, -20.0, 20.0)))
        pct_effect = (irr - 1.0) * 100.0
        pval = float(pvalues[col]) if not np.isnan(pvalues[col]) else np.nan
        svr_w = float(svr_weights[col])

        if beta > 0 and svr_w >= 0:
            direction = "Increases Risk (Both Models)"
        elif beta > 0:
            direction = "Increases Risk (Poisson Primary)"
        elif beta < 0 and svr_w <= 0:
            direction = "Reduces Risk (Both Models)"
        elif beta < 0:
            direction = "Reduces Risk (Poisson Primary)"
        else:
            direction = "Neutral"

        rows.append(
            {
                "Risk Factor": col,
                "Poisson Beta": round(beta, 5),
                "Incidence Rate Ratio (IRR)": round(irr, 4),
                "Poisson % Effect per Unit": round(pct_effect, 2),
                "p-value": round(pval, 4) if not np.isnan(pval) else None,
                "Significant (p < 0.05)": (
                    "Yes" if (not np.isnan(pval) and pval < 0.05) else "No"
                ),
                "Linear SVR Weight (Scaled)": round(svr_w, 5),
                "Risk Direction": direction,
            }
        )

    df_risk = pd.DataFrame(rows)
    if not df_risk.empty:
        df_risk = df_risk.sort_values(
            by="Incidence Rate Ratio (IRR)", ascending=False
        ).reset_index(drop=True)
    return df_risk


def build_customer_risk_breakdown(
    x_row: pd.DataFrame, poisson_model, svr_model, scaler, feature_columns: list[str]
) -> pd.DataFrame:
    """Computes feature-level contributions for the current customer's input profile."""
    params = pd.Series(poisson_model.params, index=feature_columns)
    x_scaled_row = pd.Series(
        np.asarray(scaler.transform(x_row), dtype=float).ravel(), index=feature_columns
    )
    svr_weights = pd.Series(0.0, index=feature_columns)
    if hasattr(svr_model, "coef_"):
        coef_arr = np.asarray(svr_model.coef_, dtype=float).ravel()
        if coef_arr.size == len(feature_columns):
            svr_weights = pd.Series(coef_arr, index=feature_columns)

    rows = []
    for col in feature_columns:
        if col == "const":
            continue
        raw_val = float(x_row[col].iloc[0])
        beta = float(params[col])
        log_rate_contrib = beta * raw_val
        rate_multiplier = float(np.exp(np.clip(log_rate_contrib, -20.0, 20.0)))
        svr_resid_contrib = float(svr_weights[col] * x_scaled_row[col])

        if log_rate_contrib > 0.02 or svr_resid_contrib > 0.01:
            impact = "Elevates Claims Risk"
        elif log_rate_contrib < -0.02 or svr_resid_contrib < -0.01:
            impact = "Lowers Claims Risk"
        else:
            impact = "Minimal / Baseline Impact"

        rows.append(
            {
                "Feature": col,
                "Customer Value": round(raw_val, 4),
                "Poisson Log-Rate Contribution": round(log_rate_contrib, 4),
                "Rate Multiplier (exp)": round(rate_multiplier, 4),
                "SVR Residual Contribution": round(svr_resid_contrib, 4),
                "Customer Risk Impact": impact,
            }
        )

    df_cust = pd.DataFrame(rows)
    if not df_cust.empty:
        df_cust = df_cust.sort_values(
            by="Poisson Log-Rate Contribution", ascending=False
        ).reset_index(drop=True)
    return df_cust


def format_text_risk_report(
    user_inputs: dict,
    h_val: float,
    p_val: float,
    r_val: float,
    count_pred: int,
    next_int: int,
    p_ge_next: float,
    risk_tier: str,
    global_risk_df: pd.DataFrame,
    cust_risk_df: pd.DataFrame,
) -> str:
    """Generates a clean plain-text risk report for download."""
    lines = [
        "HIGH CLAIMS FREQUENCY RISK FACTOR REPORT",
        "=" * 42,
        f"Overall Risk Tier:           {risk_tier}",
        f"Hybrid Predicted Frequency:  {h_val:.4f}",
        f"Probability-Based Count:     {count_pred:d}",
        f"P(Count >= {next_int}):              {p_ge_next * 100:.1f}%",
        f"Poisson Baseline Prediction: {p_val:.4f}",
        f"SVR Residual Adjustment:     {r_val:+.4f}",
        "",
        "1. CUSTOMER PROFILE SUMMARY",
        "-" * 42,
    ]
    for k, v in user_inputs.items():
        lines.append(f"  - {k}: {v}")

    lines.extend(["", "2. TOP CUSTOMER-SPECIFIC RISK DRIVERS", "-" * 42])
    elevating = cust_risk_df[cust_risk_df["Customer Risk Impact"] == "Elevates Claims Risk"]
    if elevating.empty:
        lines.append("  No individual feature strongly elevates risk above baseline.")
    else:
        for _, r in elevating.iterrows():
            lines.append(
                f"  - {r['Feature']} (Value={r['Customer Value']}): "
                f"Rate Multiplier={r['Rate Multiplier (exp)']:.4f}x, "
                f"SVR Adj={r['SVR Residual Contribution']:+.4f}"
            )

    lines.extend(["", "3. MODEL-WIDE HIGH-RISK FACTORS (IRR > 1.0)", "-" * 42])
    top_global = global_risk_df[global_risk_df["Incidence Rate Ratio (IRR)"] > 1.0]
    if top_global.empty:
        lines.append("  No predictors with IRR > 1.0 found.")
    else:
        for _, r in top_global.iterrows():
            lines.append(
                f"  - {r['Risk Factor']}: IRR={r['Incidence Rate Ratio (IRR)']:.4f} "
                f"({r['Poisson % Effect per Unit']:+.2f}% per unit, p={r['p-value']})"
            )

    return "\n".join(lines)


st.title("Insurance Claims Frequency Predictor")
st.caption("Hybrid Poisson Regression + Linear SVR Residual Model")

with st.expander("How Prediction Works in This App"):
    st.markdown(
        """
        This Streamlit app loads your pre-trained model artifacts from `hybrid_claims_model.pkl` once using `@st.cache_resource` and scores a customer profile in five steps:

        1. **Feature Preparation & Ratio Calculation:** Collects driver, policy, vehicle, region, and accident cause inputs. If `Age_to_Experience_ratio` is not entered manually, it computes `Customer_Age / Driver_Experience_Years` (falling back to `Customer_Age` when experience is `0`). Single-choice dropdowns map mutually exclusive dummy indicators (`1.0` for the selected category, `0.0` otherwise).
        2. **Schema & Column Alignment:** Builds a single-row DataFrame, adds the intercept column `const = 1.0`, and reindexes to `feature_columns` so the exact predictor order and rank-cleaned columns from training are preserved.
        3. **Hybrid Rate Prediction:**
           - **Poisson GLM Baseline:** Predicts expected claims frequency $\\hat{\\mu}_{\\text{Poisson}}$ using the fitted log-link Generalized Linear Model.
           - **Linear SVR Residual Adjustment:** Scales the feature vector with the fitted `StandardScaler` and predicts the residual correction $\\hat{r}_{\\text{SVR}}$ from the Linear Support Vector Regressor trained on Poisson training residuals.
           - **Non-Negative Hybrid Frequency:** Combines both parts and clips at zero: $\\hat{\\lambda}_{\\text{Hybrid}} = \\max(0,\\, \\hat{\\mu}_{\\text{Poisson}} + \\hat{r}_{\\text{SVR}})$.
        4. **Next-Integer Probability Count:** Uses $\\hat{\\lambda}_{\\text{Hybrid}}$ as a Poisson rate parameter to compute the probability of reaching the next integer count, $P(Y \\ge k + 1) = 1 - P(Y \\le k)$, stepping up from $\\lfloor \\hat{\\lambda}_{\\text{Hybrid}} \\rfloor$ whenever that probability meets or exceeds your chosen threshold.
        5. **Diagnostics & Risk Reporting:** Evaluates feature contributions (Poisson $\\text{IRR} = e^{\\beta}$ and SVR weights), training percentile rank, out-of-range checks, local sensitivity, and optional evaluation metrics.
        """
    )

try:
    artifacts = load_artifacts(MODEL_PATH)
except FileNotFoundError as exc:
    st.error(str(exc))
    st.stop()

poisson_model = artifacts["poisson_model"]
svr_model = artifacts["svr_model"]
scaler = artifacts["scaler"]
feature_columns = artifacts["feature_columns"]
ref_stats = artifacts.get("reference_stats", {})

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
        prob_cutoff = st.slider(
            "Next-Integer Probability Cutoff",
            min_value=0.05,
            max_value=0.95,
            value=0.50,
            step=0.05,
            help="Steps up to the next integer count when P(Count >= next_int) reaches this threshold.",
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
    poisson_pred, svr_resid_pred, hybrid_pred, raw_sum = predict_hybrid(
        X_input, poisson_model, svr_model, scaler
    )

    p_val = float(poisson_pred[0])
    r_val = float(svr_resid_pred[0])
    h_val = float(hybrid_pred[0])
    raw_val = float(raw_sum[0])

    count_pred, next_int, p_ge_next, p_eq_next = prob_next_integer_count(
        h_val, prob_threshold=prob_cutoff
    )

    st.divider()
    st.subheader("Prediction Results")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Predicted Count (Prob. Rule)", f"{count_pred:d}")
    m2.metric("Hybrid Expected Frequency", f"{h_val:.4f}")
    m3.metric(f"P(Count >= {next_int})", f"{p_ge_next * 100:.1f}%")
    m4.metric(f"P(Count == {next_int})", f"{p_eq_next * 100:.1f}%")

    s1, s2 = st.columns(2)
    s1.metric("Poisson Baseline Prediction", f"{p_val:.4f}")
    s2.metric("SVR Residual Adjustment", f"{r_val:+.4f}")

    if raw_val < 0.0:
        st.warning(
            f"Raw combined prediction ({raw_val:.4f}) was negative due to the SVR residual "
            "adjustment and has been clipped to 0.0000."
        )

    # ==========================================
    # High Claims Frequency Risk Factor Report
    # ==========================================
    st.divider()
    st.subheader("High Claims Frequency Risk Factor Report")

    global_risk_df = build_global_risk_factors_table(
        poisson_model, svr_model, feature_columns
    )
    cust_risk_df = build_customer_risk_breakdown(
        X_input, poisson_model, svr_model, scaler, feature_columns
    )

    train_hybrid = np.asarray(ref_stats.get("train_hybrid_pred", []), dtype=float)
    if train_hybrid.size > 0:
        pct = percentile_rank(train_hybrid, h_val)
        if pct >= 75.0:
            risk_tier = f"High Risk ({pct:.1f}th percentile)"
        elif pct >= 40.0:
            risk_tier = f"Moderate Risk ({pct:.1f}th percentile)"
        else:
            risk_tier = f"Low Risk ({pct:.1f}th percentile)"
    else:
        y_mean = float(ref_stats.get("y_train_mean", 0.25))
        if h_val >= y_mean * 1.5:
            risk_tier = "High Risk (Above 1.5x Benchmark Mean)"
        elif h_val >= y_mean * 0.8:
            risk_tier = "Moderate Risk (Near Benchmark Mean)"
        else:
            risk_tier = "Low Risk (Below Benchmark Mean)"

    elevating_df = cust_risk_df[cust_risk_df["Customer Risk Impact"] == "Elevates Claims Risk"]
    mitigating_df = cust_risk_df[cust_risk_df["Customer Risk Impact"] == "Lowers Claims Risk"]

    r_col1, r_col2 = st.columns(2)
    with r_col1:
        st.markdown(f"**Customer Risk Classification:** `{risk_tier}`")
        if elevating_df.empty:
            st.success("No customer attributes strongly elevate predicted claims frequency above baseline.")
        else:
            st.warning(
                "Primary Risk-Elevating Factors for This Customer:\n"
                + "\n".join(
                    f"- **{row['Feature']}** (value = `{row['Customer Value']}`): "
                    f"multiplies Poisson rate by **{row['Rate Multiplier (exp)']:.2f}x** "
                    f"(SVR residual effect: `{row['SVR Residual Contribution']:+.4f}`)"
                    for _, row in elevating_df.iterrows()
                )
            )

    with r_col2:
        st.markdown("**Risk-Mitigating Attributes for This Customer:**")
        if mitigating_df.empty:
            st.info("No individual features substantially reduce risk below the baseline profile.")
        else:
            st.info(
                "\n".join(
                    f"- **{row['Feature']}** (value = `{row['Customer Value']}`): "
                    f"multiplies Poisson rate by **{row['Rate Multiplier (exp)']:.2f}x** "
                    f"(SVR residual effect: `{row['SVR Residual Contribution']:+.4f}`)"
                    for _, row in mitigating_df.iterrows()
                )
            )

    rtab1, rtab2 = st.tabs(
        [
            "Customer Feature Contribution Table",
            "Portfolio-Wide High-Risk Drivers (Poisson IRR & SVR)",
        ]
    )

    with rtab1:
        st.caption(
            "Shows how each entered customer feature shifts the Poisson expected rate and the Linear SVR residual."
        )
        st.dataframe(cust_risk_df, use_container_width=True, hide_index=True)

    with rtab2:
        st.caption(
            "Ranked by Incidence Rate Ratio (IRR = exp(beta)). IRR > 1.0 indicates higher claims frequency risk."
        )
        st.dataframe(global_risk_df, use_container_width=True, hide_index=True)
        chart_df = global_risk_df.set_index("Risk Factor")[["Poisson Beta", "Linear SVR Weight (Scaled)"]]
        st.bar_chart(chart_df)

    report_text = format_text_risk_report(
        user_inputs,
        h_val,
        p_val,
        r_val,
        count_pred,
        next_int,
        p_ge_next,
        risk_tier,
        global_risk_df,
        cust_risk_df,
    )
    st.download_button(
        label="Download Risk Factor Report (.txt)",
        data=report_text,
        file_name="claims_frequency_risk_report.txt",
        mime="text/plain",
    )

    # ==========================================
    # Behavior, Stability & Calibration Checks
    # ==========================================
    st.divider()
    st.subheader("Model Behavior, Stability & Calibration Diagnostics")

    if not ref_stats:
        st.info(
            "Add `reference_stats` in your training script and re-save `hybrid_claims_model.pkl` "
            "to enable training/test distribution comparisons, percentile ranking, and category share checks."
        )
    else:
        tab1, tab2, tab3, tab4 = st.tabs(
            [
                "Calibration & Percentile",
                "Out-of-Distribution (OOD)",
                "Residual & Agreement",
                "Local Sensitivity",
            ]
        )

        with tab1:
            test_hybrid = np.asarray(ref_stats.get("test_hybrid_pred", []), dtype=float)
            y_train_mean = ref_stats.get("y_train_mean")
            train_mean_pred = ref_stats.get("train_mean_pred_hybrid")
            test_mean_pred = ref_stats.get("test_mean_pred_hybrid")

            c1, c2, c3 = st.columns(3)
            if train_hybrid.size > 0:
                c1.metric(
                    "Train Prediction Percentile",
                    f"{percentile_rank(train_hybrid, h_val):.1f}th",
                )
            if test_hybrid.size > 0:
                c2.metric(
                    "Test Prediction Percentile",
                    f"{percentile_rank(test_hybrid, h_val):.1f}th",
                )
            if y_train_mean is not None and train_mean_pred is not None:
                c3.metric(
                    "Train Mean Pred vs. Actual",
                    f"{float(train_mean_pred):.4f} / {float(y_train_mean):.4f}",
                )

            cal_rows = []
            if y_train_mean is not None:
                cal_rows.append(
                    {
                        "Benchmark": "Observed Train Mean Claims_Frequency",
                        "Value": round(float(y_train_mean), 4),
                    }
                )
            if "y_train_zero_rate" in ref_stats:
                cal_rows.append(
                    {
                        "Benchmark": "Observed Train Zero-Claim Share",
                        "Value": f"{float(ref_stats['y_train_zero_rate']) * 100:.1f}%",
                    }
                )
            if train_mean_pred is not None:
                cal_rows.append(
                    {
                        "Benchmark": "Model Mean Hybrid Prediction (Train)",
                        "Value": round(float(train_mean_pred), 4),
                    }
                )
            if test_mean_pred is not None:
                cal_rows.append(
                    {
                        "Benchmark": "Model Mean Hybrid Prediction (Test)",
                        "Value": round(float(test_mean_pred), 4),
                    }
                )
            if cal_rows:
                st.dataframe(pd.DataFrame(cal_rows), use_container_width=True, hide_index=True)

        with tab2:
            ood_df = build_ood_table(X_input, ref_stats)
            if not ood_df.empty:
                st.dataframe(ood_df, use_container_width=True, hide_index=True)
                flagged = ood_df[ood_df["Range Check"] != "Within Typical Range"]
                if not flagged.empty:
                    st.warning(
                        f"{len(flagged)} numeric feature(s) sit outside typical training bounds—interpret "
                        "the prediction with extra caution."
                    )

            combo_cols = ref_stats.get("combo_cols", [])
            combo_shares = ref_stats.get("category_combo_shares", {})
            if combo_cols and combo_shares:
                combo_key = " | ".join(
                    f"{c}={int(round(float(X_input[c].iloc[0])))}"
                    for c in combo_cols
                    if c in X_input.columns
                )
                share = float(combo_shares.get(combo_key, 0.0))
                st.metric("Training Share of Selected Category Profile", f"{share * 100:.2f}%")
                if share < 0.01:
                    st.info("This exact categorical combination appears in less than 1% of the training set.")

        with tab3:
            train_resids = np.asarray(ref_stats.get("train_residuals", []), dtype=float)
            resid_std = float(np.std(train_resids)) if train_resids.size > 0 else np.nan
            rel_mag = (abs(r_val) / p_val * 100.0) if p_val > 1e-9 else np.nan

            r1, r2, r3 = st.columns(3)
            r1.metric("SVR Residual Adjustment", f"{r_val:+.4f}")
            r2.metric(
                "|SVR Residual| / Poisson Base",
                f"{rel_mag:.1f}%" if not np.isnan(rel_mag) else "N/A",
            )
            r3.metric(
                "Train Residual Std. Dev.",
                f"{resid_std:.4f}" if not np.isnan(resid_std) else "N/A",
            )

            if not np.isnan(resid_std) and abs(r_val) > 2.0 * resid_std:
                st.warning(
                    "SVR residual adjustment exceeds 2x the training residual standard deviation, "
                    "indicating a strong departure from the Poisson baseline."
                )

        with tab4:
            st.caption(
                "One-at-a-time input changes holding all other features fixed to check local responsiveness."
            )
            sens_df = build_sensitivity_table(
                user_inputs, artifacts, poisson_model, svr_model, scaler
            )
            st.dataframe(sens_df, use_container_width=True, hide_index=True)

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

        p_pred, _, h_pred, _ = predict_hybrid(X_eval, poisson_model, svr_model, scaler)
        metrics_table = pd.DataFrame(
            {
                "Poisson GLM": compute_regression_metrics(y_eval, p_pred),
                "Hybrid (Poisson + SVR)": compute_regression_metrics(y_eval, h_pred),
            }
        ).T

        st.markdown("**Evaluation Metrics on Uploaded Dataset**")
        st.dataframe(metrics_table.round(6), use_container_width=True)
