# app.py - Streamlit app for Bid Fee Prediction (robust & dynamic)
import os
import streamlit as st
import pandas as pd
import numpy as np
import joblib
from io import BytesIO

st.set_page_config(page_title="GSS Bid Fee Predictor", layout="wide")

st.title("🏗️ GSS Bid Fee Prediction")
st.write("Interactive app to predict Bid Fee using the tuned XGBoost pipeline.")

# -------------------------
# Model load (robust path)
# -------------------------
@st.cache_resource
def load_model_safe(model_filename="xgb_bid_pipeline_tuned.pkl"):
    # build absolute path relative to this file
    base_dir = os.path.dirname(__file__)
    model_path = os.path.join(base_dir, model_filename)

    if not os.path.exists(model_path):
        # try current working directory as fallback
        if os.path.exists(model_filename):
            model_path = os.path.abspath(model_filename)
        else:
            raise FileNotFoundError(
                f"Model file not found. Expected at: {model_path}\n"
                "Place the .pkl in this folder or update model filename."
            )

    model = joblib.load(model_path)
    return model, model_path

# load and show status
try:
    model, model_path = load_model_safe()
    st.success(f"✅ Model loaded from `{model_path}`")
except Exception as e:
    st.error("❌ Could not load model.")
    st.exception(e)
    st.stop()

# -------------------------
# Inspect expected features
# -------------------------
def get_expected_features(loaded_pipeline):
    """
    Try to extract the feature names that the pipeline expects.
    Works if pipeline contains a fitted preprocessor with feature_names_in_.
    Returns list (possibly empty).
    """
    # if pipeline object (sklearn Pipeline)
    try:
        if hasattr(loaded_pipeline, "named_steps") and "preprocessor" in loaded_pipeline.named_steps:
            pre = loaded_pipeline.named_steps["preprocessor"]
            # ColumnTransformer and transformers often have attribute feature_names_in_
            if hasattr(pre, "feature_names_in_"):
                return list(pre.feature_names_in_)
            # ColumnTransformer may not expose feature_names_in_ directly; check underlying transformers
            # fallback: try the pipeline's feature_names_in_ (some versions store it)
            if hasattr(loaded_pipeline, "feature_names_in_"):
                return list(loaded_pipeline.feature_names_in_)
    except Exception:
        pass

    # direct model (if not pipeline)
    try:
        if hasattr(loaded_pipeline, "feature_names_in_"):
            return list(loaded_pipeline.feature_names_in_)
    except Exception:
        pass

    # nothing found
    return []

expected_features = get_expected_features(model)
if expected_features:
    st.info(f"Model expects {len(expected_features)} features (auto-detected).")
else:
    st.warning("Model expected feature names could not be auto-detected. "
               "You can upload a sample CSV with column names or manually enter features below.")
    # let user optionally upload a CSV to infer columns
uploaded_sample = st.file_uploader("Upload a sample CSV (optional) to infer feature columns", type=["csv"])
if uploaded_sample is not None:
    try:
        sample_df = pd.read_csv(uploaded_sample, nrows=5)
        expected_features = list(sample_df.columns)
        st.success(f"Inferred {len(expected_features)} columns from uploaded sample.")
    except Exception as e:
        st.error("Could not read uploaded CSV.")
        st.exception(e)

# -------------------------
# Sidebar: Batch upload or single-row
# -------------------------
st.sidebar.header("Options")
mode = st.sidebar.radio("Mode", ["Single prediction (form)", "Batch prediction (CSV)"])

# Helper: convert user-entered string to number if possible
def smart_cast(val):
    if val is None or (isinstance(val, str) and val.strip() == ""):
        return np.nan
    # try int then float
    try:
        iv = int(val)
        return iv
    except Exception:
        pass
    try:
        fv = float(val)
        return fv
    except Exception:
        pass
    return val  # keep string

# -------------------------
# Batch prediction block
# -------------------------
if mode == "Batch prediction (CSV)":
    st.subheader("Batch prediction")
    uploaded = st.file_uploader("Upload CSV for batch prediction", type=["csv"])
    if uploaded is not None:
        try:
            df = pd.read_csv(uploaded)
            st.write("Preview of uploaded data:")
            st.dataframe(df.head())

            if st.button("🔮 Predict for uploaded CSV"):
                # predict (pipeline will handle preprocessing)
                preds_log = model.predict(df)
                preds = np.exp(preds_log)
                df_out = df.copy()
                df_out["Predicted_BidFee"] = np.round(preds, 2)
                st.success("Predictions complete. Preview:")
                st.dataframe(df_out.head(20))

                # download button
                csv_bytes = df_out.to_csv(index=False).encode("utf-8")
                st.download_button("📥 Download predictions CSV", csv_bytes, "predictions.csv", "text/csv")
        except Exception as e:
            st.error("Error while running batch prediction.")
            st.exception(e)

# -------------------------
# Single prediction block (dynamic form)
# -------------------------
else:
    st.subheader("Single prediction (fill form)")

    if expected_features:
        st.write("Enter values for the required features below. Leave blank for N/A (will be imputed).")
        user_inputs = {}
        # create two-column layout for many fields
        cols = st.columns(2)
        for i, feat in enumerate(expected_features):
            col = cols[i % 2]
            # render input; default empty string
            val = col.text_input(feat, value="")
            user_inputs[feat] = val

        if st.button("🔮 Predict (single)"):
            # build dataframe
            row = {}
            for k, v in user_inputs.items():
                row[k] = smart_cast(v)
            input_df = pd.DataFrame([row])

            # show preview
            st.write("Input preview (after simple type inference):")
            st.dataframe(input_df.T.rename(columns={0: "value"}))

            try:
                preds_log = model.predict(input_df)
                pred = float(np.exp(preds_log)[0])
                st.success(f"💰 Predicted Bid Fee: {pred:,.2f}")
            except Exception as e:
                st.error("Prediction failed — model may expect different columns / dtypes.")
                st.exception(e)

    else:
        st.info("No feature list detected. You can either upload a CSV for batch prediction (see left) "
                "or manually enter a small set of common fields below to craft example input.")

        # minimal manual form fallback (subset of features commonly used)
        with st.form("manual_form"):
            st.write("Minimal fields (fallback):")
            TargetTime = st.number_input("TargetTime", value=40.0)
            DistanceInMiles = st.number_input("DistanceInMiles", value=5.0)
            JobCount = st.number_input("JobCount", value=10)
            AverageHouseValue = st.number_input("AverageHouseValue", value=300000)
            IncomePerHousehold = st.number_input("IncomePerHousehold", value=80000)
            ZipCode = st.text_input("ZipCode", value="20190")
            Market = st.text_input("Market", value="NVA")
            BidStatusName = st.text_input("BidStatusName", value="Open")
            submit = st.form_submit_button("🔮 Predict (fallback)")

        if submit:
            input_df = pd.DataFrame([{
                "TargetTime": TargetTime,
                "DistanceInMiles": DistanceInMiles,
                "JobCount": JobCount,
                "AverageHouseValue": AverageHouseValue,
                "IncomePerHousehold": IncomePerHousehold,
                "ZipCode": ZipCode,
                "Market": Market,
                "BidStatusName": BidStatusName
            }])
            st.write("Input preview:")
            st.dataframe(input_df)
            try:
                preds_log = model.predict(input_df)
                pred = float(np.exp(preds_log)[0])
                st.success(f"💰 Predicted Bid Fee: {pred:,.2f}")
            except Exception as e:
                st.error("Prediction failed — pipeline expects different columns/dtypes.")
                st.exception(e)

# -------------------------
# Footer: debug info and tips
# -------------------------
st.write("---")
st.write("📌 Tips:")
st.write("- If single prediction fails due to missing columns, upload a sample training CSV (same columns used for model training) and use batch prediction.")
st.write("- To host publicly, push this repo to GitHub and use Streamlit Cloud or Dockerize the app for Azure/AWS.")
st.write("📂 Current working directory:", os.getcwd())
