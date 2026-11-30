"""Streamlit dashboard for California housing value predictions."""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from housing_features import DEFAULT_FEATURE_COLUMNS, RAW_FEATURES, engineer_features

ROOT = Path(__file__).resolve().parent
BEST_MODEL_PATH = ROOT / "best_model.pkl"
FEATURE_COLUMNS_PATH = ROOT / "feature_columns.pkl"
TRAIN_DATA_PATH = ROOT / "train.csv"
MODEL_ARTIFACTS = {
    "Linear Regression": "linear_regression.pkl",
    "Ridge": "ridge.pkl",
    "K-Nearest Neighbors": "knn_regressor.pkl",
    "Decision Tree": "decision_tree_regressor.pkl",
    "Random Forest": "random_forest_regressor.pkl",
    "Gradient Boosting": "gradient_boosting_regressor.pkl",
    "Support Vector Regressor": "support_vector_regressor.pkl",
}

PRESETS: dict[str, dict[str, float]] = {
    "Bay Area High-Income": {
        "MedInc": 8.5,
        "HouseAge": 35.0,
        "AveRooms": 6.0,
        "AveBedrms": 1.1,
        "Population": 1200.0,
        "AveOccup": 2.8,
        "Latitude": 37.77,
        "Longitude": -122.42,
    },
    "Central Valley Suburb": {
        "MedInc": 3.2,
        "HouseAge": 30.0,
        "AveRooms": 5.5,
        "AveBedrms": 1.1,
        "Population": 1500.0,
        "AveOccup": 2.9,
        "Latitude": 36.7,
        "Longitude": -119.8,
    },
    "Southern California Coastal": {
        "MedInc": 6.2,
        "HouseAge": 25.0,
        "AveRooms": 5.2,
        "AveBedrms": 1.0,
        "Population": 1800.0,
        "AveOccup": 3.0,
        "Latitude": 33.85,
        "Longitude": -118.2,
    },
}

INPUT_LABELS = {
    "MedInc": "Median income (in $10,000s)",
    "HouseAge": "Median house age (years)",
    "AveRooms": "Average rooms per household",
    "AveBedrms": "Average bedrooms per household",
    "Population": "Block population",
    "AveOccup": "Average occupants per household",
    "Latitude": "Latitude",
    "Longitude": "Longitude",
}
INPUT_STEPS = {
    "MedInc": 0.1,
    "HouseAge": 1.0,
    "AveRooms": 0.1,
    "AveBedrms": 0.1,
    "Population": 50.0,
    "AveOccup": 0.1,
    "Latitude": 0.01,
    "Longitude": 0.01,
}
FALLBACK_BOUNDS = {
    "MedInc": (0.0, 20.0),
    "HouseAge": (0.0, 52.0),
    "AveRooms": (0.1, 100.0),
    "AveBedrms": (0.1, 20.0),
    "Population": (0.0, 40000.0),
    "AveOccup": (0.1, 600.0),
    "Latitude": (32.0, 42.5),
    "Longitude": (-125.0, -114.0),
}
FALLBACK_DEFAULTS = {
    "MedInc": 3.5,
    "HouseAge": 25.0,
    "AveRooms": 5.0,
    "AveBedrms": 1.0,
    "Population": 1400.0,
    "AveOccup": 3.0,
    "Latitude": 35.0,
    "Longitude": -119.5,
}

st.set_page_config(
    page_title="California Housing Value Predictor",
    layout="wide",
)
st.markdown(
    """
    <style>
    .stApp { background: #ffffff; color: #111827; }
    [data-testid="stHeader"] { background: #ffffff; }
    [data-testid="stMetric"] {
        background: #f1f5f9; border: 1px solid #cbd5e1;
        padding: 1rem; border-radius: 0.6rem;
    }
    div.stButton > button, div.stDownloadButton > button {
        background: #123b70; color: #ffffff; border: 2px solid #123b70;
        font-weight: 700;
    }
    div.stButton > button:hover, div.stDownloadButton > button:hover {
        background: #0b274b; color: #ffffff;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_required_artifacts(
    model_path: str,
    feature_columns_path: str,
) -> tuple[Any, list[str]]:
    """Load the notebook's fitted best pipeline and its input feature order."""
    model = joblib.load(model_path)
    with Path(feature_columns_path).open("rb") as artifact:
        feature_columns = pickle.load(artifact)
    if not isinstance(feature_columns, (list, tuple)) or not all(
        isinstance(column, str) for column in feature_columns
    ):
        raise ValueError("feature_columns.pkl must contain a list of feature names.")
    if not feature_columns:
        raise ValueError("feature_columns.pkl contains no feature names.")
    if len(set(feature_columns)) != len(feature_columns):
        raise ValueError("feature_columns.pkl contains duplicate feature names.")
    if list(feature_columns) != DEFAULT_FEATURE_COLUMNS:
        raise ValueError(
            "feature_columns.pkl does not match the notebook's expected ordered "
            "11-feature schema."
        )
    if not callable(getattr(model, "predict", None)):
        raise ValueError("best_model.pkl does not contain a prediction-capable model.")
    model_feature_count = getattr(model, "n_features_in_", len(feature_columns))
    if model_feature_count != len(feature_columns):
        raise ValueError(
            "best_model.pkl input feature count does not match feature_columns.pkl."
        )
    return model, list(feature_columns)


@st.cache_resource
def load_model_artifact(path: str) -> Any:
    """Load an optional notebook-generated comparison pipeline."""
    model = joblib.load(path)
    if not callable(getattr(model, "predict", None)):
        raise ValueError(f"{Path(path).name} does not contain a prediction-capable model.")
    return model


@st.cache_data
def load_training_data(path: str) -> pd.DataFrame | None:
    """Load the optional labeled training file."""
    data_path = Path(path)
    if not data_path.is_file():
        return None
    return pd.read_csv(data_path)


def apply_preset() -> None:
    """Update live input widget state when a preset is selected."""
    preset = PRESETS.get(st.session_state.get("preset_selector", ""))
    if preset is not None:
        for feature, value in preset.items():
            st.session_state[f"input_{feature}"] = value


def input_bounds(
    feature: str,
    training_data: pd.DataFrame | None,
) -> tuple[float, float, float]:
    """Use observed data ranges and medians when available, with safe fallbacks."""
    fallback_min, fallback_max = FALLBACK_BOUNDS[feature]
    default = FALLBACK_DEFAULTS[feature]
    if training_data is not None and feature in training_data.columns:
        values = pd.to_numeric(training_data[feature], errors="coerce").dropna()
        if not values.empty:
            fallback_min = min(fallback_min, float(values.min()))
            fallback_max = max(fallback_max, float(values.max()))
            default = float(values.median())
    return fallback_min, fallback_max, default


def selected_estimator(model: Any) -> Any:
    """Return the final regressor from a fitted pipeline when present."""
    if hasattr(model, "named_steps") and model.named_steps:
        return list(model.named_steps.values())[-1]
    return model


def feature_importance_frame(
    model: Any,
    feature_columns: list[str],
) -> pd.DataFrame | None:
    """Build a feature-importance table for supported fitted regressors."""
    estimator = selected_estimator(model)
    if hasattr(estimator, "feature_importances_"):
        values = np.asarray(estimator.feature_importances_, dtype=float).reshape(-1)
        label = "Importance"
    elif hasattr(estimator, "coef_"):
        coefficients = np.asarray(estimator.coef_, dtype=float)
        values = (
            np.mean(np.abs(coefficients), axis=0)
            if coefficients.ndim > 1
            else np.abs(coefficients)
        ).reshape(-1)
        label = "Absolute coefficient"
    else:
        return None
    if len(values) != len(feature_columns):
        return None
    return (
        pd.DataFrame({"Feature": feature_columns, label: values})
        .sort_values(label, ascending=False)
        .reset_index(drop=True)
    )


def predict_frame(model: Any, raw_data: pd.DataFrame, feature_columns: list[str]) -> np.ndarray:
    """Engineer input columns and return model predictions."""
    model_features = engineer_features(raw_data, feature_columns)
    predictions = np.asarray(model.predict(model_features), dtype=float).reshape(-1)
    if len(predictions) != len(raw_data):
        raise ValueError("The selected model returned an unexpected number of predictions.")
    if not np.isfinite(predictions).all():
        raise ValueError("The selected model returned a non-finite prediction.")
    return predictions


st.title("California Housing Value Predictor")
st.caption(
    "Estimate median house value from neighborhood characteristics. "
    "The Kaggle target is measured in units of $100,000."
)
st.info(
    "Model artifacts use Python pickle/joblib serialization. Only load artifacts "
    "created by a notebook or source you trust."
)

missing_artifacts = [
    path.name
    for path in (BEST_MODEL_PATH, FEATURE_COLUMNS_PATH)
    if not path.is_file()
]
if missing_artifacts:
    st.error(
        "Required artifact(s) missing: "
        + ", ".join(missing_artifacts)
        + ". Run the regression notebook first, then restart this app."
    )
    st.stop()

try:
    best_model, feature_columns = load_required_artifacts(
        str(BEST_MODEL_PATH),
        str(FEATURE_COLUMNS_PATH),
    )
except (OSError, EOFError, ImportError, AttributeError, ValueError, pickle.UnpicklingError) as exc:
    st.error(f"Could not load the required model artifacts: {exc}")
    st.stop()

try:
    training_data = load_training_data(str(TRAIN_DATA_PATH))
except (OSError, pd.errors.ParserError, UnicodeDecodeError, ValueError) as exc:
    training_data = None
    training_data_error = str(exc)
else:
    training_data_error = ""

available_models = {
    label: ROOT / filename
    for label, filename in MODEL_ARTIFACTS.items()
    if (ROOT / filename).is_file()
}

with st.sidebar:
    st.header("Prediction setup")
    model_labels = ["Best model (notebook winner)", *available_models.keys()]
    selected_model_label = st.selectbox("Model", model_labels)
    st.caption("The batch prediction tab always uses the notebook's best model.")
    st.selectbox(
        "Quick preset",
        ["Custom", *PRESETS.keys()],
        key="preset_selector",
        on_change=apply_preset,
        help="Choose a scenario to populate the live estimator controls.",
    )

if selected_model_label == "Best model (notebook winner)":
    selected_model = best_model
    displayed_model_name = "Best model (notebook winner)"
else:
    artifact_path = available_models[selected_model_label]
    try:
        selected_model = load_model_artifact(str(artifact_path))
    except (
        OSError,
        EOFError,
        ImportError,
        AttributeError,
        ValueError,
        pickle.UnpicklingError,
    ) as exc:
        st.error(f"Could not load {artifact_path.name}: {exc}")
        st.stop()
    displayed_model_name = selected_model_label

live_tab, batch_tab, overview_tab = st.tabs(
    ["Live House Value Estimator", "Batch CSV Prediction", "Dataset Overview & Feature Insights"]
)

with live_tab:
    st.subheader("Neighborhood characteristics")
    st.caption("Adjust any preset values to explore how the selected model responds.")

    for feature in RAW_FEATURES:
        if f"input_{feature}" not in st.session_state:
            _, _, initial_value = input_bounds(feature, training_data)
            st.session_state[f"input_{feature}"] = initial_value

    left_inputs, right_inputs = st.columns(2)
    raw_values: dict[str, float] = {}
    for index, feature in enumerate(RAW_FEATURES):
        container = left_inputs if index % 2 == 0 else right_inputs
        lower, upper, _ = input_bounds(feature, training_data)
        widget_key = f"input_{feature}"
        with container:
            raw_values[feature] = st.number_input(
                INPUT_LABELS[feature],
                min_value=float(lower),
                max_value=float(upper),
                step=float(INPUT_STEPS[feature]),
                key=widget_key,
                format="%.4f" if feature in ("Latitude", "Longitude") else "%.2f",
            )

    if training_data is not None and all(
        feature in training_data.columns for feature in RAW_FEATURES
    ):
        reference_rows = []
        for feature in RAW_FEATURES:
            values = pd.to_numeric(training_data[feature], errors="coerce").dropna()
            if not values.empty:
                lower_quantile, upper_quantile = values.quantile([0.01, 0.99])
                reference_rows.append(
                    {
                        "Feature": feature,
                        "1st percentile": lower_quantile,
                        "Median": values.median(),
                        "99th percentile": upper_quantile,
                    }
                )
        if reference_rows:
            with st.expander("Training reference ranges (1st–99th percentiles)"):
                st.caption(
                    "Input defaults use training medians. Control bounds include observed "
                    "training extrema so unusual but valid neighborhoods remain selectable."
                )
                st.dataframe(pd.DataFrame(reference_rows).set_index("Feature"), width="stretch")

    model_input = engineer_features(pd.DataFrame([raw_values]), feature_columns)
    st.markdown("#### Derived features")
    ratio_col, rooms_col, income_col = st.columns(3)
    bedrooms_ratio = model_input["bedrooms_ratio"].iloc[0]
    ratio_col.metric(
        "Bedrooms ratio",
        "Unavailable" if pd.isna(bedrooms_ratio) else f"{bedrooms_ratio:.4f}",
    )
    rooms_per_person = model_input["rooms_per_person"].iloc[0]
    rooms_col.metric(
        "Rooms per person",
        "Unavailable" if pd.isna(rooms_per_person) else f"{rooms_per_person:.4f}",
    )
    income_group = model_input["income_group"].iloc[0]
    income_col.metric(
        "Income group (ordinal)",
        "Unavailable" if pd.isna(income_group) else str(int(income_group)),
    )

    try:
        prediction = float(selected_model.predict(model_input)[0])
    except (ValueError, TypeError) as exc:
        st.error(f"Prediction failed for the current inputs: {exc}")
    else:
        st.markdown("#### Estimated median house value")
        prediction_col, dollars_col = st.columns(2)
        prediction_col.metric("MedHouseVal ($100,000 units)", f"{prediction:.4f}")
        dollars_col.metric("Estimated value (USD)", f"${prediction * 100000:,.0f}")
        if prediction >= 5.00001:
            st.warning(
                "This estimate is at or above the dataset's approximate "
                "$500,001 target cap (5.00001)."
            )
        elif prediction >= 4.95:
            st.warning(
                "This estimate is close to the dataset's approximate "
                "$500,001 target cap (5.00001)."
            )

    st.markdown("#### Selected California location")
    st.map(pd.DataFrame({"latitude": [raw_values["Latitude"]], "longitude": [raw_values["Longitude"]]}))
    st.caption(f"Currently selected model: {displayed_model_name}")

with batch_tab:
    st.subheader("Predict from a CSV")
    st.write(
        "Upload a CSV with all eight raw feature columns. An `id` column and other "
        "extra columns are retained in the downloaded results."
    )
    uploaded_file = st.file_uploader(
        "Choose a CSV file",
        type=["csv"],
        key="batch_csv_upload",
    )
    if uploaded_file is not None:
        try:
            uploaded_data = pd.read_csv(uploaded_file)
        except (pd.errors.ParserError, UnicodeDecodeError, ValueError) as exc:
            st.error(f"Could not read the uploaded CSV: {exc}")
        else:
            missing_upload_columns = [
                feature for feature in RAW_FEATURES if feature not in uploaded_data.columns
            ]
            if missing_upload_columns:
                st.error(
                    "Uploaded CSV is missing required column(s): "
                    + ", ".join(missing_upload_columns)
                )
            elif not uploaded_data.columns.is_unique:
                st.error("Uploaded CSV must have unique column names.")
            else:
                invalid_cells: list[str] = []
                for feature in RAW_FEATURES:
                    converted = pd.to_numeric(uploaded_data[feature], errors="coerce")
                    invalid = uploaded_data[feature].notna() & (
                        converted.isna() | ~np.isfinite(converted)
                    )
                    if invalid.any():
                        invalid_cells.append(
                            f"{feature} ({int(invalid.sum())} non-numeric or non-finite value(s))"
                        )
                if invalid_cells:
                    st.error(
                        "Correct non-numeric values before predicting: "
                        + ", ".join(invalid_cells)
                    )
                else:
                    try:
                        batch_predictions = predict_frame(
                            best_model,
                            uploaded_data,
                            feature_columns,
                        )
                    except (ValueError, TypeError) as exc:
                        st.error(f"Batch prediction failed: {exc}")
                    else:
                        results = uploaded_data.copy()
                        results["Predicted_MedHouseVal"] = batch_predictions
                        results["Predicted_Value_USD"] = batch_predictions * 100000
                        st.success(f"Generated predictions for {len(results):,} row(s).")
                        st.dataframe(results.head(100), width="stretch")
                        st.download_button(
                            "Download predictions CSV",
                            data=results.to_csv(index=False).encode("utf-8"),
                            file_name="california_housing_predictions.csv",
                            mime="text/csv",
                        )

with overview_tab:
    st.subheader("Labeled training data")
    if training_data_error:
        st.error(f"Could not load train.csv: {training_data_error}")
    elif training_data is None:
        st.info("Place train.csv beside app.py to enable the dataset overview.")
    elif "MedHouseVal" not in training_data.columns or "MedInc" not in training_data.columns:
        st.error("train.csv must include MedHouseVal and MedInc for the overview.")
    else:
        kpi_row = st.columns(3)
        kpi_row[0].metric("Training rows", f"{len(training_data):,}")
        kpi_row[1].metric(
            "Median MedHouseVal",
            f"{training_data['MedHouseVal'].median():.4f}",
        )
        kpi_row[2].metric("Median MedInc", f"{training_data['MedInc'].median():.4f}")

        st.markdown("#### Target distribution")
        target_values = pd.to_numeric(training_data["MedHouseVal"], errors="coerce").dropna()
        target_values = target_values[np.isfinite(target_values)]
        if target_values.empty:
            st.error("train.csv does not contain any numeric MedHouseVal values.")
        else:
            histogram, bin_edges = np.histogram(target_values, bins=40)
            histogram_data = pd.DataFrame(
                {
                    "MedHouseVal range": [
                        f"{bin_edges[index]:.2f}–{bin_edges[index + 1]:.2f}"
                        for index in range(len(histogram))
                    ],
                    "Rows": histogram,
                }
            ).set_index("MedHouseVal range")
            st.bar_chart(histogram_data)

        st.markdown(f"#### Feature insights — {displayed_model_name}")
        importance = feature_importance_frame(selected_model, feature_columns)
        if importance is None:
            st.info("The selected model does not expose compatible feature importances or coefficients.")
        else:
            st.bar_chart(importance.set_index("Feature"))
            with st.expander("View feature importance values"):
                st.dataframe(importance, width="stretch")

        with st.expander("Training data preview"):
            st.dataframe(training_data.head(10), width="stretch")
