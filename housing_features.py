"""Shared feature engineering for the California housing model."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

RAW_FEATURES = [
    "MedInc",
    "HouseAge",
    "AveRooms",
    "AveBedrms",
    "Population",
    "AveOccup",
    "Latitude",
    "Longitude",
]

DEFAULT_FEATURE_COLUMNS = [
    *RAW_FEATURES,
    "bedrooms_ratio",
    "rooms_per_person",
    "income_group",
]


def engineer_features(
    df: pd.DataFrame,
    feature_columns: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Return model-ready numeric features in the requested fitted-model order.

    Non-numeric cells and infinite values are coerced to missing values so the
    fitted pipeline's imputer can handle them. Required input columns must exist.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame.")
    if not df.columns.is_unique:
        raise ValueError("Input DataFrame column names must be unique.")

    missing_columns = [column for column in RAW_FEATURES if column not in df.columns]
    if missing_columns:
        raise ValueError(
            "Missing required raw feature column(s): " + ", ".join(missing_columns)
        )

    requested_columns = (
        list(DEFAULT_FEATURE_COLUMNS) if feature_columns is None else list(feature_columns)
    )
    if len(set(requested_columns)) != len(requested_columns):
        raise ValueError("feature_columns must not contain duplicate names.")
    if not requested_columns:
        raise ValueError("feature_columns must contain at least one feature name.")
    unsupported_columns = [
        column for column in requested_columns if column not in DEFAULT_FEATURE_COLUMNS
    ]
    if unsupported_columns:
        raise ValueError(
            "Unsupported model feature column(s): " + ", ".join(unsupported_columns)
        )

    features = df.loc[:, RAW_FEATURES].copy()
    features = features.apply(pd.to_numeric, errors="coerce")
    features = features.replace([np.inf, -np.inf], np.nan)

    features["bedrooms_ratio"] = features["AveBedrms"] / features["AveRooms"].replace(
        0, np.nan
    )
    features["rooms_per_person"] = features["AveRooms"] / features["AveOccup"].replace(
        0, np.nan
    )
    features["income_group"] = pd.cut(
        features["MedInc"],
        bins=[-np.inf, 1.5, 3.0, 4.5, 6.0, np.inf],
        labels=False,
    ).astype(float)
    features = features.replace([np.inf, -np.inf], np.nan)

    return features.loc[:, requested_columns]
