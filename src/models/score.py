import numpy as np
import pandas as pd

from src.config import COLS, FORECAST_HORIZON_MONTHS, USE_LOG_TARGET, CLIP_NEGATIVE_PREDICTIONS_TO_ZERO
from src.features.build_features import get_feature_columns


def build_future_scoring_frame(feature_df: pd.DataFrame):
    """
    Keep only the latest available row per customer.
    That row will predict the TOTAL of the next 3 months.
    """
    latest = (
        feature_df.sort_values([COLS["customer"], "Month"])
                  .groupby(COLS["customer"], as_index=False)
                  .tail(1)
                  .copy()
    )

    latest["forecast_start_month"] = latest["Month"] + pd.DateOffset(months=1)
    latest["forecast_end_month"] = latest["Month"] + pd.DateOffset(months=FORECAST_HORIZON_MONTHS)
    latest["forecast_horizon_days"] = 30

    return latest


def score_future(model, train_columns, future_df, applied_log_transform):
    categorical_features, numeric_features = get_feature_columns()
    categorical_features = [c for c in categorical_features if c in future_df.columns]
    numeric_features = [c for c in numeric_features if c in future_df.columns]

    X_future_raw = future_df[categorical_features + numeric_features].copy()
    X_future = pd.get_dummies(X_future_raw, columns=categorical_features, dummy_na=True)
    X_future = X_future.reindex(columns=train_columns, fill_value=0)

    pred = model.predict(X_future)

    if applied_log_transform:
        pred = np.expm1(pred)

    if CLIP_NEGATIVE_PREDICTIONS_TO_ZERO:
        pred = np.maximum(pred, 0)

    out = future_df.copy()
    out["next_period_prediction"] = pred
    out["next_quarter_prediction"] = pred

    # Keep customer-level output only, but include useful feature columns
    output_cols = [
        COLS["customer"],
        "Month",
        "forecast_start_month",
        "forecast_end_month",
        "forecast_horizon_days",
        "next_period_prediction",
        "next_quarter_prediction",

        # business descriptors
        COLS["customer_type"],
        COLS["apr"],
        COLS["subregion"],
        COLS["industry"],
        "dominant_business_segment",

        # key opportunity / PAM features
        "pam_swc",
        "pam_itd",
        "pam_lfs",
        "pam_total",
        "pam_swc_share",
        "pam_itd_share",
        "pam_lfs_share",
        "penetration_ratio",
        "headroom_value",
        "is_highly_penetrated",

        # key behavior / historical features
        "lag_1",
        "lag_3",
        "lag_6",
        "lag_12",
        "roll_mean_3",
        "roll_mean_12",
        "mom_1_vs_3",
        "mom_3_vs_6",
        "recency_months",
        "freq_active_months_12",
        "monetary_12",
        "avg_monthly_monetary_12",
        "avg_active_month_value_12",
        "zero_ratio_12",
        "negative_ratio_12",
        "cv_12",

        # segment mix features
        "seg_swc_share12",
        "seg_itd_share12",
        "seg_lfs_share12"
    ]

    output_cols = [c for c in output_cols if c in out.columns]
    out = out[output_cols].copy()

    # if duplicates still exist for any reason, collapse to customer level
    out = (
        out.groupby(COLS["customer"], as_index=False)
        .first()
    )

    return out


def build_feature_importance_df(model, train_columns):
    """
    Build a dataframe with feature importance from XGBoost.
    """
    importance = pd.DataFrame({
        "feature": train_columns,
        "importance": model.feature_importances_
    })

    # sort descending
    importance = importance.sort_values("importance", ascending=False)

    return importance
