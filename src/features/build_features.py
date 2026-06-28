import numpy as np
import pandas as pd

from src.config import COLS, FORECAST_HORIZON_MONTHS


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["month_num"] = out["Month"].dt.month
    out["quarter_num"] = out["Month"].dt.quarter
    out["year_num"] = out["Month"].dt.year
    out["is_quarter_end_month"] = out["Month"].dt.month.isin([3, 6, 9, 12]).astype(int)
    out["time_index"] = ((out["Month"].dt.year - out["Month"].dt.year.min()) * 12) + out["Month"].dt.month
    return out


def add_segment_mix_features(customer_month_df: pd.DataFrame,
                             segment_monthly_df: pd.DataFrame) -> pd.DataFrame:
    """
    Create trailing segment mix per customer:
    share of bookings from SWC / ITD / LFS based on trailing 12 months.
    """
    seg_pivot = (
        segment_monthly_df.pivot_table(
            index=["Month", COLS["customer"]],
            columns=COLS["business_segment"],
            values=COLS["bookings"],
            aggfunc="sum",
            fill_value=0
        )
        .reset_index()
    )

    # ensure expected columns exist
    for seg_col in [
        "SOFTWARE & CONTROL",
        "INTELLIGENT DEVICES",
        "LIFECYCLE SERVICES"
    ]:
        if seg_col not in seg_pivot.columns:
            seg_pivot[seg_col] = 0

    seg_pivot = seg_pivot.sort_values([COLS["customer"], "Month"])

    for seg_col, short_name in [
        ("SOFTWARE & CONTROL", "swc"),
        ("INTELLIGENT DEVICES", "itd"),
        ("LIFECYCLE SERVICES", "lfs")
    ]:
        seg_pivot[f"seg_{short_name}_sum12"] = (
            seg_pivot.groupby(COLS["customer"])[seg_col]
                     .transform(lambda s: s.shift(1).rolling(12, min_periods=1).sum())
        )

    seg_pivot["seg_total_sum12"] = (
        seg_pivot["seg_swc_sum12"] +
        seg_pivot["seg_itd_sum12"] +
        seg_pivot["seg_lfs_sum12"]
    )

    for short_name in ["swc", "itd", "lfs"]:
        seg_pivot[f"seg_{short_name}_share12"] = np.where(
            seg_pivot["seg_total_sum12"] > 0,
            seg_pivot[f"seg_{short_name}_sum12"] / seg_pivot["seg_total_sum12"],
            np.nan
        )

    out = customer_month_df.merge(
        seg_pivot[
            [
                "Month",
                COLS["customer"],
                "seg_swc_share12",
                "seg_itd_share12",
                "seg_lfs_share12"
            ]
        ],
        on=["Month", COLS["customer"]],
        how="left"
    )

    return out


def add_lag_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    y = COLS["bookings"]
    cust = COLS["customer"]

    for lag in [1, 3, 6, 12]:
        out[f"lag_{lag}"] = out.groupby(cust)[y].shift(lag)

    for win in [3, 12]:
        out[f"roll_mean_{win}"] = (
            out.groupby(cust)[y]
               .transform(lambda s: s.shift(1).rolling(win, min_periods=1).mean())
        )
        out[f"roll_std_{win}"] = (
            out.groupby(cust)[y]
               .transform(lambda s: s.shift(1).rolling(win, min_periods=1).std())
        )
        out[f"roll_sum_{win}"] = (
            out.groupby(cust)[y]
               .transform(lambda s: s.shift(1).rolling(win, min_periods=1).sum())
        )

    out["mom_1_vs_3"] = out["lag_1"] - out["lag_3"]
    out["mom_3_vs_6"] = out["lag_3"] - out["lag_6"]

    return out


def add_rfm_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    y = COLS["bookings"]
    cust = COLS["customer"]

    out["is_active_month"] = (out[y] > 0).astype(int)

    for win in [3, 6, 12]:
        out[f"freq_active_months_{win}"] = (
            out.groupby(cust)["is_active_month"]
               .transform(lambda s: s.shift(1).rolling(win, min_periods=1).sum())
        )

    for win in [3, 6, 12]:
        out[f"monetary_{win}"] = (
            out.groupby(cust)[y]
               .transform(lambda s: s.shift(1).rolling(win, min_periods=1).sum())
        )

    out["avg_monthly_monetary_12"] = out["monetary_12"] / 12.0

    out["avg_active_month_value_12"] = np.where(
        out["freq_active_months_12"] > 0,
        out["monetary_12"] / out["freq_active_months_12"],
        np.nan
    )

    out["recency_months"] = np.nan

    for account, idx in out.groupby(cust).groups.items():
        temp = out.loc[idx].sort_values("Month").copy()
        flags = temp["is_active_month"].values
        recency_values = []
        months_since = np.nan

        for i in range(len(temp)):
            if i == 0:
                recency_values.append(np.nan)
            else:
                if flags[i - 1] == 1:
                    months_since = 0
                elif pd.isna(months_since):
                    months_since = np.nan
                else:
                    months_since += 1
                recency_values.append(months_since)

        out.loc[temp.index, "recency_months"] = recency_values

    return out


def add_behavioral_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    y = COLS["bookings"]
    cust = COLS["customer"]

    out["zero_month_flag"] = (out[y] == 0).astype(int)
    out["negative_month_flag"] = (out[y] < 0).astype(int)

    for win in [6, 12]:
        out[f"zero_ratio_{win}"] = (
            out.groupby(cust)["zero_month_flag"]
               .transform(lambda s: s.shift(1).rolling(win, min_periods=1).mean())
        )

    out["negative_ratio_12"] = (
        out.groupby(cust)["negative_month_flag"]
           .transform(lambda s: s.shift(1).rolling(12, min_periods=1).mean())
    )

    out["cv_12"] = np.where(
        out["roll_mean_12"].abs() > 1e-9,
        out["roll_std_12"] / out["roll_mean_12"],
        np.nan
    )

    return out


def add_pam_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    out["pam_swc_share"] = np.where(out["pam_total"] > 0, out["pam_swc"] / out["pam_total"], np.nan)
    out["pam_itd_share"] = np.where(out["pam_total"] > 0, out["pam_itd"] / out["pam_total"], np.nan)
    out["pam_lfs_share"] = np.where(out["pam_total"] > 0, out["pam_lfs"] / out["pam_total"], np.nan)

    out["penetration_ratio"] = np.where(
        out["pam_total"].abs() > 1e-9,
        out["monetary_12"] / out["pam_total"],
        np.nan
    )

    out["headroom_value"] = out["pam_total"] - out["monetary_12"]
    out["is_highly_penetrated"] = np.where(out["penetration_ratio"] >= 0.8, 1, 0)

    return out


def create_target(df: pd.DataFrame) -> pd.DataFrame:
    """
    Target = sum of the next horizon months for each customer.
    With the default configuration, this becomes a 30-day / 1-month ahead target.
    """
    out = df.copy()
    cust = COLS["customer"]
    y = COLS["bookings"]
    horizon = max(1, int(FORECAST_HORIZON_MONTHS))

    horizon_series = []
    for i in range(1, horizon + 1):
        horizon_series.append(out.groupby(cust)[y].shift(-i))

    if horizon_series:
        out["target_future"] = pd.concat(horizon_series, axis=1).sum(axis=1)
    else:
        out["target_future"] = np.nan

    return out


def add_sample_weights(df: pd.DataFrame) -> pd.DataFrame:
    """
    Placeholder only.
    We will later replace with the weighting system you want.
    """
    out = df.copy()
    out["sample_weight"] = 1.0
    return out


def build_feature_dataset(customer_month_df: pd.DataFrame,
                          segment_monthly_df: pd.DataFrame) -> pd.DataFrame:
    df = customer_month_df.copy()
    df = add_time_features(df)
    df = add_segment_mix_features(df, segment_monthly_df)
    df = add_lag_features(df)
    df = add_rfm_features(df)
    df = add_behavioral_features(df)
    df = add_pam_features(df)
    df = create_target(df)
    df = add_sample_weights(df)
    return df


def get_feature_columns():
    # Keep only low/medium-cardinality business descriptors.
    # REMOVE customer name, city, office, country to avoid hundreds of dummies and overfitting.
    categorical_features = [
        COLS["customer_type"],
        COLS["apr"],
        COLS["subregion"],
        COLS["industry"],
        COLS["planning_segment"],
        "dominant_business_segment"
    ]

    numeric_features = [
        # time context
        "month_num",
        "quarter_num",
        "is_quarter_end_month",

        # core memory
        "lag_1",
        "lag_3",
        "lag_6",
        "lag_12",

        # rolling behavior
        "roll_mean_3",
        "roll_mean_12",
        "roll_std_12",

        # momentum
        "mom_1_vs_3",
        "mom_3_vs_6",

        # RFM
        "recency_months",
        "freq_active_months_12",
        "monetary_12",
        "avg_monthly_monetary_12",
        "avg_active_month_value_12",

        # behavior / quality
        "zero_ratio_12",
        "negative_ratio_12",
        "cv_12",

        # PAM / opportunity
        "pam_total",
        "pam_swc_share",
        "pam_itd_share",
        "pam_lfs_share",
        "penetration_ratio",
        "headroom_value",
        "is_highly_penetrated",

        # trailing business mix
        "seg_swc_share12",
        "seg_itd_share12",
        "seg_lfs_share12",
    ]

    return categorical_features, numeric_features