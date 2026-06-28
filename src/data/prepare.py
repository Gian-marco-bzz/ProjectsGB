import numpy as np
import pandas as pd

from src.config import COLS, SEGMENTS
from src.utils.fiscal_calendar import build_month_from_fiscal


def prepare_raw_dataframe(raw_df: pd.DataFrame) -> pd.DataFrame:
    df = raw_df.copy()

    # Build real month column from fiscal columns
    df = build_month_from_fiscal(
        df,
        fiscal_year_col=COLS["fiscal_year"],
        fiscal_month_col=COLS["fiscal_month_num"]
    )

    # Numeric conversions
    numeric_cols = [
        COLS["bookings"],
        COLS["ws_swc"],
        COLS["ws_itd"],
        COLS["ws_lfs"],
    ]

    for c in numeric_cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0)
    
    # Clip extreme spikes in bookings to improve stability
    # Keep negatives if they exist, but cap the upper tail
    q99 = df[COLS["bookings"]].quantile(0.99)
    df[COLS["bookings"]] = np.where(
        df[COLS["bookings"]] > q99,
        q99,
        df[COLS["bookings"]]
    )

    return df


def build_segment_level_monthly(df: pd.DataFrame) -> pd.DataFrame:
    """
    Keep raw monthly records at customer x month x business segment
    so we can later derive segment mix features.
    """
    group_cols = [
        "Month",
        COLS["customer"],
        COLS["business_segment"]
    ]

    out = (
        df.groupby(group_cols, dropna=False)
          .agg({
              COLS["bookings"]: "sum"
          })
          .reset_index()
    )

    return out


def build_customer_month_aggregate(df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate to customer-month level (the model grain).
    Static dimensions are taken by mode/first because they are usually stable.
    """
    def mode_or_first(series):
        m = series.mode(dropna=True)
        if len(m) > 0:
            return m.iloc[0]
        return series.iloc[0] if len(series) else np.nan

    grouped = (
        df.groupby([COLS["customer"], "Month"], dropna=False)
          .agg({
              COLS["bookings"]: "sum",
              COLS["customer_type"]: mode_or_first,
              COLS["apr"]: mode_or_first,
              COLS["country"]: mode_or_first,
              COLS["office"]: mode_or_first,
              COLS["subregion"]: mode_or_first,
              COLS["industry"]: mode_or_first,
              COLS["planning_segment"]: mode_or_first,
              COLS["city"]: mode_or_first,

              # whitespace potential carried separately
              COLS["ws_swc"]: "max",
              COLS["ws_itd"]: "max",
              COLS["ws_lfs"]: "max",
          })
          .reset_index()
          .sort_values([COLS["customer"], "Month"])
    )

    # dominant business segment this month (optional categorical)
    seg_mode = (
        df.groupby([COLS["customer"], "Month"])[COLS["business_segment"]]
          .agg(lambda s: s.mode().iloc[0] if len(s.mode()) > 0 else s.iloc[0])
          .reset_index()
          .rename(columns={COLS["business_segment"]: "dominant_business_segment"})
    )

    grouped = grouped.merge(
        seg_mode,
        on=[COLS["customer"], "Month"],
        how="left"
    )

    # PAM total at customer-month
    grouped["pam_swc"] = grouped[COLS["ws_swc"]]
    grouped["pam_itd"] = grouped[COLS["ws_itd"]]
    grouped["pam_lfs"] = grouped[COLS["ws_lfs"]]
    grouped["pam_total"] = grouped["pam_swc"] + grouped["pam_itd"] + grouped["pam_lfs"]

    return grouped


def build_complete_month_grid(customer_month_df: pd.DataFrame) -> pd.DataFrame:
    """
    Create continuous monthly series per customer.
    """
    min_month = customer_month_df["Month"].min()
    max_month = customer_month_df["Month"].max()
    all_months = pd.date_range(min_month, max_month, freq="MS")

    static_cols = [
        COLS["customer"],
        COLS["customer_type"],
        COLS["apr"],
        COLS["country"],
        COLS["office"],
        COLS["subregion"],
        COLS["industry"],
        COLS["planning_segment"],
        COLS["city"],
        "dominant_business_segment"
    ]

    latest_static = (
        customer_month_df.sort_values("Month")
                         .groupby(COLS["customer"], as_index=False)
                         .tail(1)[static_cols]
                         .drop_duplicates(subset=[COLS["customer"]])
    )

    frames = []
    for _, row in latest_static.iterrows():
        temp = pd.DataFrame({
            "Month": all_months,
            COLS["customer"]: row[COLS["customer"]],
            COLS["customer_type"]: row[COLS["customer_type"]],
            COLS["apr"]: row[COLS["apr"]],
            COLS["country"]: row[COLS["country"]],
            COLS["office"]: row[COLS["office"]],
            COLS["subregion"]: row[COLS["subregion"]],
            COLS["industry"]: row[COLS["industry"]],
            COLS["planning_segment"]: row[COLS["planning_segment"]],
            COLS["city"]: row[COLS["city"]],
            "dominant_business_segment": row["dominant_business_segment"]
        })
        frames.append(temp)

    full_grid = pd.concat(frames, ignore_index=True)

    merged = full_grid.merge(
        customer_month_df,
        on=[
            "Month",
            COLS["customer"],
            COLS["customer_type"],
            COLS["apr"],
            COLS["country"],
            COLS["office"],
            COLS["subregion"],
            COLS["industry"],
            COLS["planning_segment"],
            COLS["city"],
            "dominant_business_segment"
        ],
        how="left"
    )

    merged[COLS["bookings"]] = merged[COLS["bookings"]].fillna(0)

    for c in ["pam_swc", "pam_itd", "pam_lfs", "pam_total"]:
        merged[c] = merged.groupby(COLS["customer"])[c].transform(lambda s: s.ffill().bfill()).fillna(0)

    return merged.sort_values([COLS["customer"], "Month"])