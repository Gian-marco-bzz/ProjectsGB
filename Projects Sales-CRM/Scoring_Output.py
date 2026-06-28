import pandas as pd
import numpy as np
from pathlib import Path

# ============================================================
# FILE PATHS
# ============================================================
BASE_FILE = r"C:\Users\GBazzani\OneDrive - Rockwell Automation, Inc\Desktop Files and Folders\Machine_Learning\Account_Scoring\Raw\Unique_BPIDs_India.xlsx"
BOOKINGS_FILE = r"C:\Users\GBazzani\OneDrive - Rockwell Automation, Inc\Desktop Files and Folders\Machine_Learning\Account_Scoring\Raw\Historic_India_BPIDs.xlsx"
OPPS_FILE = r"C:\Users\GBazzani\OneDrive - Rockwell Automation, Inc\Desktop Files and Folders\Machine_Learning\Account_Scoring\Raw\Open_Opps_FYTD.xlsx"

OUTPUT_FILE = r"C:\Users\GBazzani\OneDrive - Rockwell Automation, Inc\Desktop Files and Folders\Machine_Learning\Account_Scoring\Output\Customer_Scoring_Output.xlsx"

# ============================================================
# FINAL BUSINESS WEIGHTS
# ============================================================
WEIGHTS = {
    "monetary": 0.25,
    "frequency": 0.15,
    "recency": 0.15,
    "pipeline": 0.25,
    "momentum": 0.20
}

# Composition inside momentum
MOMENTUM_WEIGHTS = {
    "momentum_ratio_score": 0.60,
    "trend_slope_12m_score": 0.40
}

# Composition inside pipeline
PIPELINE_WEIGHTS = {
    "open_opps_score": 0.40,
    "commit_score": 0.30,
    "end_stage_score": 0.30
}

# ============================================================
# HELPERS
# ============================================================
def load_excel(file_path, sheet_name=None):
    print(f"\n[INFO] Loading file: {file_path}")
    df = pd.read_excel(file_path, sheet_name=sheet_name, engine="openpyxl")

    # if multiple sheets, take first
    if isinstance(df, dict):
        print("[WARNING] Multiple sheets detected")
        first_key = list(df.keys())[0]
        print(f"[INFO] Using first sheet: {first_key}")
        df = df[first_key]

    print(f"[INFO] Loaded shape: {df.shape}")
    print(f"[INFO] Columns: {list(df.columns)}")
    return df

def safe_numeric(series):
    return pd.to_numeric(series, errors="coerce").fillna(0)

def percentile_score(series, higher_is_better=True):
    s = pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan)

    if s.notna().sum() == 0:
        return pd.Series(np.zeros(len(series)), index=series.index)

    rank = s.rank(method="average", pct=True)

    if higher_is_better:
        return (rank * 100).fillna(0)
    else:
        return ((1 - rank) * 100).fillna(0)

# ============================================================
# ZERO-AWARE SCORING FOR ZERO-HEAVY VARIABLES
# If raw value = 0 -> score = 0
# If raw value > 0 -> percentile rank among positive values only
# ============================================================
def zero_aware_positive_score(series):
    s = pd.to_numeric(series, errors="coerce").fillna(0)
    score = pd.Series(0.0, index=s.index)

    pos = s > 0
    if pos.sum() > 0:
        score.loc[pos] = s.loc[pos].rank(method="average", pct=True) * 100

    return score

# ============================================================
# CENTERED SIGNED SCORING FOR MOMENTUM / TREND
# Negative values  -> 0 to 50
# Zero            -> 50
# Positive values -> 50 to 100
# ============================================================
def centered_signed_score(series):
    s = pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(0)
    score = pd.Series(50.0, index=s.index)

    pos = s > 0
    neg = s < 0
    zero = s == 0

    if pos.sum() > 0:
        score.loc[pos] = 50 + (s.loc[pos].rank(method="average", pct=True) * 50)

    if neg.sum() > 0:
        neg_rank = s.loc[neg].rank(method="average", pct=True)
        score.loc[neg] = neg_rank * 50

    score.loc[zero] = 50
    return score

def assign_priority(row):

    # Refined inactivity logic
    if (
        row["monetary_12"] == 0
        and row["freq_active_months_12"] == 0
        and row["open_opps_value"] == 0
    ):
        if row["avg_3y_annual_bookings"] <= 1e-6:
            return "No Activity"
        else:
            return "Dormant"

    # Headroom removed -> Priority 1 based on score only
    if row["business_score"] >= 75:
        return "Priority 1 - Grow"
    elif row["business_score"] >= 60:
        return "Priority 2 - Develop"
    elif row["business_score"] < 40 and row["pipeline_score"] < 30:
        return "Risk - Over-target"
    else:
        return "Maintain"

def build_business_explanation(row):
    reasons = []

    if row["monetary_score"] > 70:
        reasons.append("strong revenue base")
    elif row["monetary_score"] < 30:
        reasons.append("low revenue base")

    if row["frequency_score"] > 70:
        reasons.append("high purchase frequency")
    elif row["frequency_score"] < 30:
        reasons.append("low customer engagement")

    if row["recency_score"] > 70:
        reasons.append("recent buying activity")
    elif row["recency_score"] < 30:
        reasons.append("limited recent activity")

    if row["momentum_score"] > 70:
        reasons.append("positive recent trend")
    elif row["momentum_score"] < 30:
        reasons.append("declining recent trend")

    if row["pipeline_score"] > 70:
        reasons.append("strong pipeline coverage")
    elif row["pipeline_score"] < 30:
        reasons.append("weak pipeline coverage")

    if not reasons:
        return "balanced account profile"

    return ", ".join(reasons)

def build_month_from_fiscal(df, fiscal_year_col, fiscal_month_col):
    """
    Fiscal Month Number:
    1 = October
    2 = November
    3 = December
    ...
    12 = September
    """
    out = df.copy()

    fy = pd.to_numeric(out[fiscal_year_col], errors="coerce")
    fm = pd.to_numeric(out[fiscal_month_col], errors="coerce")

    # Fiscal month -> calendar month
    # 1->10, 2->11, 3->12, 4->1, ..., 12->9
    calendar_month = ((fm + 8) % 12) + 1

    # Oct-Dec belong to previous calendar year
    calendar_year = np.where(fm <= 3, fy - 1, fy)

    out["Month"] = pd.to_datetime(
        dict(
            year=calendar_year.astype(int),
            month=calendar_month.astype(int),
            day=1
        ),
        errors="coerce"
    )

    return out

# ============================================================
# LOAD FILES
# ============================================================
base_df = load_excel(BASE_FILE)
bookings_df = load_excel(BOOKINGS_FILE)
opps_df = load_excel(OPPS_FILE)

# ============================================================
# EXACT COLUMN NAMES FROM YOUR FILES
# ============================================================
BASE_BPID_COL = "BPID"

BOOKINGS_BPID_COL = "BPID"
BOOKINGS_FISCAL_YEAR_COL = "Fiscal Year"
BOOKINGS_FISCAL_MONTH_COL = "Fiscal Month Number"
BOOKINGS_VALUE_COL = "Bookings No Claims"
BOOKINGS_GTM_TIER = "GTM Tier"

OPPS_BPID_COL = "Account BPID"
OPPS_VALUE_COL = "Sales Price (converted)"
OPPS_FORECAST_COL = "Forecast Category"
OPPS_STAGE_COL = "Stage"

# ============================================================
# BPID TYPE ALIGNMENT
# ============================================================
def convert_bpid_to_int(df, col_name):
    print(f"\n[INFO] Converting {col_name} to int64")

    df[col_name] = pd.to_numeric(df[col_name], errors="coerce")

    null_count = df[col_name].isna().sum()
    print(f"[DEBUG] {col_name} nulls after conversion: {null_count}")

    df[col_name] = df[col_name].fillna(0)
    df[col_name] = df[col_name].astype(np.int64)

    return df

# Apply to all datasets
base_df = convert_bpid_to_int(base_df, BASE_BPID_COL)
bookings_df = convert_bpid_to_int(bookings_df, BOOKINGS_BPID_COL)
opps_df = convert_bpid_to_int(opps_df, OPPS_BPID_COL)

print("\n✅ All BPID columns aligned to int64")

# ============================================================
# VALIDATE REQUIRED COLUMNS
# ============================================================
required_cols = {
    "base_df": [BASE_BPID_COL],
    "bookings_df": [BOOKINGS_BPID_COL, BOOKINGS_FISCAL_YEAR_COL, BOOKINGS_FISCAL_MONTH_COL, BOOKINGS_VALUE_COL, BOOKINGS_GTM_TIER],
    "opps_df": [OPPS_BPID_COL, OPPS_VALUE_COL, OPPS_FORECAST_COL, OPPS_STAGE_COL]
}

for df_name, cols in required_cols.items():
    df_obj = eval(df_name)
    missing = [c for c in cols if c not in df_obj.columns]
    if missing:
        raise ValueError(f"{df_name} is missing required columns: {missing}")

print("\n[INFO] All required columns validated successfully")

# ============================================================
# BOOKINGS PREPARATION
# Use Fiscal Year + Fiscal Month Number
# ============================================================
bookings_work = bookings_df[
    [BOOKINGS_BPID_COL, BOOKINGS_FISCAL_YEAR_COL, BOOKINGS_FISCAL_MONTH_COL, BOOKINGS_VALUE_COL, BOOKINGS_GTM_TIER]
].copy()

bookings_work[BOOKINGS_VALUE_COL] = safe_numeric(bookings_work[BOOKINGS_VALUE_COL])

bookings_work = build_month_from_fiscal(
    bookings_work,
    BOOKINGS_FISCAL_YEAR_COL,
    BOOKINGS_FISCAL_MONTH_COL
)

print("\n[DEBUG] Bookings working sample after fiscal month conversion:")
print(bookings_work.head(10))
print(bookings_work.dtypes)

bookings_work = bookings_work[bookings_work["Month"].notna()].copy()
print(f"[INFO] Bookings rows after valid month creation: {bookings_work.shape[0]}")

# Aggregate monthly by BPID
bookings_monthly = (
    bookings_work.groupby([BOOKINGS_BPID_COL, "Month"], dropna=False)[BOOKINGS_VALUE_COL]
    .sum()
    .reset_index()
    .sort_values([BOOKINGS_BPID_COL, "Month"])
)

print("\n[DEBUG] Monthly bookings sample:")
print(bookings_monthly.head(20))

if bookings_monthly.empty:
    raise ValueError("Bookings history produced no valid monthly records after fiscal month conversion.")

latest_month = bookings_monthly["Month"].max()
min_month = latest_month - pd.DateOffset(months=35)

print(f"\n[INFO] Latest month found in bookings history: {latest_month}")
print(f"[INFO] 36-month spine starts from: {min_month}")

# Create 36-month spine from base BPIDs
all_months = pd.date_range(min_month, latest_month, freq="MS")
all_bpids = base_df[[BASE_BPID_COL]].drop_duplicates()

spine = (
    all_bpids.assign(_tmp_key=1)
    .merge(pd.DataFrame({"Month": all_months, "_tmp_key": 1}), on="_tmp_key", how="outer")
    .drop(columns="_tmp_key")
)

bookings_monthly_full = spine.merge(
    bookings_monthly,
    left_on=[BASE_BPID_COL, "Month"],
    right_on=[BOOKINGS_BPID_COL, "Month"],
    how="left"
)

if BOOKINGS_BPID_COL != BASE_BPID_COL and BOOKINGS_BPID_COL in bookings_monthly_full.columns:
    bookings_monthly_full.drop(columns=[BOOKINGS_BPID_COL], inplace=True)

bookings_monthly_full[BOOKINGS_VALUE_COL] = bookings_monthly_full[BOOKINGS_VALUE_COL].fillna(0)

print("\n[DEBUG] Monthly booking spine sample:")
print(bookings_monthly_full.head(20))
print(f"[INFO] Full monthly spine shape: {bookings_monthly_full.shape}")

# ============================================================
# BOOKING FEATURES NEEDED FOR SCORING
# ============================================================
def calc_booking_features(group):
    group = group.sort_values("Month").copy()
    vals = group[BOOKINGS_VALUE_COL].astype(float).values

    # monetary_12
    monetary_12 = float(np.sum(vals[-12:])) if len(vals) >= 12 else float(np.sum(vals))

    # frequency
    last_12 = vals[-12:] if len(vals) >= 12 else vals
    freq_active_months_12 = int(np.sum(np.array(last_12) > 0))

    # recency
    positive_positions = np.where(np.array(vals) > 0)[0]
    if len(positive_positions) == 0:
        recency_months = 999
    else:
        recency_months = int(len(vals) - 1 - positive_positions[-1])

    # 3-year average annualized
    monetary_36 = float(np.sum(vals[-36:])) if len(vals) >= 36 else float(np.sum(vals))
    years_available = max(1, len(vals) / 12)
    avg_3y_annual_bookings = float(monetary_36 / years_available)

    # momentum ratio last 6m vs previous 6m
    last_6_sum = float(np.sum(vals[-6:])) if len(vals) >= 6 else float(np.sum(vals))
    prev_6_sum = float(np.sum(vals[-12:-6])) if len(vals) >= 12 else 0.0

    if abs(prev_6_sum) > 1e-9:
        momentum_ratio = float((last_6_sum / prev_6_sum) - 1)
    else:
        momentum_ratio = np.nan

    # trend slope over 12 months
    trend_slice = vals[-12:] if len(vals) >= 12 else vals
    if len(trend_slice) >= 2:
        x = np.arange(len(trend_slice))
        trend_slope_12m = float(np.polyfit(x, trend_slice, 1)[0])
    else:
        trend_slope_12m = 0.0

    return pd.Series({
        "monetary_12": monetary_12,
        "freq_active_months_12": freq_active_months_12,
        "recency_months": recency_months,
        "avg_3y_annual_bookings": avg_3y_annual_bookings,
        "momentum_ratio": momentum_ratio,
        "trend_slope_12m": trend_slope_12m
    })

bookings_features = (
    bookings_monthly_full.groupby(BASE_BPID_COL, dropna=False)
    .apply(calc_booking_features)
    .reset_index()
)

gtm_tier_df = (
    bookings_df[[BOOKINGS_BPID_COL, BOOKINGS_GTM_TIER]]
    .drop_duplicates(subset=[BOOKINGS_BPID_COL])
    .copy()
)

print("\n[DEBUG] Booking features sample:")
print(bookings_features.head(20))
print(f"[INFO] Booking features shape: {bookings_features.shape}")

print("\n[DEBUG] GTM Tier sample:")
print(gtm_tier_df.head())

# ============================================================
# PIPELINE FEATURES
# No strip / no normalization on text
# ============================================================
opps_work = opps_df[
    [OPPS_BPID_COL, OPPS_VALUE_COL, OPPS_FORECAST_COL, OPPS_STAGE_COL]
].copy()

opps_work[OPPS_VALUE_COL] = safe_numeric(opps_work[OPPS_VALUE_COL])

print("\n[DEBUG] Opps working sample:")
print(opps_work.head(20))

pipeline_features = (
    opps_work.groupby(OPPS_BPID_COL, dropna=False)
    .apply(lambda g: pd.Series({
        "open_opps_value": float(g[OPPS_VALUE_COL].sum()),
        "commit_value": float(g.loc[g[OPPS_FORECAST_COL] == "Commit", OPPS_VALUE_COL].sum()),
        "end_stages_value": float(g.loc[g[OPPS_STAGE_COL].isin(["Negotiate & Decide", "Closing"]), OPPS_VALUE_COL].sum())
    }))
    .reset_index()
)

print("\n[DEBUG] Pipeline features sample:")
print(pipeline_features.head(20))
print(f"[INFO] Pipeline features shape: {pipeline_features.shape}")

# ============================================================
# MERGE EVERYTHING INTO BASE
# No transformation to BPID values
# ============================================================
final_df = base_df.copy()
print(f"\n[INFO] Base shape before merges: {final_df.shape}")

# merge bookings
final_df = final_df.merge(
    bookings_features,
    on=BASE_BPID_COL,
    how="left"
)
print(f"[INFO] Shape after bookings merge: {final_df.shape}")

# merge GTM Tier
gtm_tier_df_renamed = gtm_tier_df.rename(columns={BOOKINGS_BPID_COL: BASE_BPID_COL})
final_df = final_df.merge(
    gtm_tier_df_renamed,
    on=BASE_BPID_COL,
    how="left"
)
print(f"[INFO] Shape after GTM Tier merge: {final_df.shape}")

# merge opps
pipeline_features_renamed = pipeline_features.rename(columns={OPPS_BPID_COL: BASE_BPID_COL})
final_df = final_df.merge(
    pipeline_features_renamed,
    on=BASE_BPID_COL,
    how="left"
)
print(f"[INFO] Shape after opps merge: {final_df.shape}")

# fill numeric nulls
numeric_cols = final_df.select_dtypes(include=[np.number]).columns.tolist()
for c in numeric_cols:
    final_df[c] = final_df[c].fillna(0)

print("\n[DEBUG] Final dataset after merged feature engineering:")
print(final_df.head(20))

# ============================================================
# SCORING
# ============================================================
print("\n[INFO] Starting scoring computation...")

# core scores
final_df["monetary_score"] = zero_aware_positive_score(final_df["monetary_12"])
final_df["frequency_score"] = zero_aware_positive_score(final_df["freq_active_months_12"])

# recency remains standard relative scoring because lower is better
final_df["recency_score"] = percentile_score(final_df["recency_months"], higher_is_better=False)

# momentum score
final_df["momentum_ratio_score"] = centered_signed_score(final_df["momentum_ratio"])
final_df["trend_slope_12m_score"] = centered_signed_score(final_df["trend_slope_12m"])

final_df["momentum_score"] = (
    final_df["momentum_ratio_score"] * MOMENTUM_WEIGHTS["momentum_ratio_score"] +
    final_df["trend_slope_12m_score"] * MOMENTUM_WEIGHTS["trend_slope_12m_score"]
)

# pipeline score
final_df["open_opps_score"] = zero_aware_positive_score(final_df["open_opps_value"])
final_df["commit_score"] = zero_aware_positive_score(final_df["commit_value"])
final_df["end_stage_score"] = zero_aware_positive_score(final_df["end_stages_value"])

final_df["pipeline_score"] = (
    final_df["open_opps_score"] * PIPELINE_WEIGHTS["open_opps_score"] +
    final_df["commit_score"] * PIPELINE_WEIGHTS["commit_score"] +
    final_df["end_stage_score"] * PIPELINE_WEIGHTS["end_stage_score"]
)

print("[DEBUG] Component scores created")

# final business score
final_df["business_score"] = (
    final_df["monetary_score"] * WEIGHTS["monetary"] +
    final_df["frequency_score"] * WEIGHTS["frequency"] +
    final_df["recency_score"] * WEIGHTS["recency"] +
    final_df["pipeline_score"] * WEIGHTS["pipeline"] +
    final_df["momentum_score"] * WEIGHTS["momentum"]
)

print("[DEBUG] Final business score computed")

# interpretability
final_df["priority"] = final_df.apply(assign_priority, axis=1)
final_df["business_explanation"] = final_df.apply(build_business_explanation, axis=1)

print("[DEBUG] Business interpretability columns created")

# ============================================================
# FINAL OUTPUT COLUMNS
# ============================================================
base_cols = list(base_df.columns)

output_cols = base_cols + [
    "GTM Tier",
    "monetary_12",
    "freq_active_months_12",
    "recency_months",
    "avg_3y_annual_bookings",
    "momentum_ratio",
    "trend_slope_12m",
    "open_opps_value",
    "commit_value",
    "end_stages_value",
    "monetary_score",
    "frequency_score",
    "recency_score",
    "momentum_ratio_score",
    "trend_slope_12m_score",
    "momentum_score",
    "open_opps_score",
    "commit_score",
    "end_stage_score",
    "pipeline_score",
    "business_score",
    "priority",
    "business_explanation"
]

final_output = final_df[output_cols].copy()
final_output = final_output.sort_values("business_score", ascending=False)

print("\n[INFO] Final output preview:")
print(final_output.head(10))
print(f"[INFO] Final output shape: {final_output.shape}")

# ============================================================
# SUPPORT SHEETS
# ============================================================
weights_df = pd.DataFrame([
    {"feature_group": "monetary_score", "weight": WEIGHTS["monetary"], "description": "Current revenue level"},
    {"feature_group": "frequency_score", "weight": WEIGHTS["frequency"], "description": "Purchase engagement"},
    {"feature_group": "recency_score", "weight": WEIGHTS["recency"], "description": "Recent activity"},
    {"feature_group": "momentum_score", "weight": WEIGHTS["momentum"], "description": "Recent trend"},
    {"feature_group": "pipeline_score", "weight": WEIGHTS["pipeline"], "description": "Commercial traction"}
])

subweights_df = pd.DataFrame([
    {"composite_feature": "momentum_score", "component": "momentum_ratio_score", "weight": MOMENTUM_WEIGHTS["momentum_ratio_score"]},
    {"composite_feature": "momentum_score", "component": "trend_slope_12m_score", "weight": MOMENTUM_WEIGHTS["trend_slope_12m_score"]},
    {"composite_feature": "pipeline_score", "component": "open_opps_score", "weight": PIPELINE_WEIGHTS["open_opps_score"]},
    {"composite_feature": "pipeline_score", "component": "commit_score", "weight": PIPELINE_WEIGHTS["commit_score"]},
    {"composite_feature": "pipeline_score", "component": "end_stage_score", "weight": PIPELINE_WEIGHTS["end_stage_score"]}
])

feature_definitions_df = pd.DataFrame([
    {"feature": "monetary_12", "business_meaning": "Current revenue level", "how_used": "Scored directly with zero-aware scoring"},
    {"feature": "freq_active_months_12", "business_meaning": "Customer buys regularly / sporadically", "how_used": "Scored directly with zero-aware scoring"},
    {"feature": "recency_months", "business_meaning": "Months since last positive booking", "how_used": "Scored directly (lower is better)"},
    {"feature": "avg_3y_annual_bookings", "business_meaning": "3-year annualized historical average", "how_used": "Used in dormant / no activity priority logic"},
    {"feature": "momentum_ratio", "business_meaning": "Last 6 months vs previous 6 months", "how_used": "Used inside momentum_score with centered signed scoring"},
    {"feature": "trend_slope_12m", "business_meaning": "12-month direction of bookings", "how_used": "Used inside momentum_score with centered signed scoring"},
    {"feature": "open_opps_value", "business_meaning": "Total open opportunities", "how_used": "Used inside pipeline_score with zero-aware scoring"},
    {"feature": "commit_value", "business_meaning": "Forecast Category = Commit", "how_used": "Used inside pipeline_score with zero-aware scoring"},
    {"feature": "end_stages_value", "business_meaning": "Stage = Negotiate & Decide / Closing", "how_used": "Used inside pipeline_score with zero-aware scoring"}
])

# ============================================================
# SAVE OUTPUT
# ============================================================
output_path = Path(OUTPUT_FILE)
output_path.parent.mkdir(parents=True, exist_ok=True)

with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
    final_output.to_excel(writer, sheet_name="Scoring_Output", index=False)
    weights_df.to_excel(writer, sheet_name="Weights", index=False)
    subweights_df.to_excel(writer, sheet_name="Subweights", index=False)
    feature_definitions_df.to_excel(writer, sheet_name="Feature_Definitions", index=False)

print(f"\n✅ Output saved successfully to: {output_path}")
print("[INFO] Sheets created:")
print(" - Scoring_Output")
print(" - Weights")
print(" - Subweights")
print(" - Feature_Definitions")