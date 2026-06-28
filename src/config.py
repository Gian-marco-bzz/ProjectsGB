# 3) `src/config.py`

from pathlib import Path

# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
OUTPUT_DIR = DATA_DIR / "outputs"
MODELS_DIR = PROJECT_ROOT / "models"

RAW_FILE = RAW_DIR / "account_forecasting_input.xlsx"

# ============================================================
# RAW COLUMN NAMES
# ============================================================

COLS = {
    "customer": "Customer_Master_Sold_ToAccount_Name",
    "customer_type": "Customer_Master_Sold_ToCustomer_Type",
    "apr": "GeohierarchyAPR",
    "country": "GeohierarchyCountry",
    "office": "GeohierarchyOffice",
    "subregion": "GeohierarchySubRegion",
    "fiscal_year": "DateFiscal_Year",
    "industry": "DimIndustryIndustry1",
    "business_segment": "ProductBusiness_Segment_Description",
    "planning_segment": "ProductPlanning_Segment",
    "city": "Customer_Master_Sold_ToCity",
    "month_name": "DateMonth_Name",
    "fiscal_month_num": "DateFiscal_Month_Number",
    "month_num": "DateMonth_Number",
    "bookings": "Bookings_No_Claims",
    "ws_swc": "Whitespace__SWC",
    "ws_itd": "Whitespace__ITD",
    "ws_lfs": "Whitespace__LFS"
}

# ============================================================
# BUSINESS SEGMENT VALUES
# ============================================================

SEGMENTS = {
    "SWC": "SOFTWARE & CONTROL",
    "ITD": "INTELLIGENT DEVICES",
    "LFS": "LIFECYCLE SERVICES",
}

# ============================================================
# MODEL SETTINGS
# ============================================================

FORECAST_HORIZON_MONTHS = 1
FORECAST_HORIZON_DAYS = 30
FORECAST_HORIZON_LABEL = "30d"
MONTHLY_FREQUENCY = "MS"
MIN_HISTORY_MONTHS = 6
MIN_TARGET_FILTER_VALUE = 50
TARGET_OUTLIER_QUANTILE = 0.99

# With more history available, use a cleaner validation window
TRAIN_END_DATE = "2024-12-01"
TEST_START_DATE = "2025-01-01"

USE_LOG_TARGET = True
CLIP_NEGATIVE_PREDICTIONS_TO_ZERO = True
USE_SAMPLE_WEIGHTS = False

XGB_PARAMS = {
    "n_estimators": 300,
    "max_depth": 3,
    "learning_rate": 0.05,
    "subsample": 0.80,
    "colsample_bytree": 0.80,
    "min_child_weight": 5,
    "gamma": 0.1,
    "reg_alpha": 0.05,
    "reg_lambda": 1.0,
    "objective": "reg:squarederror",
    "random_state": 42,
    "tree_method": "hist"
}