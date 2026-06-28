import joblib
from xgboost import XGBRegressor

from src.config import RAW_FILE, OUTPUT_DIR, MODELS_DIR
from src.utils.io import read_input_file, save_dataframe, clean_column_names

from src.data.prepare import (
    prepare_raw_dataframe,
    build_segment_level_monthly,
    build_customer_month_aggregate,
    build_complete_month_grid
)

from src.features.build_features import build_feature_dataset

from src.models.score import (
    build_future_scoring_frame,
    score_future,
    build_feature_importance_df
)


def run_scoring_pipeline():

    print("✅ STEP 1 — Loading raw data")
    raw = read_input_file(RAW_FILE)
    raw = clean_column_names(raw)

    print("✅ STEP 2 — Preparing data")
    prepared = prepare_raw_dataframe(raw)
    seg_monthly = build_segment_level_monthly(prepared)
    customer_month = build_customer_month_aggregate(prepared)
    customer_month_full = build_complete_month_grid(customer_month)

    print("✅ STEP 3 — Building features")
    feature_df = build_feature_dataset(customer_month_full, seg_monthly)

    print("✅ STEP 4 — Loading model")
    model = XGBRegressor()
    model.load_model(str(MODELS_DIR / "xgb_model.json"))

    metadata = joblib.load(MODELS_DIR / "metadata.pkl")
    train_columns = metadata["train_columns"]
    applied_log_transform = metadata.get("applied_log_transform", False)

    print("✅ STEP 5 — Preparing future scoring frame")
    future_df = build_future_scoring_frame(feature_df)

    print("DEBUG → future_df shape:", future_df.shape)
    print(future_df.head())

    print("✅ STEP 6 — Running predictions")
    future_baseline = score_future(model, train_columns, future_df, applied_log_transform)

    print("DEBUG → future_baseline shape:", future_baseline.shape)
    print(future_baseline.head())

    print("✅ STEP 7 — Feature importance")
    feat_importance = build_feature_importance_df(model, train_columns)

    print("✅ STEP 8 — Saving output")
    print("Saving to:", OUTPUT_DIR / "future_baseline.xlsx")

    save_dataframe(future_baseline, OUTPUT_DIR / "future_baseline.xlsx")
    save_dataframe(feat_importance, OUTPUT_DIR / "feature_importance.xlsx")

    print("✅ Scoring pipeline completed successfully.")
