import joblib
from pathlib import Path

from src.config import RAW_FILE, PROCESSED_DIR, OUTPUT_DIR, MODELS_DIR
from src.utils.io import read_input_file, save_dataframe, ensure_directory, clean_column_names
from src.data.prepare import (
    prepare_raw_dataframe,
    build_segment_level_monthly,
    build_customer_month_aggregate,
    build_complete_month_grid
)
from src.features.build_features import build_feature_dataset
from src.models.train import (
    prepare_train_test,
    train_model,
    evaluate_model,
    build_test_predictions
)


def run_training_pipeline():
    ensure_directory(PROCESSED_DIR)
    ensure_directory(OUTPUT_DIR)
    ensure_directory(MODELS_DIR)

    raw = read_input_file(RAW_FILE)
    raw = clean_column_names(raw)

    prepared = prepare_raw_dataframe(raw)
    seg_monthly = build_segment_level_monthly(prepared)
    customer_month = build_customer_month_aggregate(prepared)
    customer_month_full = build_complete_month_grid(customer_month)

    feature_df = build_feature_dataset(customer_month_full, seg_monthly)

    train_df, test_df, X_train, y_train, X_test, y_test, sw_train, applied_log_transform = prepare_train_test(feature_df)
    model = train_model(X_train, y_train, sw_train)
    metrics = evaluate_model(model, X_test, y_test, applied_log_transform)
    test_predictions = build_test_predictions(model, X_test, y_test, test_df, applied_log_transform)

    # Save artifacts
    save_dataframe(feature_df, PROCESSED_DIR / "feature_dataset.xlsx")
    save_dataframe(test_predictions, OUTPUT_DIR / "test_predictions.xlsx")

    metrics_df = (
        __import__("pandas").DataFrame([metrics])
    )
    save_dataframe(metrics_df, OUTPUT_DIR / "metrics.xlsx")

    model.save_model(str(MODELS_DIR / "xgb_model.json"))

    metadata = {
    "train_columns": X_train.columns.tolist(),
    "applied_log_transform": applied_log_transform
    }
    joblib.dump(metadata, MODELS_DIR / "metadata.pkl")

    print("Training pipeline completed successfully.")
