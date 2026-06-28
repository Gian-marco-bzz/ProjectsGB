import numpy as np
import pandas as pd
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

from src.config import (
    COLS,
    TRAIN_END_DATE,
    TEST_START_DATE,
    MIN_HISTORY_MONTHS,
    MIN_TARGET_FILTER_VALUE,
    TARGET_OUTLIER_QUANTILE,
    USE_LOG_TARGET,
    CLIP_NEGATIVE_PREDICTIONS_TO_ZERO,
    USE_SAMPLE_WEIGHTS,
    XGB_PARAMS
)
from src.features.build_features import get_feature_columns


def prepare_train_test(feature_df: pd.DataFrame):
    df = feature_df.copy()
    df = df.dropna(subset=["target_future"]).copy()
    # ✅ REMOVE extreme noise and useless targets

    # remove negative targets (these break model logic)
    df = df[df["target_future"] >= 0]

    # remove very small values (near zero noise)
    df = df[df["target_future"] > MIN_TARGET_FILTER_VALUE]

    # clip extreme outliers
    upper_limit = df["target_future"].quantile(TARGET_OUTLIER_QUANTILE)
    df["target_future"] = np.where(
        df["target_future"] > upper_limit,
        upper_limit,
        df["target_future"]
    )
    print("\n--- DATASET OVERVIEW ---")
    print("Total rows after target filtering:", df.shape[0])
    print("Min Month:", df["Month"].min())
    print("Max Month:", df["Month"].max())
    print("Total unique customers:", df[COLS["customer"]].nunique())

    # Track whether log transform is ACTUALLY applied
    applied_log_transform = False

    if USE_LOG_TARGET:
        if (df["target_future"] < 0).any():
            print("Negative targets found, disabling log transform.")
            df["target_future_model"] = df["target_future"]
            applied_log_transform = False
        else:
            df["target_future_model"] = np.log1p(df["target_future"])
            applied_log_transform = True
    else:
        df["target_future_model"] = df["target_future"]
        applied_log_transform = False

    train_end = pd.to_datetime(TRAIN_END_DATE)
    test_start = pd.to_datetime(TEST_START_DATE)

    train_df = df[df["Month"] <= train_end].copy()
    test_df = df[df["Month"] >= test_start].copy()

    # ✅ remove inactive customers (very strong improvement)
    train_df = train_df[train_df["monetary_12"] > 0]
    test_df = test_df[test_df["monetary_12"] > 0]
    
    print("Train rows before filtering:", train_df.shape[0])
    print("Test rows before filtering:", test_df.shape[0])

    # minimum history filter
    counts = train_df.groupby(COLS["customer"])["Month"].count()
    valid_customers = counts[counts >= MIN_HISTORY_MONTHS].index

    train_df = train_df[train_df[COLS["customer"]].isin(valid_customers)].copy()
    test_df = test_df[test_df[COLS["customer"]].isin(valid_customers)].copy()

    print("\n--- AFTER CUSTOMER FILTER ---")
    print("Valid customers:", len(valid_customers))
    print("Train rows after customer filter:", train_df.shape[0])
    print("Test rows after customer filter:", test_df.shape[0])

    categorical_features, numeric_features = get_feature_columns()
    categorical_features = [c for c in categorical_features if c in train_df.columns]
    numeric_features = [c for c in numeric_features if c in train_df.columns]

    required_numeric = ["lag_1", "lag_3", "lag_6", "lag_12", "roll_mean_3", "roll_mean_12"]
    train_df = train_df.dropna(subset=required_numeric).copy()
    test_df = test_df.dropna(subset=required_numeric).copy()

    print("\n--- AFTER FEATURE FILTER (LAGS / ROLLING) ---")
    print("Train rows after dropna:", train_df.shape[0])
    print("Test rows after dropna:", test_df.shape[0])

    X_train_raw = train_df[categorical_features + numeric_features].copy()
    X_test_raw = test_df[categorical_features + numeric_features].copy()

    y_train = train_df["target_future_model"].copy()
    y_test = test_df["target_future_model"].copy()

    X_all = pd.concat([X_train_raw, X_test_raw], axis=0)
    X_all = pd.get_dummies(X_all, columns=categorical_features, dummy_na=True)

    X_train = X_all.iloc[:len(X_train_raw), :].copy()
    X_test = X_all.iloc[len(X_train_raw):, :].copy()

    print("\n--- FINAL MATRICES ---")
    print("X_train shape:", X_train.shape)
    print("y_train shape:", y_train.shape)
    print("X_test shape:", X_test.shape)
    print("y_test shape:", y_test.shape)

    sample_weight_train = train_df["sample_weight"].values if USE_SAMPLE_WEIGHTS else None

    return train_df, test_df, X_train, y_train, X_test, y_test, sample_weight_train, applied_log_transform

def train_model(X_train, y_train, sample_weight_train=None):
    model = XGBRegressor(**XGB_PARAMS)
    model.fit(X_train, y_train, sample_weight=sample_weight_train)
    return model


def evaluate_model(model, X_test, y_test, applied_log_transform):
    if len(y_test) == 0 or len(X_test) == 0:
        print("⚠️ Test set is empty — skipping evaluation")
        return None

    pred = model.predict(X_test)

    if applied_log_transform:
        y_true_eval = np.expm1(y_test)
        y_pred_eval = np.expm1(pred)
    else:
        y_true_eval = y_test.values
        y_pred_eval = pred

    if CLIP_NEGATIVE_PREDICTIONS_TO_ZERO:
        y_pred_eval = np.maximum(y_pred_eval, 0)

    mae = mean_absolute_error(y_true_eval, y_pred_eval)
    rmse = np.sqrt(mean_squared_error(y_true_eval, y_pred_eval))
    denom = np.sum(np.abs(y_true_eval))
    wape = np.sum(np.abs(y_true_eval - y_pred_eval)) / denom if denom != 0 else np.nan

    metrics = {
        "MAE": mae,
        "RMSE": rmse,
        "WAPE": wape
    }

    print("\n================ EVALUATION ================")
    for k, v in metrics.items():
        print(f"{k}: {v}")
    print("============================================\n")

    return metrics


def build_test_predictions(model, X_test, y_test, test_df, applied_log_transform):
    pred = model.predict(X_test)

    if applied_log_transform:
        pred = np.expm1(pred)
        actual = np.expm1(y_test.values)
    else:
        actual = y_test.values

    if CLIP_NEGATIVE_PREDICTIONS_TO_ZERO:
        pred = np.maximum(pred, 0)

    out = test_df.copy()
    out["actual_target"] = actual
    out["pred_target"] = pred
    out["abs_error"] = np.abs(out["actual_target"] - out["pred_target"])
    return out