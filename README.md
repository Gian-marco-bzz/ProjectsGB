# Account Forecasting

This project builds a customer-level baseline forecast for BPID using a gradient boosted regression model. The current implementation is configured for a 30-day horizon and uses monthly historical data as a practical proxy for short-term forecasting.

## Objective
Provide a customer-level forecast baseline so account teams can start target allocation from a data-driven recommendation.

## Forecast horizon
The model is configured to predict a 30-day ahead target, implemented as a 1-month-ahead cumulative booking target from monthly data.

## Data inputs
The pipeline uses monthly historical records containing:
- customer account
- customer type
- geography fields
- industry
- business and planning segment
- bookings
- whitespace / PAM values

## Target definition
The learning target is the sum of the next forecast horizon months of bookings for each customer. With the default configuration, this represents a short-horizon 30-day baseline target.

## Feature engineering
The model uses a set of engineered features derived from the customer-month history.

### Time and seasonality features
- month number
- quarter number
- year number
- quarter-end flag
- time index

### Lag and rolling features
- lag_1
- lag_3
- lag_6
- lag_12
- roll_mean_3
- roll_mean_12
- roll_std_12
- roll_sum_12
- momentum features: mom_1_vs_3, mom_3_vs_6

### RFM-style customer behavior features
- is_active_month
- freq_active_months_3, freq_active_months_6, freq_active_months_12
- monetary_3, monetary_6, monetary_12
- avg_monthly_monetary_12
- avg_active_month_value_12
- recency_months

### Behavioral quality features
- zero_ratio_6, zero_ratio_12
- negative_ratio_12
- cv_12

### Opportunity / PAM features
- pam_swc, pam_itd, pam_lfs
- pam_total
- pam_swc_share, pam_itd_share, pam_lfs_share
- penetration_ratio
- headroom_value
- is_highly_penetrated

### Segment mix features
- seg_swc_share12
- seg_itd_share12
- seg_lfs_share12
- dominant_business_segment

## Model
The model is an XGBoost regressor trained on the engineered feature set.

## Outputs
The pipeline produces:
- feature dataset
- test set predictions with actual vs predicted values
- evaluation metrics
- trained model artifact
- future baseline forecast output

## Project structure
- src/data: raw data preparation and aggregation
- src/features: feature engineering
- src/models: training, evaluation, and scoring
- src/pipeline: end-to-end training and scoring workflows

## Usage
### Train the model
```bash
python run_train.py
```

### Generate forecasts
```bash
python run_score.py
```

## Notes
- The current workflow uses monthly data as the available input granularity.
- The forecast horizon is intentionally short and should be treated as a baseline rather than a fully operational long-range forecast.
- The code is designed so the forecast horizon can be adjusted in the configuration file if needed.
