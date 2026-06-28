import numpy as np
import pandas as pd

def build_month_from_fiscal(df, fiscal_year_col, fiscal_month_col):
    out = df.copy()

    fiscal_year = pd.to_numeric(out[fiscal_year_col], errors="coerce")
    fiscal_month = pd.to_numeric(out[fiscal_month_col], errors="coerce")

    # Fiscal Month 1 = October
    calendar_month = ((fiscal_month + 8) % 12) + 1

    # Months Oct–Dec belong to previous calendar year
    calendar_year = np.where(
        fiscal_month <= 3,   # Oct, Nov, Dec
        fiscal_year - 1,
        fiscal_year
    )

    out["Month"] = pd.to_datetime({
        "year": calendar_year.astype(int),
        "month": calendar_month.astype(int),
        "day": 1
    }, errors="coerce")

    return out
