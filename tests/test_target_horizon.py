import pandas as pd

from src.features.build_features import create_target
from src.config import COLS


def test_create_target_uses_configured_horizon():
    df = pd.DataFrame(
        {
            COLS["customer"]: ["A", "A", "A", "A", "A"],
            COLS["bookings"]: [10, 20, 30, 40, 50],
            "Month": pd.to_datetime(["2024-01-01", "2024-02-01", "2024-03-01", "2024-04-01", "2024-05-01"]),
        }
    )

    out = create_target(df)

    assert out.loc[0, "target_future"] == 20
