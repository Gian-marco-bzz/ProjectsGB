import pandas as pd
from pathlib import Path

import re

def clean_column_names(df):
    df = df.copy()

    cleaned_cols = []
    for col in df.columns:
        new_col = col

        # remove special characters
        new_col = new_col.replace("[", "")
        new_col = new_col.replace("]", "")
        new_col = new_col.replace("<", "")
        new_col = new_col.replace(">", "")

        # replace spaces with underscore
        new_col = new_col.replace(" ", "_")

        # remove any other unwanted characters
        new_col = re.sub(r"[^0-9a-zA-Z_]", "", new_col)

        cleaned_cols.append(new_col)

    df.columns = cleaned_cols
    return df

def read_input_file(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()

    if suffix in [".xlsx", ".xlsm", ".xls"]:
        return pd.read_excel(path, engine="openpyxl")
    elif suffix == ".csv":
        return pd.read_csv(path)
    else:
        raise ValueError(f"Unsupported file type: {suffix}")


def ensure_directory(path: Path):
    path.mkdir(parents=True, exist_ok=True)


def save_dataframe(df: pd.DataFrame, path: Path):
    ensure_directory(path.parent)
    if path.suffix.lower() == ".csv":
        df.to_csv(path, index=False)
    else:
        df.to_excel(path, index=False)