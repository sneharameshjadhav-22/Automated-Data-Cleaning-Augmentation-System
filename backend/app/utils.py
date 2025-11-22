import os
import pandas as pd
from typing import Optional, Dict

def find_uploaded_file(upload_dir: str, file_id: str) -> Optional[str]:
    for filename in os.listdir(upload_dir):
        if filename.startswith(file_id):
            return os.path.join(upload_dir, filename)
    return None


def load_dataframe(path: str) -> pd.DataFrame:
    """
    Loads dataset based on file extension.
    Supported: CSV, TXT, TSV, XLSX, JSON, PARQUET, FEATHER
    """
    ext = path.lower()

    if ext.endswith(".csv") or ext.endswith(".txt"):
        return pd.read_csv(path)

    if ext.endswith(".tsv"):
        return pd.read_csv(path, sep="\t")

    if ext.endswith(".xlsx") or ext.endswith(".xls"):
        return pd.read_excel(path)

    if ext.endswith(".json"):
        return pd.read_json(path)

    if ext.endswith(".parquet"):
        return pd.read_parquet(path)

    if ext.endswith(".feather"):
        return pd.read_feather(path)

    raise ValueError(f"Unsupported file type: {ext}")


def summarize_dataframe(df: pd.DataFrame) -> Dict:
    """Returns a summary of the dataset for the frontend preview."""
    return {
        "shape": df.shape,
        "columns": df.columns.tolist(),
        "dtypes": df.dtypes.astype(str).to_dict(),
        "missing_counts": df.isna().sum().to_dict(),
        "duplicates": int(df.duplicated().sum())
    }
