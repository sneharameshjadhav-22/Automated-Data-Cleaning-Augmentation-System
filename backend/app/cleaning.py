from typing import Tuple, Dict
import pandas as pd
import numpy as np
from textblob import TextBlob

def basic_clean(df: pd.DataFrame, impute_numeric="median", impute_categorical="most_frequent") -> Tuple[pd.DataFrame, Dict]:
    df = df.copy()
    log = {}

    str_cols = df.select_dtypes(include="object").columns.tolist()
    num_cols = df.select_dtypes(include="number").columns.tolist()

    for col in str_cols:
        df[col] = df[col].astype(str).str.strip().str.lower()
    log["string_normalized"] = str_cols

    before = len(df)
    df.drop_duplicates(inplace=True)
    log["duplicates_removed"] = before - len(df)

    for col in str_cols:
        df[col] = df[col].apply(lambda x: str(TextBlob(x).correct()) if len(x) > 0 else x)
    log["typo_fixed_columns"] = str_cols

    for col in num_cols:
        if impute_numeric == "mean":
            df[col].fillna(df[col].mean(), inplace=True)
        else:
            df[col].fillna(df[col].median(), inplace=True)
    log["numeric_imputed"] = num_cols

    for col in str_cols:
        if impute_categorical == "most_frequent":
            df[col].fillna(df[col].mode()[0], inplace=True)
        else:
            df[col].fillna("unknown", inplace=True)
    log["categorical_imputed"] = str_cols

    return df, log
