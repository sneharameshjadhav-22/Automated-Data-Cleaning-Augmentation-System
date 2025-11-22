from typing import Tuple, Dict
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, MinMaxScaler, LabelEncoder
from scipy import stats

def apply_transformations(df: pd.DataFrame, outlier_strategy="iqr", scaling=None, encode="auto") -> Tuple[pd.DataFrame, Dict]:
    df = df.copy()
    log = {}

    num_cols = df.select_dtypes(include="number").columns.tolist()
    cat_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()

    if outlier_strategy == "iqr":
        for col in num_cols:
            Q1, Q3 = df[col].quantile(0.25), df[col].quantile(0.75)
            IQR = Q3 - Q1
            lower, upper = Q1 - 1.5 * IQR, Q3 + 1.5 * IQR
            mask = (df[col] < lower) | (df[col] > upper)
            df.loc[mask, col] = df[col].median()
        log["outliers_fixed"] = num_cols

    if encode == "onehot":
        df = pd.get_dummies(df, columns=cat_cols)
        log["encoding"] = "onehot"
    elif encode == "label":
        for col in cat_cols:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col])
        log["encoding"] = "label"
    else:
        for col in cat_cols:
            if df[col].nunique() <= 10:
                df[col] = LabelEncoder().fit_transform(df[col])
            else:
                df = pd.get_dummies(df, columns=[col])
        log["encoding"] = "auto"

    if scaling == "minmax":
        df[num_cols] = MinMaxScaler().fit_transform(df[num_cols])
        log["scaling"] = "minmax"
    elif scaling == "standard":
        df[num_cols] = StandardScaler().fit_transform(df[num_cols])
        log["scaling"] = "standard"

    return df, log
