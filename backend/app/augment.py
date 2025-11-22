from typing import Tuple, Dict
import pandas as pd
from imblearn.over_sampling import SMOTE

def apply_smote(df: pd.DataFrame, target_col: str, random_state=42) -> Tuple[pd.DataFrame, Dict]:
    log = {}
    X = df.drop(columns=[target_col])
    y = df[target_col]
    X = pd.get_dummies(X)
    sm = SMOTE(random_state=random_state)
    X_res, y_res = sm.fit_resample(X, y)
    df_new = pd.DataFrame(X_res, columns=X.columns)
    df_new[target_col] = y_res
    log["smote_before"] = y.value_counts().to_dict()
    log["smote_after"] = y_res.value_counts().to_dict()
    return df_new, log
