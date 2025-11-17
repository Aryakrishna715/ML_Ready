# diagnosis.py
import pandas as pd
import numpy as np


def load_csv(uploaded_file):
    """Tries multiple ways to read CSV safely."""
    try:
        return pd.read_csv(uploaded_file)
    except Exception:
        uploaded_file.seek(0)
        try:
            return pd.read_csv(uploaded_file, encoding="latin1")
        except Exception:
            uploaded_file.seek(0)
            return pd.read_csv(uploaded_file, sep=None, engine="python")


def calculate_diagnostics(df):
    """Returns diagnostics: nulls, duplicates, outliers per column."""
    diagnostics = {}

    diagnostics['num_rows'] = df.shape[0]
    diagnostics['num_columns'] = df.shape[1]
    diagnostics['columns'] = list(df.columns)
    diagnostics['missing_values'] = df.isnull().sum().to_dict()
    diagnostics['duplicate_rows'] = df.duplicated().sum()

    # Detect outliers using Z-score for numeric columns
    outliers = {}
    numeric_cols = df.select_dtypes(include=[np.number]).columns

    for col in numeric_cols:
        if df[col].std(ddof=0) == 0 or df[col].isnull().all():
            outliers[col] = 0
            continue

        z_scores = (df[col] - df[col].mean()) / df[col].std(ddof=0)
        outliers[col] = int((np.abs(z_scores) > 3).sum())

    diagnostics['outliers'] = outliers

    return diagnostics
