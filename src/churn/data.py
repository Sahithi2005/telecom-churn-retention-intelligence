"""Loading and cleaning the IBM Telco Customer Churn dataset (7,043 rows)."""
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_CSV = Path(__file__).resolve().parents[2] / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
TARGET = "Churn"
ID_COL = "customerID"
SERVICE_COLS = ["OnlineSecurity", "OnlineBackup", "DeviceProtection",
                "TechSupport", "StreamingTV", "StreamingMovies"]


def load_raw(path=DEFAULT_CSV) -> pd.DataFrame:
    return pd.read_csv(path)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Fix types and the known data issue: TotalCharges is text and blank for brand-new customers."""
    df = df.copy()
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"].astype(str).str.strip(), errors="coerce")
    # Blank TotalCharges only occurs where tenure == 0 (no bill yet) -> 0 is the correct value.
    df.loc[df["TotalCharges"].isna() & (df["tenure"] == 0), "TotalCharges"] = 0.0
    df["TotalCharges"] = df["TotalCharges"].fillna(df["TotalCharges"].median())
    df[TARGET] = (df[TARGET].str.strip() == "Yes").astype(int)
    return df


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Simple, explainable features for retention analysis."""
    df = df.copy()
    n_services = sum((df[c] == "Yes").astype(int) for c in SERVICE_COLS)
    df["n_addon_services"] = n_services
    df["avg_monthly_spend"] = np.where(df["tenure"] > 0, df["TotalCharges"] / df["tenure"].clip(lower=1),
                                       df["MonthlyCharges"])
    df["tenure_group"] = pd.cut(df["tenure"], bins=[-1, 12, 24, 48, 72],
                                labels=["0-12m", "13-24m", "25-48m", "49-72m"]).astype(str)
    df["is_month_to_month"] = (df["Contract"] == "Month-to-month").astype(int)
    return df
