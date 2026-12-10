"""Train and evaluate the churn model, then export a scored file for Power BI.

    python -m churn.train            (run from ./src, or set PYTHONPATH=src)
"""
import argparse
import json
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             precision_score, recall_score, f1_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from churn.data import DEFAULT_CSV, ID_COL, TARGET, add_features, clean, load_raw

ROOT = Path(__file__).resolve().parents[2]
NUMERIC = ["tenure", "MonthlyCharges", "TotalCharges", "n_addon_services", "avg_monthly_spend", "SeniorCitizen"]


def build_pipeline(categorical, numeric=NUMERIC, C=1.0):
    pre = ColumnTransformer([
        ("num", StandardScaler(), numeric),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
    ])
    return Pipeline([("prep", pre), ("clf", LogisticRegression(C=C, max_iter=2000))])


def risk_segment(p: float) -> str:
    return "High" if p >= 0.6 else "Medium" if p >= 0.3 else "Low"


def run(csv=DEFAULT_CSV, out_dir=ROOT / "outputs", test_size=0.2, seed=42):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = add_features(clean(load_raw(csv)))
    X = df.drop(columns=[TARGET, ID_COL])
    y = df[TARGET]
    categorical = [c for c in X.columns if c not in NUMERIC and X[c].dtype == object or str(X[c].dtype) == "str"]
    categorical = [c for c in categorical if c not in NUMERIC]

    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=test_size, stratify=y, random_state=seed)
    model = build_pipeline(categorical).fit(X_tr, y_tr)

    proba = model.predict_proba(X_te)[:, 1]
    pred = (proba >= 0.5).astype(int)
    metrics = {
        "rows": int(len(df)), "churn_rate": round(float(y.mean()), 4),
        "test_size": test_size, "seed": seed,
        "accuracy": round(accuracy_score(y_te, pred), 4),
        "precision": round(precision_score(y_te, pred), 4),
        "recall": round(recall_score(y_te, pred), 4),
        "f1": round(f1_score(y_te, pred), 4),
        "roc_auc": round(roc_auc_score(y_te, proba), 4),
        "confusion_matrix": confusion_matrix(y_te, pred).tolist(),
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))

    # Score every customer (out-of-sample for test rows; in-sample for train rows) for the dashboard.
    scored = df.copy()
    scored["churn_probability"] = model.predict_proba(X)[:, 1].round(4)
    scored["risk_segment"] = scored["churn_probability"].map(risk_segment)
    scored.to_csv(out_dir / "scored_customers_for_powerbi.csv", index=False)

    # Top drivers (standardised/one-hot coefficients)
    names = model.named_steps["prep"].get_feature_names_out()
    coefs = pd.Series(model.named_steps["clf"].coef_[0], index=names).sort_values()
    pd.concat([coefs.head(10), coefs.tail(10)]).rename("coefficient").to_csv(out_dir / "top_drivers.csv")
    return metrics, model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=str(DEFAULT_CSV))
    ap.add_argument("--out", default=str(ROOT / "outputs"))
    a = ap.parse_args()
    metrics, _ = run(a.csv, a.out)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
