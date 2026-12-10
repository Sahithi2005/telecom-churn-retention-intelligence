# Telecom Churn & Retention Intelligence

Churn-classification workflow on the IBM Telco Customer Churn dataset (7,043 customers), plus a scored export and
Power BI guidance for exploring customer segments and retention KPIs.

## What it does
1. **Clean** - fixes the known `TotalCharges` text/blank issue (blank only where `tenure == 0`, so set to 0).
2. **Feature engineering** - number of add-on services, average monthly spend, tenure bands, month-to-month flag.
3. **Model** - one-hot encoding + scaling + Logistic Regression, stratified 80/20 split.
4. **Evaluate** - accuracy, precision, recall, F1, ROC-AUC, confusion matrix -> `outputs/metrics.json`.
5. **Score & segment** every customer (Low / Medium / High risk) -> `outputs/scored_customers_for_powerbi.csv`.
6. **Report** - `sql/retention_kpis.sql` and `powerbi/README.md` (DAX measures + page layout).

## Results (this repo, seed 42, 80/20 split)
| Metric | Value |
|---|---|
| Accuracy | 0.799 |
| ROC-AUC | 0.842 |
| Precision / Recall (churn class) | 0.653 / 0.519 |

Across five random splits (seeds 0, 1, 7, 42, 123) accuracy ranged **0.799 - 0.812** and ROC-AUC **0.835 - 0.858**,
so a headline such as "~80.6% accuracy, 0.84 ROC-AUC" is within normal split-to-split variation. Quote a range
or use cross-validation if you want a stricter claim.

## Run
```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
export PYTHONPATH=src                                  # Windows PowerShell: $env:PYTHONPATH="src"
python -m churn.train
python -m unittest discover -s tests -v
```

## Data
`data/WA_Fn-UseC_-Telco-Customer-Churn.csv` - IBM sample Telco churn dataset as distributed on Kaggle. Check the
dataset's licence/terms on Kaggle before redistributing it publicly.

## Dataset
Source, size and download steps: [`data/README.md`](data/README.md).
