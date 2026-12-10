# Power BI guide - Telco churn

1. Get Data -> Text/CSV -> `outputs/scored_customers_for_powerbi.csv` (run `python -m churn.train` first).
2. Suggested DAX measures:
```DAX
Customers = COUNTROWS(scored)
Churned = CALCULATE([Customers], scored[Churn] = 1)
Churn Rate = DIVIDE([Churned], [Customers])
Monthly Revenue = SUM(scored[MonthlyCharges])
Revenue At Risk = CALCULATE([Monthly Revenue], scored[risk_segment] = "High")
Avg Tenure = AVERAGE(scored[tenure])
```
3. Pages: **Overview** (cards: Customers, Churn Rate, Revenue At Risk), **Segments** (Churn Rate by Contract,
   InternetService, tenure_group), **Risk list** (table of High-risk customers sorted by churn_probability, with a
   slicer for Contract and PaymentMethod).
4. Save the `.pbix` next to this file if you want it in the repo (it contains data - check licence first).
