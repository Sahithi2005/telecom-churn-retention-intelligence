-- Retention KPIs on the scored file (load outputs/scored_customers_for_powerbi.csv into a table `customers`).
-- Churn rate by contract type
SELECT Contract, COUNT(*) AS customers, ROUND(100.0 * AVG(Churn), 1) AS churn_pct
FROM customers GROUP BY Contract ORDER BY churn_pct DESC;

-- Monthly revenue at risk by risk segment
SELECT risk_segment, COUNT(*) AS customers, ROUND(SUM(MonthlyCharges), 2) AS monthly_revenue
FROM customers GROUP BY risk_segment;

-- Churn by tenure band and internet service
SELECT tenure_group, InternetService, COUNT(*) AS customers, ROUND(100.0 * AVG(Churn), 1) AS churn_pct
FROM customers GROUP BY tenure_group, InternetService ORDER BY churn_pct DESC;
