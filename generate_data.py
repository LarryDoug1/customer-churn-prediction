import numpy as np
import pandas as pd

np.random.seed(42)
n = 5000

data = {
    "customer_id": [f"CUST_{i:05d}" for i in range(n)],
    "tenure_months": np.random.randint(1, 73, n),
    "monthly_charges": np.round(np.random.uniform(20, 120, n), 2),
    "total_charges": np.zeros(n),
    "contract_type": np.random.choice(["Month-to-month", "One year", "Two year"], n, p=[0.55, 0.25, 0.20]),
    "internet_service": np.random.choice(["Fiber optic", "DSL", "No"], n, p=[0.44, 0.34, 0.22]),
    "online_security": np.random.choice(["Yes", "No", "No internet"], n, p=[0.28, 0.50, 0.22]),
    "tech_support": np.random.choice(["Yes", "No", "No internet"], n, p=[0.26, 0.52, 0.22]),
    "payment_method": np.random.choice(["Electronic check", "Mailed check", "Bank transfer", "Credit card"], n, p=[0.34, 0.22, 0.25, 0.19]),
    "senior_citizen": np.random.choice([0, 1], n, p=[0.84, 0.16]),
    "dependents": np.random.choice(["Yes", "No"], n, p=[0.30, 0.70]),
    "multiple_lines": np.random.choice(["Yes", "No", "No phone service"], n, p=[0.42, 0.48, 0.10]),
    "paperless_billing": np.random.choice(["Yes", "No"], n, p=[0.60, 0.40]),
}

df = pd.DataFrame(data)
df["total_charges"] = df["tenure_months"] * df["monthly_charges"]

churn_prob = (
    0.30
    + 0.25 * (df["contract_type"] == "Month-to-month").astype(int)
    + 0.15 * (df["internet_service"] == "Fiber optic").astype(int)
    - 0.10 * (df["online_security"] == "Yes").astype(int)
    - 0.08 * (df["tech_support"] == "Yes").astype(int)
    - 0.005 * df["tenure_months"]
    + 0.10 * (df["payment_method"] == "Electronic check").astype(int)
    + 0.05 * df["senior_citizen"]
    + np.random.normal(0, 0.05, n)
)
churn_prob = np.clip(churn_prob, 0.05, 0.95)
df["churn"] = (np.random.rand(n) < churn_prob).astype(int)

df.to_csv("data/telco_churn.csv", index=False)
print(f"Generated {n} records with {df['churn'].sum()} churned ({df['churn'].mean()*100:.1f}%)")
