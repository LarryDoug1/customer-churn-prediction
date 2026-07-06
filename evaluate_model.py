import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import roc_curve, precision_recall_curve, confusion_matrix, classification_report
import os

os.makedirs("figures", exist_ok=True)

df = pd.read_csv("data/telco_churn.csv")
results = pd.read_csv("models/model_comparison.csv")
print("Model Performance Summary:")
print(results.to_string(index=False))

cat_cols = ["contract_type", "internet_service", "online_security", "tech_support",
            "payment_method", "dependents", "multiple_lines", "paperless_billing"]
for c in cat_cols:
    df[c] = LabelEncoder().fit_transform(df[c])

feature_cols = [c for c in df.columns if c not in ["customer_id", "churn"]]
X = df[feature_cols].values
y = df["churn"].values
_, X_test, _, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)

scaler = joblib.load("models/scaler.pkl")
X_test_scaled = scaler.transform(X_test)

plt.figure(figsize=(10, 8))
colors = ["#3498db", "#2ecc71", "#e74c3c", "#9b59b6"]
for i, row in results.iterrows():
    model = joblib.load(f"models/{row['model']}.pkl")
    is_nn = row["model"] == "NeuralNetwork"
    X_te = X_test_scaled if is_nn else X_test
    y_prob = model.predict_proba(X_te)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    plt.plot(fpr, tpr, color=colors[i], lw=2, label=f"{row['model']} (AUC={row['auc']:.3f})")

plt.plot([0, 1], [0, 1], "k--", lw=1)
plt.xlim([0, 1]); plt.ylim([0, 1.05])
plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate")
plt.title("ROC Curves - Customer Churn Prediction"); plt.legend(loc="lower right")
plt.savefig("figures/roc_comparison.png", dpi=150, bbox_inches="tight")
print("Saved roc_comparison.png")

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
sns.countplot(data=df, x="churn", ax=axes[0, 0])
axes[0, 0].set_title("Churn Distribution")
sns.boxplot(data=df, x="churn", y="tenure_months", ax=axes[0, 1])
axes[0, 1].set_title("Tenure by Churn")
sns.boxplot(data=df, x="churn", y="monthly_charges", ax=axes[1, 0])
axes[1, 0].set_title("Monthly Charges by Churn")
churn_by_contract = df.groupby("contract_type")["churn"].mean().sort_values()
churn_by_contract.plot(kind="bar", ax=axes[1, 1], color=["#2ecc71", "#f39c12", "#e74c3c"])
axes[1, 1].set_title("Churn Rate by Contract Type")
axes[1, 1].set_ylabel("Churn Rate")
plt.tight_layout()
plt.savefig("figures/eda_churn_patterns.png", dpi=150)
print("Saved eda_churn_patterns.png")

model_names = results["model"].tolist()
metrics_data = {"Precision": results["precision"].tolist(), "Recall": results["recall"].tolist(), "F1-Score": results["f1"].tolist()}
x = np.arange(len(model_names)); w = 0.25
plt.figure(figsize=(10, 6))
for i, (label, vals) in enumerate(metrics_data.items()):
    plt.bar(x + i * w, vals, w, label=label)
plt.xticks(x + w, model_names, rotation=15)
plt.ylabel("Score"); plt.title("Model Performance Comparison"); plt.legend(); plt.tight_layout()
plt.savefig("figures/performance_comparison.png", dpi=150, bbox_inches="tight")
print("Saved performance_comparison.png")

best_model = results.iloc[0]
model = joblib.load(f"models/{best_model['model']}.pkl")
is_nn = best_model["model"] == "NeuralNetwork"
X_te = X_test_scaled if is_nn else X_test
y_pred = model.predict(X_te)
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6, 5)); sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.title(f"Confusion Matrix - {best_model['model']}")
plt.xlabel("Predicted"); plt.ylabel("Actual")
plt.savefig("figures/confusion_matrix_best.png", dpi=150, bbox_inches="tight")
print("Saved confusion_matrix_best.png")

print(f"\nBest model: {best_model['model']} (AUC={best_model['auc']:.4f})")
print(classification_report(y_test, model.predict(X_te)))
plt.close("all")
