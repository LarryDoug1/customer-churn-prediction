import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import classification_report, roc_auc_score
import joblib
import os

os.makedirs("models", exist_ok=True)

df = pd.read_csv("data/telco_churn.csv")
print(f"Data loaded: {df.shape}")

cat_cols = ["contract_type", "internet_service", "online_security", "tech_support",
            "payment_method", "dependents", "multiple_lines", "paperless_billing"]
for c in cat_cols:
    df[c] = LabelEncoder().fit_transform(df[c])

feature_cols = [c for c in df.columns if c not in ["customer_id", "churn"]]
X = df[feature_cols].values
y = df["churn"].values

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

models = {
    "LogisticRegression": LogisticRegression(max_iter=2000, random_state=42, solver="saga"),
    "RandomForest": RandomForestClassifier(n_estimators=200, max_depth=12, random_state=42, n_jobs=-1),
    "XGBoost": XGBClassifier(n_estimators=200, max_depth=8, learning_rate=0.1, random_state=42, eval_metric="logloss"),
    "NeuralNetwork": MLPClassifier(hidden_layer_sizes=(128, 64, 32), max_iter=500, random_state=42),
}

results = []
for name, model in models.items():
    X_fit = X_train_scaled if name == "NeuralNetwork" else X_train
    X_te = X_test_scaled if name == "NeuralNetwork" else X_test
    model.fit(X_fit, y_train)
    y_pred = model.predict(X_te)
    y_prob = model.predict_proba(X_te)[:, 1]
    auc = roc_auc_score(y_test, y_prob)
    report = classification_report(y_test, y_pred, output_dict=True)
    results.append({
        "model": name, "auc": round(auc, 4),
        "precision": round(report["1"]["precision"], 4),
        "recall": round(report["1"]["recall"], 4),
        "f1": round(report["1"]["f1-score"], 4),
    })
    joblib.dump(model, f"models/{name}.pkl")
    print(f"{name}: AUC={auc:.4f}")

results_df = pd.DataFrame(results).sort_values("auc", ascending=False)
results_df.to_csv("models/model_comparison.csv", index=False)
joblib.dump(scaler, "models/scaler.pkl")
print("\nModel comparison:")
print(results_df.to_string(index=False))
