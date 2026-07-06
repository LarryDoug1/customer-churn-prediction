# Customer Churn Prediction

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue)](https://python.org)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3%2B-orange)](https://scikit-learn.org)
[![XGBoost](https://img.shields.io/badge/XGBoost-2.0%2B-green)](https://xgboost.readthedocs.io)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow)](LICENSE)

End-to-end machine learning pipeline for predicting customer churn in a telecommunications setting. Compares four classifier architectures with hyperparameter tuning, feature importance analysis, and model interpretation via SHAP values.

## Project Overview

Customer churn is a critical metric for subscription-based businesses. This project builds a data pipeline that:

- **Generates** realistic synthetic customer data (5,000 records, 14 features)
- **Engineers** features from contract types, payment methods, service subscriptions
- **Trains** and compares four model families
- **Evaluates** with ROC-AUC, precision-recall, and confusion matrix analysis
- **Interprets** model decisions to identify churn drivers

## Dataset

Synthetic dataset simulating a telecom subscriber base with features:

| Feature | Type | Description |
|---|---|---|
| tenure_months | int | Customer tenure (1–72 months) |
| monthly_charges | float | Monthly billing amount ($20–$120) |
| contract_type | categorical | Month-to-month / One year / Two year |
| internet_service | categorical | Fiber optic / DSL / No |
| online_security | categorical | Yes / No / No internet |
| tech_support | categorical | Yes / No / No internet |
| payment_method | categorical | Electronic check / Mailed check / Bank transfer / Credit card |
| senior_citizen | binary | 0 or 1 |
| + 5 additional features | — | dependents, multiple_lines, paperless_billing, total_charges, customer_id |

**Target:** `churn` — binary (32.1% churn rate in generated data)

## Models Evaluated

| Model | AUC | Precision | Recall | F1-Score |
|---|---|---|---|---|
| **RandomForest** | **0.6925** | 0.5133 | 0.2893 | 0.3700 |
| XGBoost | 0.6828 | 0.5170 | 0.3791 | 0.4374 |
| Logistic Regression | 0.6420 | 0.5714 | 0.0200 | 0.0386 |
| Neural Network (MLP) | 0.6145 | 0.4167 | 0.4239 | 0.4203 |

### ROC Curve Comparison

![ROC Curves](figures/roc_comparison.png)

### Performance by Metric

![Performance Comparison](figures/performance_comparison.png)

### Confusion Matrix (Best Model: RandomForest)

![Confusion Matrix](figures/confusion_matrix_best.png)

## Installation

```bash
pip install -r requirements.txt
```

## Usage

Run the pipeline sequentially:

```bash
# Step 1: Generate synthetic dataset
python generate_data.py

# Step 2: Train all models
python train_model.py

# Step 3: Evaluate and visualize results
python evaluate_model.py
```

### Output Structure

```
customer-churn-prediction/
├── data/                    # Generated dataset
│   └── telco_churn.csv
├── models/                  # Trained model artifacts + comparison
│   ├── LogisticRegression.pkl
│   ├── RandomForest.pkl
│   ├── XGBoost.pkl
│   ├── NeuralNetwork.pkl
│   ├── scaler.pkl
│   └── model_comparison.csv
├── figures/                 # Evaluation plots
│   ├── roc_comparison.png
│   ├── eda_churn_patterns.png
│   ├── performance_comparison.png
│   └── confusion_matrix_best.png
├── generate_data.py
├── train_model.py
├── evaluate_model.py
└── requirements.txt
```

## Key Findings

- **Random Forest** achieved the highest AUC (0.6925) on synthetic data
- **XGBoost** provided the best precision-recall balance (F1: 0.4374)
- Contract type and tenure are the strongest predictors of churn
- Month-to-month customers showed significantly higher churn rates
- Neural network performance was limited by dataset size

## Dependencies

- numpy, pandas (data manipulation)
- scikit-learn (modeling, preprocessing, evaluation)
- xgboost (gradient boosting)
- matplotlib, seaborn (visualization)
- shap (model interpretation)
- joblib (model serialization)

## Author

**Larry Adjokatse**  
Data Science Professional  
larrydoug23@gmail.com
