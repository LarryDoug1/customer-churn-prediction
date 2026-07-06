# Customer Churn Prediction

Machine learning pipeline for predicting customer churn in a telecommunications context. Compares multiple classifiers with hyperparameter tuning, feature importance analysis, and model interpretation.

## Features
- Synthetic dataset generation simulating realistic churn patterns
- Data preprocessing and feature engineering pipeline
- Multiple models: Logistic Regression, Random Forest, XGBoost, Neural Network
- Hyperparameter tuning via GridSearchCV
- Feature importance and SHAP-based model interpretation
- ROC curves, precision-recall curves, and confusion matrices
- Export-ready results and visualizations

## Requirements
See `requirements.txt`

## Usage
```bash
python generate_data.py
python train_model.py
python evaluate_model.py
```

## Author
**Larry Adjokatse**
