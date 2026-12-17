# Intelligent Credit Card Fraud Detection using Machine Learning

Detects fraudulent credit card transactions using **XGBoost** and **Random Forest**.

## Problem
Only 0.17% of transactions are fraud (492 of 284,807), so accuracy is misleading. Precision, Recall, F1 and PR-AUC are used.

## Results (test set)
| Model | Precision | Recall | F1 | PR-AUC |
|---|---|---|---|---|
| Random Forest | 0.971 | 0.705 | 0.817 | 0.796 |
| XGBoost | 0.882 | 0.789 | 0.833 | 0.820 |

XGBoost is used in the app because catching fraud (Recall) matters more than avoiding a false alarm.

## Files
- `Fraud_Detection.ipynb`: EDA, training, evaluation
- `app.py`: Streamlit app
- `xgb_model.json`: trained model
- `sample_transactions.csv`: demo data

## Tech
Python, pandas, scikit-learn, XGBoost, Streamlit

## Dataset
Credit Card Fraud Detection (ULB Machine Learning Group, Kaggle).
