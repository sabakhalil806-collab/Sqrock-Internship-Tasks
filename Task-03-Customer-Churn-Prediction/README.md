# 📉 Task 03 – Customer Churn Prediction System

Predict whether a telecom customer will **churn (leave)** or **stay**, so the business can run targeted retention campaigns.

## Dataset
**Telco Customer Churn** (IBM sample data) – 7,043 customers, 21 columns.
Kaggle: https://www.kaggle.com/datasets/blastchar/telco-customer-churn

## Pipeline
Data Collection → Preprocessing → EDA → Feature Engineering → Encoding → Train/Test Split → Model Building → Evaluation → Tuning → Risk Scoring

## Key steps
- Fixed `TotalCharges` (text → numeric, 11 blank values = brand-new customers → filled with 0)
- Engineered features: `avg_monthly_spend`, `contract_group`, `num_services`, `tenure_group`, `auto_pay`
- Stratified 80/20 split (churn rate ≈ 26.5% kept equal in train & test)
- Scaling inside pipelines (no data leakage)
- `class_weight="balanced"` to handle the imbalanced target

## Results (test set)
| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.735 | 0.500 | 0.791 | 0.613 | 0.841 |
| Decision Tree | 0.754 | 0.524 | 0.794 | 0.631 | 0.834 |
| **Random Forest** | 0.767 | 0.544 | 0.767 | **0.636** | **0.844** |
| KNN | 0.774 | 0.578 | 0.548 | 0.562 | 0.817 |
| Random Forest (Tuned) | 0.769 | 0.547 | 0.762 | 0.637 | 0.844 |

Tuning gave no meaningful gain, so the simpler default Random Forest is preferred.

## Business insights
- **Higher churn:** month-to-month contracts, first ~12 months of tenure, fiber-optic internet, electronic-check payment, high monthly charges.
- **Lower churn:** 1–2 year contracts, tech support / online security, automatic payments.
- **Retention ideas:** discounts for long contracts, bundle tech support & security, push auto-pay, proactive outreach to new customers with high churn probability.

## Screenshots
| | |
|---|---|
| ![Churn](images/01-churn-distribution.png) | ![Tenure](images/03-tenure-vs-churn.png) |
| ![Models](images/08-model-comparison.png) | ![Importance](images/11-feature-importance.png) |

## Run it
```bash
pip install -r requirements.txt
jupyter notebook customer-churn-prediction.ipynb
```
Put `WA_Fn-UseC_-Telco-Customer-Churn.csv` next to the notebook (or run on Kaggle with the dataset added).

## Tech stack
Python · Pandas · NumPy · Matplotlib · Seaborn · Scikit-learn · Joblib · Jupyter Notebook
