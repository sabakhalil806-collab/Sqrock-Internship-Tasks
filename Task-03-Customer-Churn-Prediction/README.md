<div align="center">

# 📉 Customer Churn Prediction System

### 🔮 Predict who will **leave** — and save them before they do

<img src="https://img.shields.io/badge/Task-03-ff69b4?style=for-the-badge&logo=target&logoColor=white" />
<img src="https://img.shields.io/badge/Status-Done%20✅-success?style=for-the-badge" />
<img src="https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white" />
<img src="https://img.shields.io/badge/Scikit--learn-ML-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white" />
<img src="https://img.shields.io/badge/ROC--AUC-0.844-8e44ad?style=for-the-badge" />

<br/>

🏢 **Sqrock IT Solutions – Internship Project**

<p align="center">
  <a href="https://github.com/sabakhalil806-collab/Sqrock-Internship-Tasks/blob/main/Task-03-Customer-Churn-Prediction/README.md#-overview"><img src="https://img.shields.io/badge/🎯_Overview-3498db?style=for-the-badge" alt="🎯 Overview" /></a>
  <a href="https://github.com/sabakhalil806-collab/Sqrock-Internship-Tasks/blob/main/Task-03-Customer-Churn-Prediction/README.md#-model-results"><img src="https://img.shields.io/badge/📊_Results-8e44ad?style=for-the-badge" alt="📊 Results" /></a>
  <a href="https://github.com/sabakhalil806-collab/Sqrock-Internship-Tasks/blob/main/Task-03-Customer-Churn-Prediction/README.md#-business-insights"><img src="https://img.shields.io/badge/💡_Insights-f39c12?style=for-the-badge" alt="💡 Insights" /></a>
  <a href="https://github.com/sabakhalil806-collab/Sqrock-Internship-Tasks/blob/main/Task-03-Customer-Churn-Prediction/README.md#%EF%B8%8F-gallery"><img src="https://img.shields.io/badge/🖼️_Gallery-e91e63?style=for-the-badge" alt="🖼️ Gallery" /></a>
  <a href="https://github.com/sabakhalil806-collab/Sqrock-Internship-Tasks/blob/main/Task-03-Customer-Churn-Prediction/README.md#-run-it"><img src="https://img.shields.io/badge/🚀_Run_It-27ae60?style=for-the-badge" alt="🚀 Run It" /></a>
  <a href="https://github.com/sabakhalil806-collab/Sqrock-Internship-Tasks/blob/main/Task-03-Customer-Churn-Prediction/README.md#-tech-stack"><img src="https://img.shields.io/badge/🧰_Tech_Stack-34495e?style=for-the-badge" alt="🧰 Tech Stack" /></a>
</p>

</div>

---

## 🎯 Overview

Winning a new customer costs far more than keeping one. 💸
This project builds a **machine learning system** that predicts whether a telecom customer will **churn (leave)** or **stay**, so the business can run **targeted retention campaigns** instead of guessing.

<div align="center">

| 👥 Customers | 🧾 Features | 📉 Churn Rate | 🏆 Best Model | 🎯 ROC-AUC |
|:---:|:---:|:---:|:---:|:---:|
| **7,043** | **21** | **26.5%** | **Random Forest** | **0.844** |

</div>

---

## 📦 Dataset

📁 **Telco Customer Churn** (IBM sample data) · 7,043 customers · 21 columns
<p align="center">
  <a href="https://www.kaggle.com/datasets/blastchar/telco-customer-churn"><img src="https://img.shields.io/badge/Download_from_Kaggle-20BEFF?style=for-the-badge&logo=kaggle&logoColor=white" alt="Download from Kaggle" /></a>
</p>

---

## 🛠️ Pipeline

<div align="center">

📥 **Collect** ➜ 🧹 **Clean** ➜ 🔍 **EDA** ➜ 🧬 **Feature Eng.** ➜ 🔢 **Encode** ➜ ✂️ **Split** ➜ 🤖 **Model** ➜ 📏 **Evaluate** ➜ 🎛️ **Tune** ➜ 🚨 **Risk Score**

</div>

---

## ⚙️ Key Steps

<table>
<tr>
<td width="50%" valign="top">

### 🧹 Data Cleaning
- 🔧 Fixed `TotalCharges` (text ➜ number)
- 🆕 11 blank values = brand-new customers ➜ filled with **0**
- 🗑️ Dropped `customerID`

### 🧬 Feature Engineering
- 💰 `avg_monthly_spend`
- 📝 `contract_group`
- 🛒 `num_services`
- ⏳ `tenure_group`
- 💳 `auto_pay`

</td>
<td width="50%" valign="top">

### ✂️ Smart Modelling
- ⚖️ **Stratified** 80/20 split (churn ≈ 26.5% in both sets)
- 🔒 Scaling inside **pipelines** ➜ no data leakage
- 🏋️ `class_weight="balanced"` for the imbalanced target
- 🎯 Judged on **Recall & F1**, not just accuracy
- 🔁 5-fold stratified CV for tuning

</td>
</tr>
</table>

---

## 📊 Model Results

> 🧪 All scores are on the **held-out test set** (1,409 customers).

<div align="center">

| 🤖 Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|:---|:---:|:---:|:---:|:---:|:---:|
| Logistic Regression | 0.735 | 0.500 | 0.791 | 0.613 | 0.841 |
| Decision Tree | 0.754 | 0.524 | **0.794** | 0.631 | 0.834 |
| 🏆 **Random Forest** | 0.767 | 0.544 | 0.767 | **0.636** | **0.844** |
| KNN | **0.774** | **0.578** | 0.548 | 0.562 | 0.817 |
| Random Forest (Tuned) | 0.769 | 0.547 | 0.762 | 0.637 | 0.844 |

</div>

✨ **Takeaway:** Tuning gave **no meaningful gain**, so the simpler default **Random Forest** is preferred.
⚠️ **KNN** looks good on accuracy but **misses ~half of the churners** (recall 0.548) — the weakest choice for finding at-risk customers.

<details>
<summary>🎛️ <b>Click to see the best tuned hyperparameters</b></summary>

<br/>

| Parameter | Value |
|---|---|
| `n_estimators` | 500 |
| `max_depth` | 12 |
| `min_samples_split` | 20 |
| `min_samples_leaf` | 3 |
| `max_features` | log2 |
| `class_weight` | balanced_subsample |
| **Best CV F1** | **0.6381** |

</details>

---

## 💡 Business Insights

<table>
<tr>
<th width="50%">🔴 Customers churn MORE when…</th>
<th width="50%">🟢 Customers churn LESS when…</th>
</tr>
<tr>
<td valign="top">

- 📅 On **month-to-month** contracts
- 🆕 In their **first ~12 months**
- 🌐 Using **fiber-optic** internet
- 🧾 Paying by **electronic check**
- 💸 Paying **high monthly charges**

</td>
<td valign="top">

- 📜 On **1–2 year** contracts
- 🛡️ Having **tech support / online security**
- 🏦 Using **automatic payments**

</td>
</tr>
</table>

### 🎁 Retention Ideas

| 💡 Idea | 🎯 Goal |
|---|---|
| 🏷️ Discounts for upgrading to 1–2 year contracts | Lock in loyalty |
| 📦 Bundle tech support & security | Increase stickiness |
| 💳 Push auto-pay | Reduce payment friction |
| 📞 Proactive outreach to new customers with high churn probability | Save them in months 0–12 |

---

## 🖼️ Gallery

<div align="center">

<table>
<tr>
<td align="center"><b>📉 Churn Distribution</b><br/><img src="images/01-churn-distribution.png" width="420" /></td>
<td align="center"><b>⏳ Tenure vs Churn</b><br/><img src="images/03-tenure-vs-churn.png" width="420" /></td>
</tr>
<tr>
<td align="center"><b>🏆 Model Comparison</b><br/><img src="images/08-model-comparison.png" width="420" /></td>
<td align="center"><b>📈 ROC Curves</b><br/><img src="images/10-roc-curves.png" width="420" /></td>
</tr>
<tr>
<td align="center"><b>🧩 Confusion Matrices</b><br/><img src="images/09-confusion-matrices.png" width="420" /></td>
<td align="center"><b>🔑 Top Features Driving Churn</b><br/><img src="images/11-feature-importance.png" width="420" /></td>
</tr>
</table>

</div>

<details>
<summary>📂 <b>See more charts</b></summary>

<br/>

<div align="center">

| | |
|:---:|:---:|
| <img src="images/02-monthly-charges-vs-churn.png" width="420" /><br/>💰 Monthly Charges vs Churn | <img src="images/04-churn-by-category.png" width="420" /><br/>🗂️ Churn by Category |
| <img src="images/05-correlation-heatmap.png" width="420" /><br/>🔥 Correlation Heatmap | <img src="images/06-engineered-features.png" width="420" /><br/>🧬 Engineered Features |
| <img src="images/07-feature-correlation.png" width="420" /><br/>📊 Feature Correlation | <img src="images/12-tuned-rf-confusion-matrix.png" width="420" /><br/>🎛️ Tuned RF Confusion Matrix |

</div>

</details>

---

## 🚀 Run It

```bash
# 1️⃣ Install dependencies
pip install -r requirements.txt

# 2️⃣ Launch the notebook
jupyter notebook customer-churn-prediction.ipynb
```

> 📌 Put `WA_Fn-UseC_-Telco-Customer-Churn.csv` next to the notebook, or run it on **Kaggle** with the dataset added.

---

## 🧰 Tech Stack

<div align="center">

<img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white" />
<img src="https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white" />
<img src="https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white" />
<img src="https://img.shields.io/badge/Matplotlib-11557c?style=for-the-badge" />
<img src="https://img.shields.io/badge/Seaborn-4c9bb5?style=for-the-badge" />
<img src="https://img.shields.io/badge/Scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white" />
<img src="https://img.shields.io/badge/Joblib-6c757d?style=for-the-badge" />
<img src="https://img.shields.io/badge/Jupyter-F37626?style=for-the-badge&logo=jupyter&logoColor=white" />

</div>

---

<p align="center">
  <a href="https://github.com/sabakhalil806-collab/Sqrock-Internship-Tasks/blob/main/README.md"><img src="https://img.shields.io/badge/⬅️_Back_to_All_Internship_Tasks-8e44ad?style=for-the-badge" alt="Back to all internship tasks" /></a>
</p>


</div>
