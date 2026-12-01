# 📈 Sales Forecasting System

<p align="center">
  <img src="https://img.shields.io/badge/Task-01-7047EB?style=for-the-badge" />
  <img src="https://img.shields.io/badge/Python-Data%20Science-blue?style=for-the-badge&logo=python" />
  <img src="https://img.shields.io/badge/Machine%20Learning-Forecasting-green?style=for-the-badge" />
  <img src="https://img.shields.io/badge/Gradio-Interactive%20Dashboard-orange?style=for-the-badge&logo=gradio" />
</p>

<p align="center">
  <b>Transforming historical sales data into meaningful insights and intelligent future predictions.</b>
</p>

<p align="center">
  <img src="images/01_dashboard.png" alt="Sales Forecasting Dashboard" width="100%">
</p>

---

## 📌 Project Overview

The **Sales Forecasting System** is a Data Science and Machine Learning project that analyzes historical retail sales data and predicts future sales using multiple machine learning and time-series models.

The project uses the **Corporación Favorita – Store Sales** dataset from Kaggle and provides an interactive Gradio dashboard for exploring sales trends, comparing model performance, and viewing future forecasts.

🎯 **Main Objective:** Help businesses understand sales patterns, improve inventory management, estimate future revenue, and make data-driven decisions.

## 📊 Project Highlights

| 📌 Feature | 📈 Details |
|---|---|
| Dataset | Corporación Favorita – Store Sales |
| Historical Data | 958 days |
| Date Range | Jan 2015 – Aug 2017 |
| Models Explored | 17 |
| Forecast Horizon | 30 Days |
| Validation | 5 Walk-forward Windows |
| Interface | Gradio Dashboard |

---

## 🖥️ Interactive Dashboard

The application includes four main sections:

| Section | Description |
|---|---|
| 📊 Dashboard | Historical sales statistics and visualizations |
| 🔮 Sales Prediction | Sales prediction functionality |
| 🏆 Model Performance | Comparison of machine learning models |
| 📅 Future Forecast | Future sales predictions |

<details>
<summary><b>📸 Click to view Dashboard Screenshot</b></summary>

![Dashboard](images/01_dashboard.png)

</details>

---

## ⚙️ Project Workflow

<details open>
<summary><b>01. Data Collection</b></summary>

- Collected the Corporación Favorita dataset from Kaggle.
- Used train, stores, and holidays_events CSV files.

</details>

<details>
<summary><b>02. Data Cleaning</b></summary>

- Handled missing values.
- Removed duplicate records.
- Handled negative values.
- Converted dates into proper datetime format.
- Addressed missing calendar days, including 25 December.

</details>

<details>
<summary><b>03. Exploratory Data Analysis (EDA)</b></summary>

- Analyzed historical sales trends.
- Identified highest and lowest sales months.
- Explored weekday and seasonal patterns.
- Analyzed top-performing product families.
- Created line charts and bar charts.

</details>

<details>
<summary><b>04. Feature Engineering</b></summary>

Created time-based features:

- Year, Month, Day
- Weekday and Week of Year
- Weekend, Payday, and Holiday flags
- Lag Features: 1, 7, 14, and 28 days
- Rolling Mean and Standard Deviation

</details>

<details>
<summary><b>05. Model Building</b></summary>

Explored 17 model approaches, including:

**Machine Learning Models**
- Linear Regression
- Ridge Regression
- Lasso Regression
- Decision Tree
- Random Forest
- Extra Trees
- Gradient Boosting
- XGBoost
- LightGBM

**Time-Series Models**
- Holt-Winters
- SARIMAX

Also experimented with tuned models and ensemble approaches.

</details>

<details>
<summary><b>06. Prediction</b></summary>

- Generated recursive 30-day future sales forecasts.
- Compared actual and predicted sales.
- Analyzed future sales trends.

</details>

<details>
<summary><b>07. Model Evaluation</b></summary>

Evaluated models using:

- MAE (Mean Absolute Error)
- RMSE (Root Mean Squared Error)
- MAPE (Mean Absolute Percentage Error)

Used walk-forward validation across five time windows and compared performance against a seasonal-naive baseline.

</details>

---

## 🏆 Model Performance

**Best Model: Top-3 Ensemble (5-window average)**

| Evaluation Metric | Result |
|---|---:|
| MAE | ≈ 54,041 |
| RMSE | ≈ 77,495 |
| MAPE | ≈ 5.95% |
| RMSE Improvement | **31.7%** |

<p align="center">
  <img src="https://img.shields.io/badge/RMSE%20Improvement-31.7%25-success?style=for-the-badge" />
</p>

The ensemble model reduced RMSE by **31.7% compared with the seasonal-naive baseline**.

> ⚠️ Evaluation Note: Hyperparameter tuning and top-three model selection used the same validation windows, so the reported scores may be slightly optimistic.

---

## 📈 Visualizations

Explore the charts generated during the project.

| Sales Trend | Monthly Sales |
|---|---|
| ![Sales Trend](images/02_sales_trend.png) | ![Monthly Sales](images/03_monthly_sales.png) |

| Seasonality | Top Product Families |
|---|---|
| ![Seasonality](images/04_seasonality.png) | ![Product Families](images/05_top_families.png) |

| Model Comparison | Actual vs Predicted |
|---|---|
| ![Model Comparison](images/06_model_comparison.png) | ![Actual vs Predicted](images/07_actual_vs_predicted.png) |

| Feature Importance | Future Forecast |
|---|---|
| ![Feature Importance](images/08_feature_importance.png) | ![Future Forecast](images/09_future_forecast.png) |

---

## 🗂️ Project Structure

```text
Task-01-Sales-Forecasting-System/
│
├── sales-forecasting-system.ipynb
│
├── app/
│   ├── app.py
│   ├── forecast_utils.py
│   └── requirements.txt
│
└── images/
    ├── 01_dashboard.png
    ├── 02_sales_trend.png
    ├── 03_monthly_sales.png
    ├── 04_seasonality.png
    ├── 05_top_families.png
    ├── 06_model_comparison.png
    ├── 07_actual_vs_predicted.png
    ├── 08_feature_importance.png
    └── 09_future_forecast.png
```

---

## 🚀 How to Run the Project

**Step 1 – Download Dataset**

Download the dataset from:

[📥 Kaggle – Store Sales Time Series Forecasting](https://www.kaggle.com/competitions/store-sales-time-series-forecasting)

**Step 2 – Train Models**

Run the Jupyter Notebook:

```bash
sales-forecasting-system.ipynb
```

This trains the models and generates the saved model bundle and required CSV files in the application folder.

**Step 3 – Install Dependencies**

```bash
cd app
pip install -r requirements.txt
```

**Step 4 – Launch Dashboard**

```bash
python app.py
```

The Gradio application loads the saved models without retraining them.

---

## 🛠️ Technologies Used

<p>
  <img src="https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/Pandas-150458?style=flat-square&logo=pandas&logoColor=white" />
  <img src="https://img.shields.io/badge/NumPy-013243?style=flat-square&logo=numpy&logoColor=white" />
  <img src="https://img.shields.io/badge/Scikit--learn-F7931E?style=flat-square&logo=scikitlearn&logoColor=white" />
  <img src="https://img.shields.io/badge/XGBoost-EC6B23?style=flat-square" />
  <img src="https://img.shields.io/badge/LightGBM-017A4A?style=flat-square" />
  <img src="https://img.shields.io/badge/Matplotlib-11557C?style=flat-square" />
  <img src="https://img.shields.io/badge/Seaborn-6C8EBF?style=flat-square" />
  <img src="https://img.shields.io/badge/Statsmodels-4051B5?style=flat-square" />
  <img src="https://img.shields.io/badge/Gradio-F97316?style=flat-square" />
  <img src="https://img.shields.io/badge/Jupyter-F37626?style=flat-square&logo=jupyter&logoColor=white" />
</p>

---

## 📚 Key Learnings

- Practical experience with real-world sales data.
- Data preprocessing and exploratory data analysis.
- Time-based feature engineering.
- Machine learning and time-series forecasting.
- Model comparison and performance evaluation.
- Walk-forward validation and ensemble learning.
- Building interactive applications using Gradio.

---

## 👩‍💻 Project Information

**Project:** Task 01 – Sales Forecasting System  
**Organization:** Sqrock IT Solutions  
**Category:** Data Science & Machine Learning  
**Developer:** Saba Khalil
