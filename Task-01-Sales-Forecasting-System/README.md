# 📈 Task 1: Sales Forecasting System

A data science project that analyses historical sales and predicts future sales with machine learning and classic time-series models, delivered through an interactive Gradio dashboard.

**Dataset:** [Corporación Favorita – Store Sales (Kaggle)](https://www.kaggle.com/competitions/store-sales-time-series-forecasting) · 958 days of daily sales (2015-01-01 → 2017-08-15), all stores and product families.

## Dashboard
![Dashboard](images/01_dashboard.png)

## Project steps
1. **Data collection** – Kaggle CSV files (`train`, `stores`, `holidays_events`)
2. **Data cleaning** – duplicates, missing values, negative values, date conversion, missing calendar days (25 Dec)
3. **EDA** – sales trend, highest/lowest months, weekday and seasonal patterns, top product families
4. **Feature engineering** – year, month, day, weekday, week of year, weekend/payday/holiday flags, lag features (1, 7, 14, 28 days), rolling mean/std
5. **Model building** – 17 models: Linear, Ridge, Lasso, Decision Tree, Random Forest, Extra Trees, Gradient Boosting, XGBoost, LightGBM, Holt-Winters, SARIMAX, tuned versions and ensembles
6. **Prediction** – recursive 30-day forecasts; actual vs predicted comparison
7. **Evaluation** – MAE, RMSE and MAPE using **walk-forward validation** on 5 time windows, compared with a seasonal-naive baseline

## Results
| Metric | Best model (Ensemble top-3, 5-window average) |
|---|---|
| MAE | ≈ 54,041 |
| RMSE | ≈ 77,495 |
| MAPE | ≈ 5.95 % |

The best model reduces RMSE by **31.7 %** compared with the seasonal-naive baseline.
*Note: tuning and the top-3 selection used the same validation windows, so scores are slightly optimistic.*

## Charts
| | |
|---|---|
| ![Trend](images/02_sales_trend.png) | ![Monthly](images/03_monthly_sales.png) |
| ![Seasonality](images/04_seasonality.png) | ![Families](images/05_top_families.png) |
| ![Models](images/06_model_comparison.png) | ![Actual vs predicted](images/07_actual_vs_predicted.png) |
| ![Importance](images/08_feature_importance.png) | ![Forecast](images/09_future_forecast.png) |

## Folder structure
```
Task-01-Sales-Forecasting-System/
├── sales-forecasting-system.ipynb   # full notebook (cleaning → EDA → models → app)
├── app/
│   ├── app.py                       # Gradio app (loads saved models, never retrains)
│   ├── forecast_utils.py            # shared feature code
│   └── requirements.txt
└── images/                          # screenshots and charts
```

## How to run
1. Download the dataset from Kaggle and put it next to the notebook (or run the notebook on Kaggle).
2. Run `sales-forecasting-system.ipynb` – it trains the models and writes `model_bundle.joblib` and the CSV files into the `app/` folder (`hf_space/` in the notebook).
3. Launch the app:
```bash
cd app
pip install -r requirements.txt
python app.py
```

## Tech stack
Python, Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn, XGBoost, LightGBM, Statsmodels, Gradio, Jupyter Notebook
