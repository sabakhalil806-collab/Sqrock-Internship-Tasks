# Task 05: Stock Market Prediction System (Apple, AAPL)

Predicts the next-day closing price of Apple stock using historical data and machine learning, with full exploratory analysis, model comparison and visualizations.

**Dataset:** [Apple Stock Price History (Kaggle)](https://www.kaggle.com/datasets/aleksandrdubrovin/apple-stock-price-history), 2,539 daily records, Feb 2012 to Mar 2022
**Notebook:** [`stock-market-prediction-system.ipynb`](stock-market-prediction-system.ipynb) (built and run on Kaggle)

## What was done
1. **Data collection:** Date, Open, High, Low, Close and Volume from Investing.com format (volume text such as `73.63M` converted to numbers).
2. **Cleaning and preprocessing:** missing values and duplicates checked, dates sorted oldest to newest, one corrupted row (a Saturday entry with a flat price of 96.95) detected and removed, MinMax scaling fitted on training data only.
3. **EDA:** price trend, 20/50/200-day moving averages, volume analysis, yearly returns, correlation heatmap, automatic insights.
4. **Models:** Linear Regression, Decision Tree, Random Forest, XGBoost (return-based), Random Forest (return-based), LSTM.
5. **Training and testing:** time-based 80/20 split with no shuffling (train 2012-12 to 2020-05, test 2020-05 to 2022-03).
6. **Evaluation:** MAE, MSE, RMSE, R2, MAPE, compared against a naive baseline (tomorrow = today).
7. **Dashboard:** history, actual vs predicted, all-model comparison, residuals, feature importance.
8. **Bonus:** buy/sell signals (MA20/MA50 crossover) with backtest, LSTM neural network, next-day prediction.

## Results
![Results table](screenshots/05-results-table.png)

| Model | RMSE | R2 |
|---|---|---|
| Baseline (yesterday = tomorrow) | 2.5146 | 0.9891 |
| **Linear Regression** | **2.5149** | **0.9891** |
| XGBoost (return-based) | 3.5844 | 0.9778 |
| Random Forest (return-based) | 4.0534 | 0.9716 |
| LSTM | 18.874 | 0.3838 |
| Decision Tree / Random Forest (raw price) | ~59 | about -5.0 |

![Actual vs predicted](screenshots/04-actual-vs-predicted.png)

## Key findings
- Next-day price is almost entirely explained by the previous close: Linear Regression only ties the naive baseline.
- Tree models trained on raw prices failed because the test period reached $182 while training prices never exceeded $82, and trees cannot extrapolate beyond their training range.
- Predicting next-day percentage returns instead of price fixed most of this problem (XGBoost RMSE 3.58).
- The MA20/MA50 crossover strategy ($1 grows to $4.41) underperformed buy-and-hold ($8.59) over this period.

## Screenshots
| | |
|---|---|
| ![Price trend](screenshots/01-price-trend.png) | ![Moving averages](screenshots/02-moving-averages.png) |
| ![Heatmap](screenshots/03-heatmap.png) | ![Volume](screenshots/08-volume-and-yearly-returns.png) |
| ![All models](screenshots/06-all-models-comparison.png) | ![Signals](screenshots/11-buy-sell-signals.png) |

## How to run
1. Open the notebook on [Kaggle](https://www.kaggle.com) and add the dataset above as input (or change the `BASE` path in the first code cell).
2. Click **Run All**.

## Tech stack
Python, Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn, XGBoost, TensorFlow/Keras, Plotly, Kaggle Notebooks.

> This project is for learning purposes only and is not financial advice.
