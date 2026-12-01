import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.metrics import mean_absolute_error, mean_squared_error

LAGS = [1, 7, 14, 28]
HOLIDAYS = pd.DatetimeIndex([])      # set after import (by the notebook and by the app)


def calendar_features(dates):
    dates = pd.DatetimeIndex(dates)
    f = pd.DataFrame(index=dates)
    f["year"]       = dates.year
    f["month"]      = dates.month
    f["day"]        = dates.day
    f["dayofweek"]  = dates.dayofweek
    f["weekofyear"] = dates.isocalendar().week.astype(int).values
    f["dayofyear"]  = dates.dayofyear
    f["is_weekend"] = (dates.dayofweek >= 5).astype(int)
    f["is_payday"]  = ((dates.day == 15) | dates.is_month_end).astype(int)
    # holiday features
    f["is_holiday"] = dates.isin(HOLIDAYS).astype(int)
    f["is_newyear"] = ((dates.month == 1) & (dates.day == 1)).astype(int)
    xmas = pd.DatetimeIndex([pd.Timestamp(int(y), 12, 25) for y in dates.year])
    f["days_to_xmas"] = np.clip((xmas - dates).days, -10, 30)
    return f


def make_supervised(s):
    """Turn a daily sales series into a table: one row per day, features + target y."""
    X = calendar_features(s.index)
    for l in LAGS:
        X[f"lag_{l}"] = s.shift(l)
    X["roll_7"]     = s.shift(1).rolling(7).mean()
    X["roll_28"]    = s.shift(1).rolling(28).mean()
    X["roll_7_std"] = s.shift(1).rolling(7).std()
    X["y"] = s
    return X.dropna()


def forecast_recursive(model, history, future_dates, cols):
    """Forecast the future dates with any model of this project.

    - machine-learning models: predict day by day, each prediction becomes a lag for the next day
    - StatModel / ForecastEnsemble: they know how to forecast by themselves (forecast_series)
    """
    future_dates = pd.DatetimeIndex(future_dates)
    if hasattr(model, "forecast_series"):
        return model.forecast_series(history, future_dates, cols)

    hist = history.copy()
    preds = []
    for d in future_dates:
        row = calendar_features(pd.DatetimeIndex([d])).iloc[0].to_dict()
        for l in LAGS:
            row[f"lag_{l}"] = hist.iloc[-l]
        row["roll_7"]     = hist.iloc[-7:].mean()
        row["roll_28"]    = hist.iloc[-28:].mean()
        row["roll_7_std"] = hist.iloc[-7:].std()
        p = max(float(model.predict(pd.DataFrame([row])[cols])[0]), 0.0)
        preds.append(p)
        hist.loc[d] = p
    return pd.Series(preds, index=future_dates)


class StatModel(BaseEstimator):
    """Classic time-series model with a scikit-learn style interface.

    kind = "holt_winters": exponential smoothing with damped trend and weekly seasonality
    kind = "sarimax"     : SARIMA(1,1,1)(1,1,1,7) that also receives holiday and payday flags

    The model is fitted ONCE (fit) and afterwards forecasts directly from the end of the
    training data, so the Gradio app can load it without retraining.
    """
    def __init__(self, kind="holt_winters"):
        self.kind = kind

    def _exog(self, dates):
        return calendar_features(dates)[["is_holiday", "is_payday"]].astype(float)

    def _build_sarimax(self, y):
        from statsmodels.tsa.statespace.sarimax import SARIMAX
        return SARIMAX(y, exog=self._exog(y.index), order=(1, 1, 1), seasonal_order=(1, 1, 1, 7))

    def _fit_series(self, y):
        y = pd.Series(np.asarray(y, dtype=float), index=pd.DatetimeIndex(y.index)).asfreq("D")
        if self.kind == "holt_winters":
            from statsmodels.tsa.holtwinters import ExponentialSmoothing
            self.res_ = ExponentialSmoothing(y, trend="add", damped_trend=True, seasonal="add",
                                             seasonal_periods=7, initialization_method="estimated").fit()
        elif self.kind == "sarimax":
            res = self._build_sarimax(y).fit(disp=False, maxiter=200)
            # keep only the estimated parameters and the sales series (a few KB). The full results
            # object is ~20 MB; the model is rebuilt from these (NOT re-estimated) when forecasting.
            self.params_, self.y_ = np.asarray(res.params), y
        else:
            raise ValueError(f"unknown kind: {self.kind}")
        self.last_date_ = y.index[-1]
        return self

    def fit(self, X, y):                 # X is ignored: these models use only the sales history
        return self._fit_series(y)

    def forecast_series(self, history, dates, cols=None):
        dates = pd.DatetimeIndex(dates)
        if not hasattr(self, "last_date_") or history.index[-1] != self.last_date_:
            self._fit_series(history)    # safety net: only if the history differs from the fitted one
        n = (dates[-1] - self.last_date_).days
        future = pd.date_range(self.last_date_ + pd.Timedelta(days=1), periods=n, freq="D")
        if self.kind == "sarimax":
            res = self._build_sarimax(self.y_).filter(self.params_)     # same parameters, no new fitting
            fc = res.forecast(n, exog=self._exog(future))
        else:
            fc = self.res_.forecast(n)
        fc = pd.Series(np.asarray(fc, dtype=float), index=future).reindex(dates)
        return fc.clip(lower=0)


class ForecastEnsemble:
    """Average of the forecasts of several already-trained models."""
    def __init__(self, members, names=None):
        self.members = list(members)
        self.names = list(names) if names is not None else [str(i) for i in range(len(self.members))]

    def forecast_series(self, history, dates, cols=None):
        preds = [forecast_recursive(m, history, dates, cols) for m in self.members]
        return pd.concat(preds, axis=1).mean(axis=1)


def evaluate(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true, dtype=float), np.asarray(y_pred, dtype=float)
    return {"MAE":    mean_absolute_error(y_true, y_pred),
            "RMSE":   float(np.sqrt(mean_squared_error(y_true, y_pred))),
            "MAPE %": float(np.mean(np.abs((y_true - y_pred) / y_true)) * 100)}