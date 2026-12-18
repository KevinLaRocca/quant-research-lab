import pandas as pd
from statsmodels.tsa.arima.model import ARIMA


def fit_ar(returns: pd.Series, p: int = 2, steps: int = 5):
    model = ARIMA(returns, order=(p, 0, 0)).fit()
    return model, model.forecast(steps=steps)


def fit_ma(returns: pd.Series, q: int = 2, steps: int = 5):
    model = ARIMA(returns, order=(0, 0, q)).fit()
    return model, model.forecast(steps=steps)


def fit_arma(returns: pd.Series, p: int = 1, q: int = 1, steps: int = 5):
    model = ARIMA(returns, order=(p, 0, q)).fit()
    return model, model.forecast(steps=steps)