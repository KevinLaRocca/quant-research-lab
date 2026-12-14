import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.tsa.stattools import acf
from statsmodels.stats.diagnostic import acorr_ljungbox


def simple_returns(prices: pd.Series) -> pd.Series:
    return prices.pct_change().dropna()


def log_returns(prices: pd.Series) -> pd.Series:
    return np.log(prices / prices.shift(1)).dropna()


def rolling_correlation(returns_a: pd.Series, returns_b: pd.Series, window: int = 30) -> pd.Series:
    aligned = pd.concat([returns_a, returns_b], axis=1).dropna()
    return aligned.iloc[:, 0].rolling(window).corr(aligned.iloc[:, 1]).dropna()


def beta(asset_returns: pd.Series, market_returns: pd.Series) -> float:
    aligned = pd.concat([asset_returns, market_returns], axis=1).dropna()
    cov = np.cov(aligned.iloc[:, 0], aligned.iloc[:, 1])[0, 1]
    var_m = np.var(aligned.iloc[:, 1], ddof=1)
    return float(cov / var_m)


def var_backtest(returns: pd.Series, var_series: pd.Series | float, alpha: float = 0.05) -> dict:
    if isinstance(var_series, pd.Series):
        aligned = pd.concat([returns, var_series], axis=1).dropna()
        r = aligned.iloc[:, 0]
        v = aligned.iloc[:, 1]
    else:
        r = returns.dropna()
        v = var_series

    threshold = -np.abs(v)
    exceptions = r < threshold
    n = len(r)
    x = int(exceptions.sum())
    expected_rate = alpha
    observed_rate = x / n

    if x == 0:
        lr_pof = -2 * (n * np.log(1 - expected_rate))
    elif x == n:
        lr_pof = -2 * (n * np.log(expected_rate))
    else:
        lr_pof = -2 * (
            np.log(((1 - expected_rate) ** (n - x)) * (expected_rate ** x))
            - np.log(((1 - observed_rate) ** (n - x)) * (observed_rate ** x))
        )

    p_value = float(1 - stats.chi2.cdf(lr_pof, df=1))

    return {
        "observations": n,
        "exceptions": x,
        "expected_exceptions": n * expected_rate,
        "expected_rate": expected_rate,
        "observed_rate": observed_rate,
        "kupiec_stat": float(lr_pof),
        "kupiec_pvalue": p_value,
    }


def autocorrelation_diagnostics(returns: pd.Series, nlags: int = 10) -> dict:
    r = returns.dropna()
    r_sq = r ** 2

    acf_r = acf(r, nlags=nlags, fft=True)
    acf_r_sq = acf(r_sq, nlags=nlags, fft=True)

    lb_r = acorr_ljungbox(r, lags=[nlags], return_df=True)
    lb_r_sq = acorr_ljungbox(r_sq, lags=[nlags], return_df=True)

    return {
        "acf_returns": acf_r,
        "acf_squared_returns": acf_r_sq,
        "ljungbox_returns_stat": float(lb_r["lb_stat"].iloc[0]),
        "ljungbox_returns_pvalue": float(lb_r["lb_pvalue"].iloc[0]),
        "ljungbox_squared_stat": float(lb_r_sq["lb_stat"].iloc[0]),
        "ljungbox_squared_pvalue": float(lb_r_sq["lb_pvalue"].iloc[0]),
    }