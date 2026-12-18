from arch import arch_model
import pandas as pd


def fit_arch(returns_pct: pd.Series, p: int = 1, horizon: int = 5):
    spec = arch_model(returns_pct, mean="Constant", vol="ARCH", p=p, dist="normal")
    res = spec.fit(disp="off")
    forecast = res.forecast(horizon=horizon)
    return res, forecast


def fit_garch(returns_pct: pd.Series, p: int = 1, q: int = 1, horizon: int = 5):
    spec = arch_model(
        returns_pct, mean="Constant", vol="GARCH", p=p, q=q, dist="t"
    )
    res = spec.fit(disp="off")
    forecast = res.forecast(horizon=horizon)
    return res, forecast