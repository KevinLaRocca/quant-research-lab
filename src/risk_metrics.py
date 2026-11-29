import numpy as np
import pandas as pd

def sharpe_sortino(returns: pd.Series, periods: int = 365, rf: float = 0.0):
    returns = returns.dropna()
    rf_per_period = rf / periods
    excess = returns - rf_per_period

    std = returns.std(ddof=1)
    downside = np.sqrt(np.mean(np.minimum(0.0, excess) ** 2))

    sharpe = (excess.mean() / std) * np.sqrt(periods) if std > 0 else np.nan
    sortino = (excess.mean() / downside) * np.sqrt(periods) if downside > 0 else np.nan
    return sharpe, sortino


if __name__ == "__main__":
    df = pd.read_csv("data/raw/BTC_USDT_1d.csv")
    ret = df["close"].pct_change()
    s, so = sharpe_sortino(ret, periods=365)
    print(f"Sharpe: {s:.2f} | Sortino: {so:.2f}")