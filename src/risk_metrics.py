from pathlib import Path
import matplotlib.pyplot as plt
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


def graficar_sharpe_sortino(returns: pd.Series, window: int = 90, periods: int = 365, rf: float = 0.0,out_path: str = "outputs/risk/sharpe_sortino.png",):
    r = returns.dropna()
    excess = r - (rf / periods)

    roll_sharpe = (excess.rolling(window).mean() / r.rolling(window).std(ddof=1)) * np.sqrt(periods)
    downside = np.sqrt((np.minimum(0.0, excess) ** 2).rolling(window).mean())
    roll_sortino = (excess.rolling(window).mean() / downside) * np.sqrt(periods)

    plt.figure(figsize=(11, 5))
    plt.plot(roll_sharpe.index, roll_sharpe, label=f"Rolling Sharpe ({window}d)")
    plt.plot(roll_sortino.index, roll_sortino, label=f"Rolling Sortino ({window}d)")
    plt.axhline(0, linestyle="--", linewidth=0.8)
    plt.title(f"Rolling Sharpe vs Sortino ({window}d)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.close()