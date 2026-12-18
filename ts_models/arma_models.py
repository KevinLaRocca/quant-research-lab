import matplotlib.pyplot as plt
import numpy as np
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


def rolling_forecast_arma(
    returns: pd.Series,
    order: tuple[int, int, int] = (1, 0, 1),
    train_size: int = 500,
    horizon: int = 60,
) -> pd.DataFrame:
    """Pronóstico 1-paso rolling (sin fuga de futuro) + intervalo del 95%."""
    s = returns.dropna().astype(float)
    preds, lower, upper, actuals, idx = [], [], [], [], []

    for t in range(train_size, min(len(s), train_size + horizon)):
        train_slice = s.iloc[t - train_size : t]
        res = ARIMA(train_slice, order=order).fit()
        fc = res.get_forecast(steps=1)
        ci = fc.conf_int(alpha=0.05).iloc[0]

        preds.append(float(fc.predicted_mean.iloc[0]))
        lower.append(float(ci.iloc[0]))
        upper.append(float(ci.iloc[1]))
        actuals.append(float(s.iloc[t]))
        idx.append(s.index[t])

    return pd.DataFrame(
        {"actual": actuals, "forecast": preds, "ci_low": lower, "ci_high": upper},
        index=idx,
    )


def plot_forecast_vs_actual(
    df_fc: pd.DataFrame,
    symbol: str = "BTC/USDT",
    label_model: str = "ARMA(1,1) via ARIMA(1,0,1)",
    out_path: str | None = None,
):
    fig, ax = plt.subplots(figsize=(12, 5.5))

    ax.plot(df_fc.index, df_fc["actual"], label="Retorno real", linewidth=1.3)
    ax.plot(
        df_fc.index,
        df_fc["forecast"],
        label=f"Pronóstico ({label_model})",
        linewidth=1.5,
        linestyle="--",
    )
    ax.fill_between(
        df_fc.index,
        df_fc["ci_low"],
        df_fc["ci_high"],
        alpha=0.2,
        label="IC 95% (incertidumbre)",
    )
    ax.axhline(0, color="gray", linewidth=0.8, linestyle=":")

    rmse = np.sqrt(np.mean((df_fc["actual"] - df_fc["forecast"]) ** 2))
    dir_acc = np.mean(np.sign(df_fc["actual"]) == np.sign(df_fc["forecast"])) * 100

    ax.set_title(
        f"{symbol} — {label_model} vs. Realidad | RMSE: {rmse:.4f} | Acierto signo: {dir_acc:.1f}%"
    )
    ax.set_ylabel("Retorno")
    ax.set_xlabel("Fecha")
    ax.legend(loc="upper right")
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    if out_path:
        fig.savefig(out_path, dpi=150)
    return fig