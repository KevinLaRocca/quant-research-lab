from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd


def max_drawdown(prices: pd.Series) -> tuple[float, pd.Timestamp, pd.Timestamp, pd.Series]:
    s = prices.dropna().astype(float)
    running_max = s.cummax()
    dd = (s / running_max) - 1.0
    max_dd = float(dd.min())
    trough_dt = dd.idxmin()
    peak_dt = s.loc[:trough_dt].idxmax()
    return max_dd, peak_dt, trough_dt, dd * 100.0


def graficar_max_drawdown(
    prices: pd.Series,
    out_path: str | Path,
    symbol: str = "BTC/USDT",
    window: int = 90,
) -> Path:
    s = prices.dropna().astype(float)
    running_max = s.cummax()
    max_dd, peak_dt, trough_dt, dd_pct = max_drawdown(s)
    rolling_mdd = (s / s.rolling(window=window, min_periods=1).max() - 1.0) * 100.0

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(12, 7), sharex=True, gridspec_kw={"height_ratios": [1.3, 1]}
    )

    ax1.plot(s.index, s.values, label=f"{symbol} Close", linewidth=1.4)
    ax1.plot(s.index, running_max.values, linestyle="--", alpha=0.75, label="Running Max")
    ax1.scatter([peak_dt, trough_dt], [s.loc[peak_dt], s.loc[trough_dt]], zorder=5)
    ax1.annotate(
        f"Pico: {s.loc[peak_dt]:.0f}",
        xy=(peak_dt, s.loc[peak_dt]),
        xytext=(10, 10),
        textcoords="offset points",
        fontsize=9,
    )
    ax1.annotate(
        f"Max DD: {max_dd * 100:.1f}%",
        xy=(trough_dt, s.loc[trough_dt]),
        xytext=(10, -18),
        textcoords="offset points",
        fontsize=9,
        fontweight="bold",
    )
    ax1.set_title(f"{symbol} - Max Drawdown y Picos de Caída")
    ax1.set_ylabel("Precio")
    ax1.legend(loc="upper left")
    ax1.grid(True, alpha=0.3)

    ax2.fill_between(dd_pct.index, dd_pct.values, 0, alpha=0.35, label="Drawdown (%)")
    ax2.plot(dd_pct.index, dd_pct.values, linewidth=1.0, label="Drawdown (%)")
    ax2.plot(
        rolling_mdd.index,
        rolling_mdd.values,
        linestyle="--",
        linewidth=1.0,
        alpha=0.85,
        label=f"Rolling Max DD ({window}d)",
    )
    ax2.scatter([trough_dt], [max_dd * 100.0], zorder=5)
    ax2.set_ylabel("Drawdown (%)")
    ax2.set_xlabel("Fecha")
    ax2.legend(loc="lower left")
    ax2.grid(True, alpha=0.3)

    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    fig.savefig(out_file, dpi=150)
    plt.close(fig)
    return out_file