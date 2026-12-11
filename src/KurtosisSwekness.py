from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd


def kurtosis_skew(returns: pd.Series) -> tuple[float, float]:
    r = returns.dropna().astype(float)
    if len(r) < 3:
        return float("nan"), float("nan")

    skew_val = float(r.skew())
    excess_kurt_val = float(r.kurt())
    return skew_val, excess_kurt_val


def graficar_kurtosis_skew(
    returns: pd.Series,
    window: int = 90,
    out_path: str | Path = "outputs/risk/kurtosis_skew.png",
    symbol: str = "BTC/USDT",
) -> Path:
    r = returns.dropna().astype(float)
    rolling_skew = r.rolling(window=window).skew()
    rolling_kurt = r.rolling(window=window).kurt()

    mean_ret = r.mean()
    median_ret = r.median()

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(12, 7.5), gridspec_kw={"height_ratios": [1.0, 1.3]}
    )

    ax1.hist(r * 100.0, bins=80, alpha=0.65, edgecolor="none", label="Retornos (%)")
    ax1.axvline(
        mean_ret * 100.0,
        linestyle="--",
        linewidth=1.4,
        label=f"Media ({mean_ret * 100:.2f}%)",
    )
    ax1.axvline(
        median_ret * 100.0,
        linestyle=":",
        linewidth=1.5,
        label=f"Mediana ({median_ret * 100:.2f}%)",
    )
    ax1.set_title(f"{symbol} — Distribución de Retornos y Dinámica Móvil ({window}d)")
    ax1.set_xlabel("Retorno por período (%)")
    ax1.set_ylabel("Frecuencia")
    ax1.legend(loc="upper left")
    ax1.grid(True, alpha=0.3)

    ax2.plot(
        rolling_skew.index,
        rolling_skew,
        linewidth=1.4,
        label=f"Skewness ({window}d rolling)",
    )
    ax2.plot(
        rolling_kurt.index,
        rolling_kurt,
        linewidth=1.4,
        alpha=0.85,
        label=f"Excess Kurtosis ({window}d rolling)",
    )
    ax2.axhline(0.0, linestyle="--", linewidth=1.0, alpha=0.7, label="Referencia Normal (0)")

    ax2.set_xlabel("Fecha")
    ax2.set_ylabel("Valor de la métrica")
    ax2.legend(loc="upper left")
    ax2.grid(True, alpha=0.3)

    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    fig.savefig(out_file, dpi=150)
    plt.close(fig)
    return out_file