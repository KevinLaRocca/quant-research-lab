from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def volatilidad_movil(returns: pd.Series, window: int = 90, periods: int | None = None) -> tuple[float, pd.Series]:
    r = returns.dropna().astype(float)
    rolling_vol = r.rolling(window=window).std()

    if periods is not None:
        rolling_vol = rolling_vol * np.sqrt(periods)

    ultima_vol = float(rolling_vol.dropna().iloc[-1]) if not rolling_vol.dropna().empty else float("nan")
    return ultima_vol, rolling_vol


def graficar_comparacion_volatilidad(series_por_activo: dict[str, pd.Series], window: int = 90, out_path: str | Path = "outputs/risk/comparacion_volatilidad.png") -> Path:
    df_vol = pd.DataFrame(series_por_activo).dropna(how="all").sort_index()

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 7.5), sharex=True, gridspec_kw={"height_ratios": [1.0, 1.3]})

    for label, s in df_vol.items():
        ax1.plot(s.index, s * 100.0, linewidth=1.2, alpha=0.85, label=f"{label} Vol {window}d (%)")

    ax1.set_title(f"Comparación de Volatilidad Móvil ({window} días)")
    ax1.set_ylabel("Volatilidad (%)")
    ax1.legend(loc="upper left")
    ax1.grid(True, alpha=0.3)

    if len(df_vol.columns) >= 2:
        cols = list(df_vol.columns)
        for col in cols:
            otros = [c for c in cols if c != col]
            media_otros = df_vol[otros].mean(axis=1)
            diff_pp = (df_vol[col] - media_otros) * 100.0
            ax2.plot(diff_pp.index, diff_pp, linewidth=1.2, alpha=0.85, label=f"{col} vs media resto [pp]")

        ax2.axhline(0.0, linestyle="--", linewidth=1.0, alpha=0.7)
        ax2.set_ylabel("Diferencia (pp)")
        ax2.legend(loc="upper left")
        ax2.grid(True, alpha=0.3)

    ax2.set_xlabel("Fecha")

    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    fig.savefig(out_file, dpi=150)
    plt.close(fig)
    return out_file