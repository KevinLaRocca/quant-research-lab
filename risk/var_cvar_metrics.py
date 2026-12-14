from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def var_cvar(returns: pd.Series, alpha: float = 0.05) -> tuple[float, float]:
    r = returns.dropna().astype(float)
    var = float(np.percentile(r, alpha * 100.0))
    tail = r[r <= var]
    cvar = float(tail.mean()) if len(tail) > 0 else var
    return var, cvar


def graficar_var_cvar(
    returns: pd.Series,
    out_path: str | Path,
    symbol: str = "BTC/USDT",
    alpha: float = 0.05,
) -> Path:
    r = returns.dropna().astype(float) * 100.0
    var_95, cvar_95 = var_cvar(r, alpha=alpha)
    var_99, cvar_99 = var_cvar(r, alpha=0.01)

    fig, ax = plt.subplots(figsize=(11, 6))

    counts, bins, patches = ax.hist(r, bins=75, density=True, alpha=0.65, edgecolor="none")
    for patch, left_edge in zip(patches, bins[:-1]):
        if left_edge <= var_95:
            patch.set_facecolor("#d9534f")
            patch.set_alpha(0.85)

    ax.axvline(var_95, color="#d9534f", linestyle="--", linewidth=1.6, label=f"VaR 95%: {var_95:.2f}%")
    ax.axvline(cvar_95, color="#8b0000", linestyle="-", linewidth=1.8, label=f"CVaR 95%: {cvar_95:.2f}%")
    ax.axvline(var_99, color="#f0ad4e", linestyle=":", linewidth=1.5, label=f"VaR 99%: {var_99:.2f}%")
    ax.axvline(cvar_99, color="#b85d00", linestyle="-.", linewidth=1.5, label=f"CVaR 99%: {cvar_99:.2f}%")

    ax.set_title(f"{symbol} — Distribución de Retornos Diarios: VaR y CVaR (Cola Izquierda)")
    ax.set_xlabel("Retorno Diario (%)")
    ax.set_ylabel("Densidad")
    ax.legend(loc="upper right")
    ax.grid(True, alpha=0.3)

    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    fig.savefig(out_file, dpi=150)
    plt.close(fig)
    return out_file