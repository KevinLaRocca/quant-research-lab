from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ts_models.arma_models import fit_ar, fit_arma, fit_ma
from ts_models.garch_models import fit_arch, fit_garch

np.set_printoptions(suppress=True, precision=6)


def load_btc_returns(csv_path: str):
    df = pd.read_csv(csv_path)
    date_col = "Date" if "Date" in df.columns else "date"
    close_col = "Close" if "Close" in df.columns else "close"

    df[date_col] = pd.to_datetime(df[date_col])
    df = df.sort_values(date_col).set_index(date_col)

    log_returns = np.log(df[close_col] / df[close_col].shift(1)).dropna()
    returns_pct = (100.0 * df[close_col].pct_change()).dropna()
    return log_returns, returns_pct


def plot_garch_post(
    returns_pct: pd.Series,
    garch_res,
    garch_fc,
    out_path: Path,
    symbol: str = "BTC/USDT (1d)",
    tail: int = 365,
):
    r = returns_pct.dropna().iloc[-tail:]
    cond_vol = garch_res.conditional_volatility.reindex(r.index)

    # Volatilidad realizada (RMS 5d) solo como referencia visual sutil
    realized_vol = np.sqrt((returns_pct.pow(2)).rolling(window=5, min_periods=1).mean()).reindex(r.index)

    # Pronóstico próximos 5 días
    fc_var = np.asarray(garch_fc.variance.iloc[-1].values, dtype=float)
    fc_vol = np.sqrt(np.maximum(fc_var, 0.0))

    last_dt = r.index[-1]
    freq = pd.infer_freq(r.index) or "D"
    fc_idx = pd.date_range(start=last_dt, periods=len(fc_vol) + 1, freq=freq)[1:]

    # Métricas clave para el subtítulo
    alpha = float(garch_res.params.get("alpha[1]", 0.0))
    beta = float(garch_res.params.get("beta[1]", 0.0))
    nu = float(garch_res.params.get("nu", np.nan))
    persistencia = alpha + beta

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(12, 6.8), sharex=True, gridspec_kw={"height_ratios": [1, 1.35]}
    )

    ax1.plot(r.index, r.values, linewidth=0.9, label="Retornos diarios (%)")
    ax1.axhline(0, color="gray", linewidth=0.7, linestyle=":")
    ax1.set_ylabel("Retorno (%)")
    ax1.set_title(
        f"{symbol} — GARCH(1,1) Student-t | Persistencia (α+β): {persistencia:.3f} | ν: {nu:.2f}"
    )
    ax1.legend(loc="upper right")
    ax1.grid(True, alpha=0.3)

    ax2.plot(
        realized_vol.index,
        realized_vol.values,
        color="steelblue",
        linewidth=1.0,
        alpha=0.45,
        label="Vol. realizada (RMS 5d)",
    )
    ax2.plot(
        cond_vol.index,
        cond_vol.values,
        color="darkorange",
        linewidth=1.6,
        label="Vol. condicional GARCH(1,1)",
    )
    ax2.fill_between(cond_vol.index, 0, cond_vol.values, color="darkorange", alpha=0.18)
    ax2.plot(
        fc_idx,
        fc_vol,
        color="crimson",
        linewidth=2.0,
        marker="o",
        markersize=5,
        label=f"Pronóstico ({len(fc_vol)}d)",
    )
    ax2.set_ylabel("Volatilidad (%)")
    ax2.set_xlabel("Fecha")
    ax2.legend(loc="upper right")
    ax2.grid(True, alpha=0.3)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    return fig, out_path


def main():
    csv_path = "data/raw/BTC_USDT_1d.csv"
    out_path = Path("outputs/ts/btc_1d_garch_post.png")
    horizon = 5

    log_returns, returns_pct = load_btc_returns(csv_path)

    _, ar_fc = fit_ar(log_returns, p=2, steps=horizon)
    _, ma_fc = fit_ma(log_returns, q=2, steps=horizon)
    arma_res, arma_fc = fit_arma(log_returns, p=1, q=1, steps=horizon)

    _, arch_fc = fit_arch(returns_pct, p=1, horizon=horizon)
    garch_res, garch_fc = fit_garch(returns_pct, p=1, q=1, horizon=horizon)

    print("ARMA(1,1) AIC:", round(arma_res.aic, 2))
    print("Última volatilidad condicional (%):", round(float(garch_res.conditional_volatility.iloc[-1]), 4))
    next_vol_pct = np.sqrt(np.maximum(garch_fc.variance.iloc[-1].values, 0.0))
    print("Pronóstico volatilidad próximos pasos (%):", np.round(next_vol_pct, 4))

    _, saved_path = plot_garch_post(
        returns_pct=returns_pct,
        garch_res=garch_res,
        garch_fc=garch_fc,
        out_path=out_path,
        symbol="BTC/USDT (1d)",
        tail=365,
    )
    print(f"Gráfico guardado en: {saved_path}")
    plt.show()


if __name__ == "__main__":
    main()