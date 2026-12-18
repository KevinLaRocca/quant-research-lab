import numpy as np
import pandas as pd

np.set_printoptions(suppress=True, precision=6)

from ts_models.arma_models import fit_ar, fit_arma, fit_ma
from ts_models.garch_models import fit_arch, fit_garch


def load_btc_returns(csv_path: str):
    df = pd.read_csv(csv_path)
    date_col = "Date" if "Date" in df.columns else "datetime"
    close_col = "Close" if "Close" in df.columns else "close"

    df[date_col] = pd.to_datetime(df[date_col])
    df = df.sort_values(date_col).set_index(date_col)

    log_returns = np.log(df[close_col] / df[close_col].shift(1)).dropna()
    returns_pct = (100.0 * df[close_col].pct_change()).dropna()
    return log_returns, returns_pct


def main():
    csv_path = "data/raw/BTC_USDT_15m.csv"
    log_returns, returns_pct = load_btc_returns(csv_path)

    _, ar_fc = fit_ar(log_returns, p=2, steps=5)
    _, ma_fc = fit_ma(log_returns, q=2, steps=5)
    arma_res, arma_fc = fit_arma(log_returns, p=1, q=1, steps=5)

    _, arch_fc = fit_arch(returns_pct, p=1, horizon=5)
    garch_res, garch_fc = fit_garch(returns_pct, p=1, q=1, horizon=5)

    print("ARMA(1,1) AIC:", round(arma_res.aic, 2))
    print("Pronóstico ARMA(1,1) (log-retornos):", ar_fc.values)

    cond_vol = garch_res.conditional_volatility
    next_vol_pct = np.sqrt(garch_fc.variance.iloc[-1].values)
    print("Última volatilidad condicional (%):", round(cond_vol.iloc[-1], 4))
    print("Pronóstico volatilidad próximos pasos (%):", np.round(next_vol_pct, 4))


if __name__ == "__main__":
    main()