from pathlib import Path
import pandas as pd

from risk.KurtosisSwekness import graficar_kurtosis_skew, kurtosis_skew
from risk.fetch_data import fetch_ohlcv_df, fetch_yahoo_df
from risk.max_drawdown import graficar_max_drawdown, max_drawdown
from risk.returns_beta import autocorrelation_diagnostics, beta, log_returns, rolling_correlation, simple_returns, var_backtest
from risk.risk_metrics import graficar_sharpe_sortino, sharpe_sortino
from risk.var_cvar_metrics import graficar_var_cvar, var_cvar
from risk.volatilidad import graficar_comparacion_volatilidad, volatilidad_movil


def procesar_activo(label: str, ohlcv: pd.DataFrame, output_dir: Path, periods: int, suffix: str = "1d", benchmark_ret: pd.Series | None = None) -> tuple[pd.Series, pd.Series]:
    safe_name = label.replace("/", "_").replace(".", "_").replace("=", "_")
    output_path = output_dir / f"{safe_name}_{suffix}.csv"
    ohlcv.to_csv(output_path)

    close_col = "close" if "close" in ohlcv.columns else "Close"
    prices = ohlcv[close_col].astype(float)
    ret = simple_returns(prices)
    log_ret = log_returns(prices)

    s, so = sharpe_sortino(ret, periods=periods)
    mdd, peak_dt, trough_dt, _ = max_drawdown(prices)
    sk, ku = kurtosis_skew(ret)
    ult_vol, roll_vol = volatilidad_movil(ret, window=90, periods=None)
    var_95, cvar_95 = var_cvar(ret, alpha=0.05)
    bt_95 = var_backtest(ret, var_95, alpha=0.05)
    ac_diag = autocorrelation_diagnostics(log_ret, nlags=10)

    graficar_sharpe_sortino(ret, window=90, periods=periods, out_path=f"outputs/risk/{safe_name}_{suffix}_sharpe_sortino.png")
    graficar_max_drawdown(prices, out_path=f"outputs/risk/{safe_name}_{suffix}_max_drawdown.png", symbol=f"{label} ({suffix})", window=90)
    graficar_kurtosis_skew(ret, window=90, out_path=f"outputs/risk/{safe_name}_{suffix}_kurtosis_skew.png", symbol=f"{label} ({suffix})")
    graficar_var_cvar(ret, out_path=f"outputs/risk/{safe_name}_{suffix}_var_cvar.png", symbol=f"{label} ({suffix})", alpha=0.05)

    print(f"Guardado en: {output_path} | Filas: {len(ohlcv)}")
    print(f"Sharpe: {s:.2f} | Sortino: {so:.2f}")
    print(f"Skewness: {sk:.2f} | Excess Kurtosis: {ku:.2f}")
    print(f"VaR 95%: {var_95 * 100:.2f}% | CVaR 95%: {cvar_95 * 100:.2f}%")
    print(f"VaR Backtest 95%: {bt_95['exceptions']}/{bt_95['observations']} ({bt_95['observed_rate'] * 100:.2f}%) | Kupiec p-val: {bt_95['kupiec_pvalue']:.4f}")
    print(f"Ljung-Box Ret p-val: {ac_diag['ljungbox_returns_pvalue']:.4f} | Ljung-Box Ret^2 p-val: {ac_diag['ljungbox_squared_pvalue']:.4f}")
    print(f"Volatilidad 90d última: {ult_vol * 100:.2f}%")
    print(f"Max Drawdown: {mdd * 100:.2f}% | Pico: {pd.Timestamp(peak_dt).date()} -> Valle: {pd.Timestamp(trough_dt).date()}")

    if benchmark_ret is not None:
        b = beta(ret, benchmark_ret)
        r_corr = rolling_correlation(ret, benchmark_ret, window=30)
        last_corr = float(r_corr.iloc[-1]) if not r_corr.empty else float("nan")
        print(f"Beta vs benchmark: {b:.2f} | Rolling Corr 30d última: {last_corr:.2f}")

    return roll_vol, ret


def main() -> None:
    symbols = ["BTC/USDT"]
    yahoo_simbols = ["GC=F", "YPF"]
    output_dir = Path("data/raw")
    output_dir.mkdir(parents=True, exist_ok=True)
    Path("outputs/risk").mkdir(parents=True, exist_ok=True)

    vols_moviles: dict[str, pd.Series] = {}
    retornos: dict[str, pd.Series] = {}

    for sym in symbols:
        print(f"Descargando {sym} (15m desde octubre)...")
        ohlcv = fetch_ohlcv_df(exchange_id="binance", symbol=sym, timeframe="15m", since_iso="2026-01-01T00:00:00Z")
        vol_s, ret_s = procesar_activo(sym, ohlcv, output_dir=output_dir, periods=365 * 96, suffix="15m")
        vols_moviles[sym] = vol_s
        retornos[sym] = ret_s

    bench_ohlcv = fetch_yahoo_df("SPY", start="2022-01-01")
    bench_close_col = "close" if "close" in bench_ohlcv.columns else "Close"
    bench_ret = simple_returns(bench_ohlcv[bench_close_col].astype(float))

    """for sym in yahoo_simbols:
        print(f"Descargando {sym} (1d)...")
        ohlcv = fetch_yahoo_df(sym, start="2022-01-01")
        vol_s, ret_s = procesar_activo(sym, ohlcv, output_dir=output_dir, periods=252, suffix="1d", benchmark_ret=bench_ret)
        vols_moviles[sym] = vol_s
        retornos[sym] = ret_s"""

    if len(vols_moviles) >= 2:
        df_vols = pd.DataFrame(vols_moviles).dropna().sort_index()
        if not df_vols.empty:
            graficar_comparacion_volatilidad({col: df_vols[col] for col in df_vols.columns}, window=90, out_path="outputs/risk/comparacion_volatilidad.png")

    if "GC=F" in retornos and "YPF" in retornos:
        corr_gc_ypf = rolling_correlation(retornos["GC=F"], retornos["YPF"], window=30)
        if not corr_gc_ypf.empty:
            print(f"Rolling Corr 30d GC=F vs YPF última: {corr_gc_ypf.iloc[-1]:.2f}")


if __name__ == "__main__":
    main()