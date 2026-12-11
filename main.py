from pathlib import Path
import pandas as pd

from src.KurtosisSwekness import graficar_kurtosis_skew, kurtosis_skew
from src.fetch_data import fetch_ohlcv_df, fetch_yahoo_df
from src.max_drawdown import graficar_max_drawdown, max_drawdown
from src.risk_metrics import graficar_sharpe_sortino, sharpe_sortino
from src.volatilidad import graficar_comparacion_volatilidad, volatilidad_movil


def procesar_activo(label: str, ohlcv: pd.DataFrame, output_dir: Path, periods: int) -> pd.Series:
    safe_name = label.replace("/", "_").replace(".", "_").replace("=", "_")
    output_path = output_dir / f"{safe_name}_1d.csv"
    ohlcv.to_csv(output_path)

    close_col = "close" if "close" in ohlcv.columns else "Close"
    prices = ohlcv[close_col].astype(float)
    ret = prices.pct_change().dropna()

    s, so = sharpe_sortino(ret, periods=periods)
    mdd, peak_dt, trough_dt, _ = max_drawdown(prices)
    sk, ku = kurtosis_skew(ret)
    ult_vol, roll_vol = volatilidad_movil(ret, window=90, periods=None)

    graficar_sharpe_sortino(ret, window=90, periods=periods, out_path=f"outputs/risk/{safe_name}_sharpe_sortino.png")
    graficar_max_drawdown(prices, out_path=f"outputs/risk/{safe_name}_max_drawdown.png", symbol=label, window=90)
    graficar_kurtosis_skew(ret, window=90, out_path=f"outputs/risk/{safe_name}_kurtosis_skew.png", symbol=label)

    print(f"Guardado en: {output_path} | Filas: {len(ohlcv)}")
    print(f"Sharpe: {s:.2f} | Sortino: {so:.2f}")
    print(f"Skewness: {sk:.2f} | Excess Kurtosis: {ku:.2f}")
    print(f"Volatilidad 90d última: {ult_vol * 100:.2f}%")
    print(f"Max Drawdown: {mdd * 100:.2f}% | Pico: {pd.Timestamp(peak_dt).date()} -> Valle: {pd.Timestamp(trough_dt).date()}")

    return roll_vol


def main() -> None:
    symbols = ["BTC/USDT"]
    yahoo_simbols = ["GC=F", "YPF"]
    output_dir = Path("data/raw")
    output_dir.mkdir(parents=True, exist_ok=True)

    vols_moviles: dict[str, pd.Series] = {}

    for sym in symbols:
        print(f"Descargando {sym}...")
        ohlcv = fetch_ohlcv_df(exchange_id="binance", symbol=sym, timeframe="1d")
        vols_moviles[sym] = procesar_activo(sym, ohlcv, output_dir=output_dir, periods=365)

    for sym in yahoo_simbols:
        print(f"Descargando {sym}...")
        ohlcv = fetch_yahoo_df(sym, start="2022-01-01")
        vols_moviles[sym] = procesar_activo(sym, ohlcv, output_dir=output_dir, periods=252)

    if len(vols_moviles) >= 2:
        df_vols = pd.DataFrame(vols_moviles).dropna().sort_index()
        graficar_comparacion_volatilidad({col: df_vols[col] for col in df_vols.columns}, window=90, out_path="outputs/risk/comparacion_volatilidad.png")


if __name__ == "__main__":
    main()