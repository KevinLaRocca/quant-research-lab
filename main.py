from pathlib import Path
import pandas as pd

from src.max_drawdown import graficar_max_drawdown, max_drawdown
from src.fetch_data import fetch_ohlcv_df
from src.risk_metrics import graficar_sharpe_sortino, sharpe_sortino


def main() -> None:
    symbols = ["BTC/USDT"]
    output_dir = Path("data/raw")
    output_dir.mkdir(parents=True, exist_ok=True)

    for sym in symbols:
        print(f"Descargando {sym}...")
        ohlcv = fetch_ohlcv_df(exchange_id="binance", symbol=sym, timeframe="1d")

        safe_name = sym.replace("/", "_")
        output_path = output_dir / f"{safe_name}_1d.csv"
        ohlcv.to_csv(output_path)

        close_col = "close" if "close" in ohlcv.columns else "Close"
        prices = ohlcv[close_col]
        ret = prices.pct_change()
        s, so = sharpe_sortino(ret, periods=365)
        mdd, peak_dt, trough_dt, _ = max_drawdown(prices)

        graficar_sharpe_sortino(
            ret,
            window=90,
            periods=365,
            out_path=f"outputs/risk/{safe_name}_sharpe_sortino.png",
        )
        graficar_max_drawdown(
            prices,
            out_path=f"outputs/risk/{safe_name}_max_drawdown.png",
            symbol=sym,
            window=90,
        )

        print(f"Guardado en: {output_path} | Filas: {len(ohlcv)}")
        print(f"Sharpe: {s:.2f} | Sortino: {so:.2f}")
        print(
            f"Max Drawdown: {mdd * 100:.2f}% | "
            f"Pico: {pd.Timestamp(peak_dt).date()} -> Valle: {pd.Timestamp(trough_dt).date()}"
        )


if __name__ == "__main__":
    main()