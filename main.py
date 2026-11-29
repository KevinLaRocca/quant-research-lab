from pathlib import Path
import pandas as pd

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
        ret = ohlcv[close_col].pct_change()
        s, so = sharpe_sortino(ret, periods=365)

        graficar_sharpe_sortino(
            ret,
            window=90,
            periods=365,
            out_path=f"outputs/risk/{safe_name}_sharpe_sortino.png",
        )

        print(f"Guardado en: {output_path} | Filas: {len(ohlcv)}")
        print(f"Sharpe: {s:.2f} | Sortino: {so:.2f}")


if __name__ == "__main__":
    main()