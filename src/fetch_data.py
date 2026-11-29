from pathlib import Path
import time
import ccxt
import pandas as pd


def fetch_ohlcv_df(
    exchange_id: str,
    symbol: str,
    timeframe: str = "1d",
    since_iso: str = "2022-01-01T00:00:00Z",
) -> pd.DataFrame:
    exchange_class = getattr(ccxt, exchange_id)
    exchange = exchange_class({"enableRateLimit": True})
    exchange.load_markets()

    since_ms = exchange.parse8601(since_iso)
    all_ohlcv = []

    while True:
        candles = exchange.fetch_ohlcv(symbol, timeframe=timeframe, since=since_ms, limit=1000)
        if not candles:
            break

        all_ohlcv.extend(candles)
        last_ts = candles[-1][0]
        next_ts = last_ts + exchange.parse_timeframe(timeframe) * 1000

        if next_ts <= since_ms:
            break
        since_ms = next_ts

        if len(candles) < 1000:
            break

        time.sleep(exchange.rateLimit / 1000)

    df = pd.DataFrame(
        all_ohlcv, columns=["timestamp", "open", "high", "low", "close", "volume"]
    )
    df["date"] = (
        pd.to_datetime(df["timestamp"], unit="ms", utc=True)
        .dt.tz_localize(None)
        .dt.normalize()
    )
    df = df.drop_duplicates(subset=["date"]).sort_values("date").set_index("date")

    return df[["open", "high", "low", "close", "volume"]]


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

        print("\nGuardado en:", output_path)
        print("Rango de fechas:", ohlcv.index.min().date(), "->", ohlcv.index.max().date())
        print("Filas totales:", len(ohlcv))
        print("\nValores nulos por columna:")
        print(ohlcv.isna().sum())
        print("\nÚltimas 5 filas:")
        print(ohlcv.tail())


if __name__ == "__main__":
    main()