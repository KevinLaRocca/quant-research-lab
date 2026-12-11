from pathlib import Path
import time
import ccxt
import pandas as pd
import yfinance as yf


def fetch_ohlcv_df(exchange_id: str, symbol: str, timeframe: str = "1d", since_iso: str = "2022-01-01T00:00:00Z") -> pd.DataFrame:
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

    df = pd.DataFrame(all_ohlcv, columns=["timestamp", "open", "high", "low", "close", "volume"])
    df["date"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True).dt.tz_localize(None).dt.normalize()
    df = df.drop_duplicates(subset=["date"]).sort_values("date").set_index("date")

    return df[["open", "high", "low", "close", "volume"]]


def fetch_yahoo_df(ticker: str, start: str = "2022-01-01", end: str | None = None) -> pd.DataFrame:
    raw = yf.download(ticker, start=start, end=end, interval="1d", auto_adjust=False, progress=False)
    if raw.empty:
        return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])

    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)

    df = raw.rename(columns={"Open": "open", "High": "high", "Low": "low", "Close": "close", "Volume": "volume"})
    df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
    df = df.drop_duplicates().sort_index()

    return df[["open", "high", "low", "close", "volume"]]


def guardar_resumen(sym: str, df: pd.DataFrame, output_dir: Path) -> None:
    safe_name = sym.replace("/", "_").replace(".", "_")
    output_path = output_dir / f"{safe_name}_1d.csv"
    df.to_csv(output_path)

    print("\nGuardado en:", output_path)
    print("Rango de fechas:", df.index.min().date(), "->", df.index.max().date())
    print("Filas totales:", len(df))
    print("\nValores nulos por columna:")
    print(df.isna().sum())
    print("\nÚltimas 5 filas:")
    print(df.tail())


def main() -> None:
    binance_symbols = ["BTC/USDT"]
    yahoo_symbols = ["YPF"]
    output_dir = Path("data/raw")
    output_dir.mkdir(parents=True, exist_ok=True)

    for sym in binance_symbols:
        print(f"Descargando Binance {sym}...")
        ohlcv = fetch_ohlcv_df(exchange_id="binance", symbol=sym, timeframe="1d")
        guardar_resumen(sym, ohlcv, output_dir)

    for sym in yahoo_symbols:
        print(f"Descargando Yahoo {sym}...")
        ohlcv = fetch_yahoo_df(sym, start="2022-01-01")
        guardar_resumen(sym, ohlcv, output_dir)


if __name__ == "__main__":
    main()