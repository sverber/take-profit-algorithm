# fetch_ohlc_stock.py

import os
import pandas as pd
from datetime import datetime
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame
from dotenv import load_dotenv

load_dotenv()

# Set your Alpaca API credentials
ALPACA_API_KEY = os.getenv("ALPACA_API_KEY")
ALPACA_SECRET_KEY = os.getenv("ALPACA_SECRET_KEY")

client = StockHistoricalDataClient(api_key=ALPACA_API_KEY, secret_key=ALPACA_SECRET_KEY)


def fetch_stock_ohlcv(symbol: str, start: str, end: str, timeframe: TimeFrame = TimeFrame.Hour) -> pd.DataFrame:
    request = StockBarsRequest(
        symbol_or_symbols=symbol,
        start=pd.to_datetime(start),
        end=pd.to_datetime(end),
        timeframe=timeframe
    )
    bars = client.get_stock_bars(request).df

    if bars.empty:
        print(f"❌ No data for {symbol}")
        return None

    df = bars[bars.index.get_level_values("symbol") == symbol].copy().reset_index()
    df.rename(columns={
        "timestamp": "timestamp",
        "close": "close",
        "high": "high",
        "low": "low",
        "open": "open",
        "volume": "volume"
    }, inplace=True)
    df = df[["timestamp", "close", "high", "low", "open", "volume"]]
    df["timestamp"] = pd.to_datetime(df["timestamp"])

    return df


def save_stock_data(symbols, start_date: str, end_date: str, out_dir="data/stocks"):
    os.makedirs(out_dir, exist_ok=True)
    for symbol in symbols:
        df = fetch_stock_ohlcv(symbol, start=start_date, end=end_date)
        if df is not None:
            filename = f"{symbol.lower()}_ohlc_1h.csv"
            df.to_csv(os.path.join(out_dir, filename), index=False)
            print(f"✅ Saved {symbol} to {filename}")


if __name__ == "__main__":
    symbols = ["AAPL", "MSFT", "GOOGL", "TSLA", "AMZN"]
    save_stock_data(symbols, start_date="2022-01-01", end_date="2024-12-31")
