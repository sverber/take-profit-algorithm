import os

import pandas as pd


def preprocess_data(directory: str, symbols: list[str]) -> dict:
    data_by_symbol = {}
    search_dirs = [f"{directory}/stocks", f"{directory}/crypto"]

    for symbol in symbols:
        filepath = None
        for directory in search_dirs:
            possible_path = os.path.join(directory, f"{symbol.lower().replace('/', '')}_ohlc_1h.csv")
            if os.path.exists(possible_path):
                filepath = possible_path
                break

        if filepath is None:
            print(f"❌ File not found for {symbol}")
            continue

        df = pd.read_csv(filepath, parse_dates=["timestamp"])
        df = df.sort_values("timestamp")
        df["ema_9"] = df["close"].ewm(span=9, adjust=False).mean()
        df["ema_21"] = df["close"].ewm(span=21, adjust=False).mean()
        data_by_symbol[symbol] = df[["timestamp", "close", "ema_9", "ema_21"]]

    return data_by_symbol


def detect_price_swings(df: pd.DataFrame, lookback: int = 3) -> pd.DataFrame:
    """
    Return a new DataFrame with only confirmed swing highs and lows.
    Each row has timestamp, type, and the confirmed entry info.
    """
    close = df['close']

    # Detect local highs/lows
    highs = close.rolling(window=2 * lookback + 1, center=True).apply(
        lambda x: x[lookback] == max(x), raw=True
    ).fillna(False).astype(bool)

    lows = close.rolling(window=2 * lookback + 1, center=True).apply(
        lambda x: x[lookback] == min(x), raw=True
    ).fillna(False).astype(bool)

    swing_rows = []

    for i in range(lookback, len(df) - lookback):
        if lows.iloc[i]:
            confirm_i = i + lookback
            swing_rows.append({
                "swing_type": "low",
                "swing_time": df.iloc[i]["timestamp"],
                "swing_price": df.iloc[i]["close"],
                "confirmed_entry_time": df.iloc[confirm_i]["timestamp"],
                "confirmed_entry_price": df.iloc[confirm_i]["close"]
            })
        elif highs.iloc[i]:
            confirm_i = i + lookback
            swing_rows.append({
                "swing_type": "high",
                "swing_time": df.iloc[i]["timestamp"],
                "swing_price": df.iloc[i]["close"],
                "confirmed_entry_time": df.iloc[confirm_i]["timestamp"],
                "confirmed_entry_price": df.iloc[confirm_i]["close"]
            })

    return pd.DataFrame(swing_rows)
