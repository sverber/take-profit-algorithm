import pandas as pd
import matplotlib.pyplot as plt
import os

from utils.shared_utils import preprocess_data, detect_price_swings


def calculate_recent_swing_metrics(lows: pd.DataFrame, cutoff_time: pd.Timestamp) -> dict:
    recent = lows[lows['confirmed_entry_time'] >= cutoff_time]

    if len(recent) < 2:
        return {
            "avg_price_distance": None,
            "avg_seconds_between": None,
            "last_swing_time": None,
            "last_swing_price": None
        }

    ticks_between = recent['confirmed_entry_time'].diff().dt.total_seconds().dropna()
    price_diffs = recent['confirmed_entry_price'].diff().dropna().abs()

    return {
        "avg_price_distance": price_diffs.mean(),
        "avg_seconds_between": ticks_between.mean(),
        "last_swing_time": recent['confirmed_entry_time'].iloc[-1],
        "last_swing_price": recent['confirmed_entry_price'].iloc[-1]
    }


def plot_prediction_trajectory(symbol: str, df: pd.DataFrame, swing_preds: pd.DataFrame):
    os.makedirs("output/forecasted_swings", exist_ok=True)
    safe_symbol = symbol.replace("/", "_")

    plt.figure(figsize=(14, 6))
    plt.plot(df['timestamp'], df['close'], label="Close Price", alpha=0.6)

    plt.plot(swing_preds['prediction_time'], swing_preds['prediction_price'],
             label="Predicted Swing Lows", color='orange', linestyle='--', marker='o', markersize=4)

    plt.title(f"{symbol} | Rolling Swing Low Predictions")
    plt.xlabel("Time")
    plt.ylabel("Price")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(f"output/forecasted_swings/{safe_symbol}_rolling_predictions.png")
    plt.close()


def main():
    symbols = ["BTC/USD"]
    data_by_symbol = preprocess_data("data", symbols)

    for symbol, df in data_by_symbol.items():
        df = df.sort_values("timestamp").reset_index(drop=True)

        # Limit range for performance / clarity
        df = df[(df['timestamp'] >= pd.to_datetime("2024-04-01", utc=True)) &
                (df['timestamp'] <= pd.to_datetime("2024-06-01", utc=True))]

        swings = detect_price_swings(df, lookback=5)
        lows = swings[swings["swing_type"] == "low"].dropna(subset=['confirmed_entry_time'])

        predictions = []

        # Rolling prediction window of 21 days
        window_days = 21
        window_duration = pd.Timedelta(days=window_days)

        for i in range(len(df)):
            row = df.iloc[i]
            current_time = row['timestamp']
            cutoff_time = current_time - window_duration
            metrics = calculate_recent_swing_metrics(lows, cutoff_time)
            print(f"Processing {symbol} at {current_time} - Metrics: {metrics}")
            if all([
                metrics['avg_seconds_between'],
                metrics['avg_price_distance'],
                metrics['last_swing_time'],
                metrics['last_swing_price']
            ]):
                predicted_time = metrics['last_swing_time'] + pd.to_timedelta(metrics['avg_seconds_between'], unit='s')
                predicted_price = metrics['last_swing_price'] - metrics['avg_price_distance']

                if predicted_time > current_time:
                    predictions.append({
                        "prediction_time": predicted_time,
                        "prediction_price": predicted_price
                    })

        swing_preds = pd.DataFrame(predictions)
        print(swing_preds)

        plot_prediction_trajectory(symbol, df, swing_preds)


if __name__ == "__main__":
    main()
