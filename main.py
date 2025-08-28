import pandas as pd
import matplotlib.pyplot as plt
import os
from glob import glob

from tqdm import tqdm

from utils.shared_utils import detect_price_swings, preprocess_data

MAKER_FEE = 0.0015  # 0.15%
TAKER_FEE = 0.0025  # 0.25%


def simulate_global_profit_taking(
        data_by_symbol,
        allocation_pct: float = 0.05,
        take_profit_pct: float = 0.05,
        initial_balance: float = 10000,
        max_asset_allocation_pct: float = 0.15,
):
    all_timestamps = sorted(set(ts for df in data_by_symbol.values() for ts in df['timestamp']))
    cash_balance = initial_balance
    positions = []  # list of dicts: {id, symbol, entry_price, amount, buy_timestamp}
    trade_log = []
    detailed_trades = []
    equity_curve = []
    trade_counter = 0

    for timestamp in tqdm(all_timestamps, desc="Simulating strategy"):

        # Entry decisions
        for symbol, df in data_by_symbol.items():
            row = df[df['timestamp'] == timestamp]
            if row.empty:
                continue
            row = row.iloc[0]
            price = row['close']
            ema_9 = row['ema_9']
            ema_21 = row['ema_21']

            existing_value = sum(
                p['amount'] * price for p in positions if p['symbol'] == symbol
            )
            allocation = cash_balance * allocation_pct
            projected_total = existing_value + allocation
            max_allowed = initial_balance * max_asset_allocation_pct

            if ema_9 > ema_21 and allocation > 0 and projected_total <= max_allowed:
                amount = (allocation * (1 - MAKER_FEE)) / price
                trade_id = f"{symbol}_{trade_counter}"
                trade_counter += 1
                positions.append({
                    'id': trade_id,
                    'symbol': symbol,
                    'entry_price': price,
                    'amount': amount,
                    'buy_timestamp': timestamp
                })
                cash_balance -= allocation
                trade_log.append({
                    'timestamp': timestamp,
                    'symbol': symbol,
                    'action': 'BUY',
                    'price': price,
                    'amount': amount,
                    'balance': cash_balance
                })
                detailed_trades.append({
                    'id': trade_id,
                    'symbol': symbol,
                    'buy_timestamp': timestamp,
                    'buy_price': price,
                    'amount': amount,
                    'sell_timestamp': None,
                    'sell_price': None,
                    'realized_profit': None,
                    'initial_value': price * amount
                })

        # Exit decisions
        new_positions = []
        for pos in positions:
            symbol = pos['symbol']
            df = data_by_symbol[symbol]
            row = df[df['timestamp'] == timestamp]
            if row.empty:
                new_positions.append(pos)
                continue
            row = row.iloc[0]
            price = row['close']
            target_price = pos['entry_price'] * (1 + take_profit_pct)
            if price >= target_price:
                proceeds = price * pos['amount'] * (1 - TAKER_FEE)
                cash_balance += proceeds
                trade_log.append({
                    'timestamp': timestamp,
                    'symbol': symbol,
                    'action': 'SELL',
                    'price': price,
                    'amount': pos['amount'],
                    'balance': cash_balance
                })
                for t in detailed_trades:
                    if t['id'] == pos['id']:
                        t['sell_timestamp'] = timestamp
                        t['sell_price'] = price
                        t['realized_profit'] = (price - t['buy_price']) * t['amount'] * (1 - TAKER_FEE)
                        break
            else:
                new_positions.append(pos)
        positions = new_positions

        total_equity = cash_balance
        for pos in positions:
            symbol = pos['symbol']
            df = data_by_symbol[symbol]
            row = df[df['timestamp'] == timestamp]
            if not row.empty:
                price = row.iloc[0]['close']
                total_equity += price * pos['amount']
        equity_curve.append({'timestamp': timestamp, 'equity': total_equity})

    return pd.DataFrame(trade_log), pd.DataFrame(equity_curve), pd.DataFrame(detailed_trades)


def plot_equity_curve(equity_df: pd.DataFrame, title: str):
    plt.figure(figsize=(14, 6))
    plt.plot(equity_df['timestamp'], equity_df['equity'], label='Equity')
    plt.xlabel("Time")
    plt.ylabel("Portfolio Value")
    plt.title(title)
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig("output/global_portfolio_equity_curve.png")
    plt.close()


def plot_asset_trades(detailed_df: pd.DataFrame):
    os.makedirs("output/asset_trades", exist_ok=True)
    closed_trades = detailed_df.dropna(subset=['sell_timestamp'])
    for symbol, group in closed_trades.groupby('symbol'):
        safe_symbol = str(symbol).replace('/', '_').replace(' ', '_')
        plt.figure(figsize=(10, 4))
        plt.plot(pd.concat([
            group[['buy_timestamp', 'buy_price']].rename(columns={'buy_timestamp': 'timestamp', 'buy_price': 'price'}),
            group[['sell_timestamp', 'sell_price']].rename(
                columns={'sell_timestamp': 'timestamp', 'sell_price': 'price'})
        ]).sort_values('timestamp').drop_duplicates('timestamp')
                 .set_index('timestamp')['price'], linestyle='-', color='black', alpha=0.3)
        plt.scatter(group['buy_timestamp'], group['buy_price'], marker='^', color='green', label='Buy')
        plt.scatter(group['sell_timestamp'], group['sell_price'], marker='v', color='red', label='Sell')
        for _, row in group.iterrows():
            plt.plot([row['buy_timestamp'], row['sell_timestamp']], [row['buy_price'], row['sell_price']],
                     linestyle=':', color='gray', linewidth=1)
        plt.title(f"Trades for {symbol}")
        plt.xlabel("Time")
        plt.ylabel("Price")
        plt.legend()
        plt.tight_layout()
        plt.savefig(f"output/asset_trades/{safe_symbol}_trades.png")
        plt.close()


def print_summary_stats(detailed_df: pd.DataFrame):
    closed_trades = detailed_df.dropna(subset=['sell_timestamp'])

    if closed_trades.empty:
        print("No closed trades found.")
        return

    total_trades = len(detailed_df)
    closed_count = len(closed_trades)
    avg_profit = closed_trades['realized_profit'].mean() if closed_count else 0
    losing_trades = closed_trades[closed_trades['realized_profit'] <= 0]
    avg_duration = (closed_trades['sell_timestamp'] - closed_trades['buy_timestamp']).mean()
    best_asset = closed_trades.groupby('symbol')['realized_profit'].sum().idxmax()
    best_profit = closed_trades.groupby('symbol')['realized_profit'].sum().max()
    worst_asset = closed_trades.groupby('symbol')['realized_profit'].sum().idxmin()
    worst_profit = closed_trades.groupby('symbol')['realized_profit'].sum().min()

    avg_initial_value_per_symbol = closed_trades.groupby('symbol')['initial_value'].mean()

    print("\n--- Strategy Summary ---")
    print(f"Total trades: {total_trades}")
    print(f"Closed trades: {closed_count}")
    print(f"Avg profit per closed trade: ${avg_profit:.2f}")
    print(f"Losing trades: {len(losing_trades)}")
    print(f"Avg holding duration: {avg_duration}")
    print(f"Best performing asset: {best_asset} with ${best_profit:.2f} profit")
    print(f"Worst performing asset: {worst_asset} with ${worst_profit:.2f} loss")
    print("\nAverage buy value per trade (amount * price):")
    print(avg_initial_value_per_symbol.round(2))


def plot_price_swings(symbol: str, df: pd.DataFrame, swings: pd.DataFrame):
    """
    Plot price chart with swing highs/lows and confirmed entry markers.
    """
    os.makedirs("output/swings", exist_ok=True)
    safe_symbol = symbol.replace("/", "_").replace(" ", "_")

    plt.figure(figsize=(14, 6))
    plt.plot(df['timestamp'], df['close'], label='Close Price', alpha=0.5)

    # Swing highs/lows
    plt.scatter(
        swings.loc[swings['swing_high'].fillna(False), 'timestamp'],
        swings.loc[swings['swing_high'].fillna(False), 'close'],
        color='red', marker='^', label='Swing High'
    )
    plt.scatter(
        swings.loc[swings['swing_low'].fillna(False), 'timestamp'],
        swings.loc[swings['swing_low'].fillna(False), 'close'],
        color='green', marker='v', label='Swing Low'
    )

    # Confirmed entry markers after swing low
    confirmed = swings.dropna(subset=['confirmed_entry_time'])
    plt.scatter(
        confirmed['confirmed_entry_time'],
        confirmed['confirmed_entry_price'],
        color='blue', marker='x', label='Tradable after Swing Low'
    )

    plt.title(f"{symbol} Price Swings (with Entry Confirmation)")
    plt.xlabel("Timestamp")
    plt.ylabel("Price")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(f"output/swings/{safe_symbol}_price_swings.png")
    plt.close()


def main(initial_balance: float = 10_000):
    start_date = pd.to_datetime("2024-04-01", utc=True)
    end_date = pd.to_datetime("2024-12-01", utc=True)

    symbols_stocks = []
    symbols_crypto = ["BTC/USD"]
    symbols = symbols_stocks + symbols_crypto

    data_by_symbol = preprocess_data("data", symbols)

    # Filter each DataFrame by start and end date
    for symbol in data_by_symbol:
        df = data_by_symbol[symbol]
        data_by_symbol[symbol] = df[(df['timestamp'] >= start_date) & (df['timestamp'] <= end_date)]

    # Detect and plot price swings
    for symbol, df in data_by_symbol.items():
        if df.empty:
            continue
        swings = detect_price_swings(df, lookback=3)
        plot_price_swings(symbol, df, swings)

    # return

    trade_log, equity_df, detailed_trades = simulate_global_profit_taking(
        data_by_symbol,
        allocation_pct=0.05,
        take_profit_pct=0.10,
        initial_balance=initial_balance,
        max_asset_allocation_pct=1,  # 5% of initial balance per asset
    )

    os.makedirs("output", exist_ok=True)
    trade_log.to_csv("output/global_trade_log.csv", index=False)
    equity_df.to_csv("output/global_equity_curve.csv", index=False)
    detailed_trades.to_csv("output/detailed_trades.csv", index=False)

    plot_equity_curve(equity_df, "Global Profit-Taking Strategy")
    plot_asset_trades(detailed_trades)

    final_balance = equity_df['equity'].iloc[-1] if not equity_df.empty else initial_balance
    roi = final_balance / initial_balance * 100 - 100

    print_summary_stats(detailed_trades)

    print(f"Start balance: ${initial_balance:.2f}")
    print(f"Final balance: ${final_balance:.2f}")
    print(f"ROI: {roi:.2f}%")


if __name__ == "__main__":
    main()
