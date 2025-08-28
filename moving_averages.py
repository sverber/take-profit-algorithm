# ==== Smooth Envelope Trendlines + MA Cross Entries/Exits & PnL ====
# Requirements:
#   pip install mplfinance scipy pandas matplotlib
#
# CSV columns:
#   timestamp,close,high,low,open,volume

import pandas as pd
import numpy as np
from scipy.signal import argrelextrema
from scipy.interpolate import make_interp_spline
import matplotlib
import matplotlib.pyplot as plt
import mplfinance as mpf

# Use TkAgg backend (per your setup)
matplotlib.use("TkAgg")

# ===================== Config =====================
CSV_PATH = "data/crypto/btcusd_ohlc_1h.csv"

# How many candles to show on the chart (from the end of the dataset)
# Set to None to show all
LAST_N = None

# Envelopes (in candles)
SCALES = {
    # "short": 50,
    # "medium": 200,
    "long": 500
}

# Moving averages (short, long) – required for signals
MAV_WINDOWS = [50, 200]   # e.g., [50, 200]

# Swing sensitivity (neighbors on each side)
SWING_ORDER = 5
ADAPTIVE_SWING_ORDER = True

# Spline degree: 1=linear, 2=quadratic, 3=cubic (use 2 for stability)
SPLINE_K = 2
# ===================================================


def load_data(csv_path: str) -> pd.DataFrame:
    """Load CSV and return OHLCV with datetime index named 'timestamp'."""
    df = pd.read_csv(
        csv_path,
        parse_dates=["timestamp"],
        index_col="timestamp"
    )
    # Rename to what mplfinance expects
    df = df.rename(columns={
        "open": "Open",
        "high": "High",
        "low":  "Low",
        "close":"Close",
        "volume":"Volume"
    })
    return df[["Open", "High", "Low", "Close", "Volume"]]


def slice_last(df: pd.DataFrame, n: int | None) -> pd.DataFrame:
    if n is None or n >= len(df):
        return df.copy()
    return df.tail(n).copy()


def find_swings(series: pd.Series, order: int):
    """Return indices (positions) of swing highs and swing lows."""
    vals = series.values
    highs = argrelextrema(vals, np.greater, order=order)[0].tolist()
    lows  = argrelextrema(vals, np.less,    order=order)[0].tolist()
    return highs, lows


def find_swings_with_adaptive(high_series: pd.Series, low_series: pd.Series, order: int):
    """Try the requested order; if too few swings, relax the order down to 1."""
    highs, lows = find_swings(high_series, order)
    _, lows = (highs, find_swings(low_series, order)[1])

    if ADAPTIVE_SWING_ORDER and len(highs) < 2:
        for o in range(order - 1, 0, -1):
            h, _ = find_swings(high_series, o)
            if len(h) >= 2:
                highs = h
                break

    if ADAPTIVE_SWING_ORDER and len(lows) < 2:
        for o in range(order - 1, 0, -1):
            _, l = find_swings(low_series, o)
            if len(l) >= 2:
                lows = l
                break

    return highs, lows


def build_smooth_envelope(df: pd.DataFrame, window: int, side: str):
    """
    Smooth envelope over the last `window` candles:
      - 'resistance' : smooth curve through swing HIGHS
      - 'support'    : smooth curve through swing LOWS

    Returns y_plot (np.array len(df)) with NaN outside the window.
    """
    if window < 10 or window > len(df):
        return None

    sub = df.tail(window)
    sub_start = len(df) - window
    x_eval = np.arange(sub_start, len(df), dtype=float)

    highs, lows = find_swings_with_adaptive(sub["High"], sub["Low"], SWING_ORDER)

    if side == "resistance":
        if len(highs) < 2:
            return None
        x_sw = sub_start + np.array(highs, dtype=int)
        y_sw = df["High"].iloc[x_sw].values
    elif side == "support":
        if len(lows) < 2:
            return None
        x_sw = sub_start + np.array(lows, dtype=int)
        y_sw = df["Low"].iloc[x_sw].values
    else:
        raise ValueError("side must be 'support' or 'resistance'")

    x_sw_unique, uniq_idx = np.unique(x_sw, return_index=True)
    y_sw_unique = y_sw[uniq_idx]
    if len(x_sw_unique) < 2:
        return None

    try:
        k = min(SPLINE_K, len(x_sw_unique) - 1)
        spline = make_interp_spline(x_sw_unique.astype(float), y_sw_unique.astype(float), k=k)
        y_smooth = spline(x_eval)
    except Exception:
        y_smooth = np.interp(x_eval, x_sw_unique.astype(float), y_sw_unique.astype(float))

    y_plot = np.full(len(df), np.nan, dtype=float)
    y_plot[sub_start:] = y_smooth
    return y_plot


def make_addplots_for_scales(df: pd.DataFrame, scales: dict):
    """For each scale, produce smooth support and resistance envelopes."""
    addplots = []
    width_map = {"short": 1.8, "medium": 1.4, "long": 1.1}
    color_support = "tab:green"
    color_resist  = "tab:red"

    for scale_name, window in scales.items():
        y_sup = build_smooth_envelope(df, window, side="support")
        if y_sup is not None:
            addplots.append(
                mpf.make_addplot(
                    y_sup, color=color_support, width=width_map.get(scale_name, 1.2)
                )
            )

        y_res = build_smooth_envelope(df, window, side="resistance")
        if y_res is not None:
            addplots.append(
                mpf.make_addplot(
                    y_res, color=color_resist, width=width_map.get(scale_name, 1.2)
                )
            )
    return addplots


def compute_ma_cross_signals(df: pd.DataFrame, short_win: int, long_win: int):
    """
    Compute short/long SMAs on Close and identify crossovers.
    Returns:
      sma_s, sma_l (Series),
      entry_exec_idx (np.ndarray of execution indices),
      exit_exec_idx  (np.ndarray of execution indices)
    """
    if short_win >= long_win:
        raise ValueError("MAV_WINDOWS must be [short, long] with short < long")

    sma_s = df["Close"].rolling(short_win).mean()
    sma_l = df["Close"].rolling(long_win).mean()

    cross_up = (sma_s > sma_l) & (sma_s.shift(1) <= sma_l.shift(1))
    cross_dn = (sma_s < sma_l) & (sma_s.shift(1) >= sma_l.shift(1))

    # Execute on NEXT bar open → shift indices by +1 and drop if out of range
    entry_idx = np.where(cross_up.values)[0] + 1
    exit_idx  = np.where(cross_dn.values)[0] + 1

    max_i = len(df) - 1
    entry_exec_idx = entry_idx[entry_idx <= max_i]
    exit_exec_idx  = exit_idx[exit_idx <= max_i]

    return sma_s, sma_l, entry_exec_idx, exit_exec_idx


def pair_trades(entry_exec_idx: np.ndarray, exit_exec_idx: np.ndarray, last_idx: int):
    """
    Pair each entry with the next exit after it.
    If a final entry lacks an exit, close it at the last index (treated as Close).
    Returns list of (entry_i, exit_i, is_forced_close).
    """
    trades = []
    i, j = 0, 0
    # Skip exits that occur before the first entry
    while j < len(exit_exec_idx) and (len(entry_exec_idx) == 0 or exit_exec_idx[j] <= entry_exec_idx[0]):
        j += 1

    while i < len(entry_exec_idx) and j < len(exit_exec_idx):
        e = entry_exec_idx[i]
        x = exit_exec_idx[j]
        if x > e:
            trades.append((e, x, False))
            i += 1
            j += 1
        else:
            j += 1

    # If there is an unmatched entry, force-close at last index
    if i < len(entry_exec_idx):
        e = entry_exec_idx[i]
        if e < last_idx:  # only if there's at least one bar after entry
            trades.append((e, last_idx, True))

    return trades


def compute_trade_stats(df: pd.DataFrame, trades: list[tuple[int, int, bool]]):
    """
    Compute per-trade returns based on entry at Open[entry] and exit at:
      - Open[exit] for normal exits
      - Close[last] for forced final close
    Returns dict with summary + per-trade DataFrame.
    """
    results = []
    for e, x, forced in trades:
        entry_time = df.index[e]
        entry_price = float(df["Open"].iloc[e])

        if forced:
            exit_time = df.index[x]
            exit_price = float(df["Close"].iloc[x])
        else:
            exit_time = df.index[x]
            exit_price = float(df["Open"].iloc[x])

        ret = (exit_price - entry_price) / entry_price
        results.append({
            "entry_time": entry_time,
            "exit_time": exit_time,
            "entry_price": entry_price,
            "exit_price": exit_price,
            "return": ret,
            "forced_close": forced
        })

    trades_df = pd.DataFrame(results)
    if len(trades_df) == 0:
        return {
            "trades": trades_df,
            "n_trades": 0,
            "win_rate": 0.0,
            "total_return": 0.0,
            "bh_return": 0.0,
            "period_start": None,
            "period_end": None
        }

    total_return = float(np.prod(1.0 + trades_df["return"].values) - 1.0)
    win_rate = float((trades_df["return"] > 0).mean()) if len(trades_df) else 0.0

    period_start_idx = df.index.get_loc(trades_df.iloc[0]["entry_time"])
    period_end_idx = df.index.get_loc(trades_df.iloc[-1]["exit_time"])
    # Buy & Hold from first entry execution to last exit execution
    bh_start_price = float(df["Open"].iloc[period_start_idx])
    bh_end_price   = float(df["Close"].iloc[period_end_idx])
    bh_return = (bh_end_price / bh_start_price) - 1.0

    return {
        "trades": trades_df,
        "n_trades": int(len(trades_df)),
        "win_rate": win_rate,
        "total_return": total_return,
        "bh_return": bh_return,
        "period_start": df.index[period_start_idx],
        "period_end": df.index[period_end_idx]
    }


def build_entry_exit_markers(df: pd.DataFrame, trades: list[tuple[int, int, bool]]):
    """
    Build NaN arrays for mplfinance scatter markers at entry/exit execution bars.
    We place markers at the bar's Close for visibility.
    """
    y_entry = np.full(len(df), np.nan, dtype=float)
    y_exit  = np.full(len(df), np.nan, dtype=float)

    for e, x, forced in trades:
        y_entry[e] = df["Close"].iloc[e]
        y_exit[x]  = df["Close"].iloc[x]

    entry_plot = mpf.make_addplot(
        y_entry, type="scatter", marker="^", markersize=80, color="tab:green"
    )
    exit_plot = mpf.make_addplot(
        y_exit, type="scatter", marker="v", markersize=80, color="tab:red"
    )
    return entry_plot, exit_plot


def main():
    # 1) Load
    df_full = load_data(CSV_PATH)

    # 2) Limit display range (optional)
    shown = slice_last(df_full, LAST_N)

    # 3) Envelopes on shown data
    apds = make_addplots_for_scales(shown, SCALES)

    # 4) Compute MA cross entries/exits on shown data
    if len(MAV_WINDOWS) != 2:
        raise ValueError("MAV_WINDOWS must be a list like [short, long].")

    short_win, long_win = MAV_WINDOWS
    sma_s, sma_l, entry_exec_idx, exit_exec_idx = compute_ma_cross_signals(shown, short_win, long_win)

    # 5) Pair trades and compute stats
    trades = pair_trades(entry_exec_idx, exit_exec_idx, last_idx=len(shown)-1)
    stats = compute_trade_stats(shown, trades)

    # 6) Build scatter markers
    entry_plot, exit_plot = build_entry_exit_markers(shown, trades)
    apds.extend([entry_plot, exit_plot])

    # 7) Plot (MAs overlaid on price)
    mpf.plot(
        shown,
        type="line",
        style="charles",
        volume=True,
        addplot=apds,
        figsize=(13, 7),
        mav=MAV_WINDOWS,
        title=f"BTC/USD — Envelopes + MA Cross Signals {MAV_WINDOWS} (last {len(shown)} candles)"
    )

    # 8) Print summary
    print("\n=== MA Crossover Backtest (next-open execution) ===")
    print(f"Window: short={short_win}, long={long_win}")
    if stats["period_start"] is not None:
        print(f"Period: {stats['period_start']} → {stats['period_end']}")
    print(f"Trades: {stats['n_trades']}")
    print(f"Win rate: {stats['win_rate']*100:.1f}%")
    print(f"Strategy Total Return: {stats['total_return']*100:.2f}%")
    print(f"Buy & Hold Return:     {stats['bh_return']*100:.2f}%")
    if len(stats["trades"]) > 0:
        print("\nPer-trade summary (first 10):")
        print(stats["trades"].head(10).to_string(index=False))


if __name__ == "__main__":
    main()
