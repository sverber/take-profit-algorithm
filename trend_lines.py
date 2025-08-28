# ==== Smooth Envelope Trendlines (Swing High/Low Spline) ====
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
LAST_N = 600

# Three analysis scales (in candles)
SCALES = {
    # "short": 50,
    # "medium": 200,
    "long": 500
}

# Swing sensitivity (neighbors on each side)
SWING_ORDER = 5

# If too few swings for a window, try smaller orders down to 1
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
    # lows must be found on the low series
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

    # Ensure strictly increasing x for spline; drop duplicates if any
    x_sw_unique, uniq_idx = np.unique(x_sw, return_index=True)
    y_sw_unique = y_sw[uniq_idx]
    if len(x_sw_unique) < 2:
        return None

    # Try spline; fallback to linear interpolation when too few points / numerical issues
    try:
        k = min(SPLINE_K, len(x_sw_unique) - 1)  # k must be < number of points
        spline = make_interp_spline(x_sw_unique.astype(float), y_sw_unique.astype(float), k=k)
        y_smooth = spline(x_eval)
    except Exception:
        y_smooth = np.interp(x_eval, x_sw_unique.astype(float), y_sw_unique.astype(float))

    # Pack into full-length array; NaN outside the window so it only spans that section
    y_plot = np.full(len(df), np.nan, dtype=float)
    y_plot[sub_start:] = y_smooth
    return y_plot


def make_addplots_for_scales(df: pd.DataFrame, scales: dict):
    """
    For each scale, produce smooth support and resistance envelopes.
    """
    addplots = []

    # Thickness per scale (mplfinance uses 'width', not 'linewidth')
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


def main():
    # 1) Load
    df = load_data(CSV_PATH)

    # 2) Limit display range (optional)
    shown = slice_last(df, LAST_N)

    # 3) Build smooth envelopes for all scales on the *shown* data
    apds = make_addplots_for_scales(shown, SCALES)

    # 4) Plot
    mpf.plot(
        shown,
        type="line",
        style="charles",
        volume=True,
        addplot=apds,
        figsize=(13, 7),
        title=f"BTC/USD — Multi-Scale Smooth Envelopes (last {len(shown)} candles)"
    )


if __name__ == "__main__":
    main()
