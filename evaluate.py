"""Chronological, one-observation-ahead comparison on a local price series."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def ridge_predict(train, target, test, penalty=1.0):
    """Fit the scale and the regression coefficients on the training rows only."""
    mean = train.mean(axis=0)
    scale = train.std(axis=0)
    scale[scale == 0] = 1.0
    z = (train - mean) / scale
    bias = target.mean()
    weights = np.linalg.solve(z.T @ z + penalty * np.eye(z.shape[1]), z.T @ (target - bias))
    return bias + ((test - mean) / scale) @ weights


def report(label, actual, predicted):
    err = actual - predicted
    print(f"{label}: MAE {np.abs(err).mean():.3f} | RMSE {np.sqrt(np.mean(err**2)):.3f}")


def prepare(frame):
    data = frame[["date", "close"]].copy()
    data["date"] = pd.to_datetime(data["date"], errors="raise", utc=True)
    data = data.sort_values("date").set_index("date")
    if data.index.has_duplicates or data.index.hasnans or len(data) < 40:
        raise ValueError("Supply at least 40 distinct timestamps")
    prices = data["close"].to_numpy(dtype=float)
    if not np.isfinite(prices).all() or (prices <= 0).any():
        raise ValueError("Closing prices must be finite and positive")
    returns = np.diff(np.log(prices))
    # At t, use the seven returns ending at t to predict the return at t+1.
    features = np.lib.stride_tricks.sliding_window_view(returns, 7)[:-1]
    return features, returns[7:], prices[7:-1], prices[8:], data.index[8:]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, help="Local CSV with date and close columns")
    path = parser.parse_args().csv
    x, y, current, actual, dates = prepare(pd.read_csv(path))
    cut = int(len(y) * 0.8)
    forecast = current[cut:] * np.exp(ridge_predict(x[:cut], y[:cut], x[cut:]))
    print(f"Training pairs: {cut} | Test pairs: {len(y)-cut} | First test target: {dates[cut]}")
    report("Last close", actual[cut:], current[cut:])
    report("Ridge", actual[cut:], forecast)


if __name__ == "__main__":
    main()
