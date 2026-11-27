"""Small one-sided regime-change detector suitable for live inference."""
from __future__ import annotations

import numpy as np
import pandas as pd


def detect_change_points(frame: pd.DataFrame, history: int = 40, minimum_history: int = 20, cooldown: int = 5):
    result = pd.DataFrame(index=frame.index)
    signals = []
    for column in ["Log_Return", "Volatility_20", "Volume_Z"]:
        values = pd.to_numeric(frame.get(column, pd.Series(index=frame.index)), errors="coerce")
        prior = values.shift(1)
        baseline = prior.rolling(history, min_periods=minimum_history)
        median = baseline.median()
        mad = (prior - median).abs().rolling(history, min_periods=minimum_history).median().replace(0, np.nan)
        signals.append((0.6745 * (values - median) / mad).abs())
    if signals:
        magnitude = pd.concat(signals, axis=1).max(axis=1)
    else:
        magnitude = pd.Series(np.nan, index=frame.index)
    raw_flag = magnitude >= 4.0
    # De-duplicate a regime shift: only the first point in a short burst is flagged.
    flag = raw_flag & (~raw_flag.shift(1, fill_value=False).rolling(cooldown, min_periods=1).max().astype(bool))
    result["change_point_score"] = (magnitude / 6.0).clip(0, 1)
    result["change_point_flag"] = flag.fillna(False)
    result["change_point_magnitude"] = magnitude
    result["change_point_available"] = magnitude.notna()
    return result
