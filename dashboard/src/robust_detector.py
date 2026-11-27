"""Leakage-safe rolling median/MAD detector."""
from __future__ import annotations

import numpy as np
import pandas as pd


ROBUST_FEATURES = ["Log_Return", "Volume_Z", "Volatility_20", "Gap_Return", "ATR_14", "Volume_Ratio"]


def robust_z_scores(frame: pd.DataFrame, window: int = 60, min_history: int = 20) -> pd.DataFrame:
    out = pd.DataFrame(index=frame.index)
    for feature in ROBUST_FEATURES:
        if feature not in frame:
            out[f"{feature}_robust_z"] = np.nan
            continue
        values = pd.to_numeric(frame[feature], errors="coerce")
        history = values.shift(1)
        median = history.rolling(window, min_periods=min_history).median()
        mad = (history - median).abs().rolling(window, min_periods=min_history).median()
        denominator = mad.replace(0, np.nan)
        z = 0.6745 * (values - median) / denominator
        # A constant historical series has no measurable deviation; it is not automatically anomalous.
        out[f"{feature}_robust_z"] = z.replace([np.inf, -np.inf], np.nan)
    return out


def detect_robust(frame: pd.DataFrame, threshold: float = 3.0, **kwargs):
    scores = robust_z_scores(frame, **kwargs)
    absolute = scores.abs()
    available = absolute.notna().sum(axis=1)
    # Scores below the configured evidence floor contribute little; this avoids
    # turning ordinary one-feature variation into a system-wide alert.
    robust_score = ((absolute.max(axis=1) - (threshold - 1.0)) / 4.0).clip(0, 1)
    robust_score = robust_score.where(available > 0)
    result = scores.copy()
    result["robust_score"] = robust_score
    result["robust_flag"] = (absolute.max(axis=1) >= (threshold + 1.0)).fillna(False)
    result["robust_available_features"] = available
    return result
