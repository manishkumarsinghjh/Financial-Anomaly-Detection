"""Shared FinGuard data validation, feature engineering and model metadata helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


FEATURE_VERSION = "2.0"
SCALER_VERSION = "robust_scaler_v2"
MODEL_VERSION = "isolation_forest_v2"
MODEL_FEATURES = [
    "Daily_Return", "Price_Range", "Volume_Change", "Volume_Ratio", "Volatility_20",
    "Log_Return", "Gap_Return", "Open_Close_Return", "ATR_14", "Volume_Log", "Volume_Z",
]


def _numeric(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    for column in columns:
        if column in df:
            df[column] = pd.to_numeric(df[column], errors="coerce")
    return df


def validate_ohlcv(frame: pd.DataFrame, interval: str = "1D") -> tuple[pd.DataFrame, dict[str, Any]]:
    """Validate without hiding bad observations; quality flags stay on every row."""
    df = frame.copy()
    if "Date" not in df:
        raise ValueError("OHLCV data must contain Date")
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce", utc=True)
    df = _numeric(df, ["Open", "High", "Low", "Close", "Adj Close", "Adj_Close", "Volume"])
    df = df.sort_values("Date", kind="stable").reset_index(drop=True)
    df["Duplicate_Timestamp"] = df["Date"].duplicated(keep=False)
    duplicate_count = int(df["Duplicate_Timestamp"].sum())
    # Keep the first row for deterministic modelling, but report the duplicate instead of silently losing it.
    df = df.drop_duplicates("Date", keep="first").reset_index(drop=True)
    df["Invalid_Price"] = (df[["Open", "High", "Low", "Close"]].le(0).any(axis=1))
    df["Invalid_OHLC"] = (
        (df["High"] < df[["Open", "Close"]].max(axis=1))
        | (df["Low"] > df[["Open", "Close"]].min(axis=1))
        | (df["High"] < df["Low"])
    )
    df["Missing_or_Invalid_Volume"] = df["Volume"].isna() | (df["Volume"] < 0)
    gaps = df["Date"].diff().dt.total_seconds().div(86400)
    expected_gap = 4 if interval in {"1D", "1W", "1M"} else 2
    df["Session_Gap_Days"] = gaps.fillna(0).round(3)
    df["Session_Gap"] = gaps > expected_gap
    report = {
        "input_rows": int(len(frame)), "rows_after_duplicate_deduplication": int(len(df)),
        "duplicate_timestamps": duplicate_count,
        "invalid_price_rows": int(df["Invalid_Price"].sum()),
        "invalid_ohlc_rows": int(df["Invalid_OHLC"].sum()),
        "missing_or_invalid_volume_rows": int(df["Missing_or_Invalid_Volume"].sum()),
        "session_gap_rows": int(df["Session_Gap"].sum()),
        "holiday_handling": "No rows imputed; gaps over the interval tolerance are flagged as Session_Gap.",
    }
    return df, report


def engineer_features(frame: pd.DataFrame, interval: str = "1D") -> tuple[pd.DataFrame, dict[str, Any]]:
    df, validation = validate_ohlcv(frame, interval)
    adj = "Adj Close" if "Adj Close" in df.columns else "Adj_Close" if "Adj_Close" in df.columns else None
    adjusted_available = bool(adj and df[adj].notna().sum() >= 2 and (df[adj] > 0).all())
    price_series = df[adj] if adjusted_available else df["Close"]
    price_source = "adjusted_close_for_returns; raw_ohlc_for_range" if adjusted_available else "raw_close_and_raw_ohlc"
    previous_price = price_series.shift(1)
    previous_close = df["Close"].shift(1)
    df["Daily_Return"] = price_series.pct_change() * 100
    df["Log_Return"] = np.log(price_series / previous_price) * 100
    df["Gap_Return"] = (df["Open"] / previous_close - 1) * 100
    df["Open_Close_Return"] = (df["Close"] / df["Open"] - 1) * 100
    df["Price_Range"] = ((df["High"] - df["Low"]) / price_series) * 100
    df["Volume_Change"] = df["Volume"].pct_change() * 100
    prior_volume = df["Volume"].rolling(20, min_periods=20).mean().shift(1)
    df["Volume_Ratio"] = df["Volume"] / prior_volume
    df["Volatility_20"] = df["Daily_Return"].rolling(20, min_periods=20).std()
    prev_close_for_atr = df["Close"].shift(1)
    true_range = pd.concat([
        df["High"] - df["Low"], (df["High"] - prev_close_for_atr).abs(),
        (df["Low"] - prev_close_for_atr).abs(),
    ], axis=1).max(axis=1)
    df["ATR_14"] = true_range.rolling(14, min_periods=14).mean()
    df["Volume_Log"] = np.log1p(df["Volume"].where(df["Volume"] >= 0))
    volume_mean = df["Volume_Log"].rolling(20, min_periods=20).mean().shift(1)
    volume_std = df["Volume_Log"].rolling(20, min_periods=20).std().shift(1)
    df["Volume_Z"] = (df["Volume_Log"] - volume_mean) / volume_std.replace(0, np.nan)
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    validation.update({
        "price_source": price_source,
        "adjusted_close_used": adjusted_available,
        "adjustment_note": "Adjusted close is used only for return features; OHLC-derived features remain raw because adjusted OHLC is unavailable." if adjusted_available else "No reliable adjusted close supplied; raw close used.",
        "feature_version": FEATURE_VERSION,
    })
    return df, validation


def model_metadata(ticker: str, interval: str, df: pd.DataFrame, threshold: float, sample_count: int, model_type: str = "ticker_interval") -> dict[str, Any]:
    dates = pd.to_datetime(df.get("Date"), errors="coerce", utc=True).dropna()
    return {
        "ticker": ticker, "interval": interval,
        "training_start_date": dates.min().isoformat() if not dates.empty else None,
        "training_end_date": dates.max().isoformat() if not dates.empty else None,
        "feature_version": FEATURE_VERSION, "scaler_version": SCALER_VERSION,
        "model_version": MODEL_VERSION, "threshold": float(threshold),
        "training_sample_count": int(sample_count), "model_type": model_type,
        "feature_names": MODEL_FEATURES,
    }


def investigation_reason(row: pd.Series) -> str:
    reasons = []
    if abs(float(row.get("Daily_Return", 0) or 0)) >= 3: reasons.append("Price Shock")
    if float(row.get("Volume_Ratio", 0) or 0) >= 2: reasons.append("Volume Shock")
    if float(row.get("Volatility_20", 0) or 0) >= 3: reasons.append("High Volatility")
    if abs(float(row.get("Gap_Return", 0) or 0)) >= 2: reasons.append("Gap Shock")
    return ", ".join(reasons) if reasons else "Unusual Feature Combination"
