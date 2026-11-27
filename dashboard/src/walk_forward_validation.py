"""Chronological expanding/rolling validation with train-only fitting."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import RobustScaler

from finguard_pipeline import MODEL_FEATURES
from hybrid_detector import run_hybrid


def chronological_splits(frame, min_train=120, test_size=21, step=None, window="expanding"):
    step = step or test_size
    n = len(frame)
    start = min_train
    while start < n:
        test_end = min(start + test_size, n)
        train_start = 0 if window == "expanding" else max(0, start - min_train)
        if test_end <= start: break
        yield np.arange(train_start, start), np.arange(start, test_end)
        start += step


def validate_walk_forward(frame, ticker="RELIANCE.NS", interval="1D", mode="Balanced", min_train=120, test_size=21, window="expanding"):
    rows = []
    for fold, (train_idx, test_idx) in enumerate(chronological_splits(frame, min_train, test_size, window=window), 1):
        train = frame.iloc[train_idx].copy()
        test = frame.iloc[test_idx].copy()
        usable_train = train[MODEL_FEATURES].notna().all(axis=1)
        usable_test = test[MODEL_FEATURES].notna().all(axis=1)
        if usable_train.sum() < 60 or not usable_test.any(): continue
        scaler = RobustScaler().fit(train.loc[usable_train, MODEL_FEATURES])
        model = IsolationForest(n_estimators=200, contamination="auto", random_state=42).fit(scaler.transform(train.loc[usable_train, MODEL_FEATURES]))
        train_raw = model.decision_function(scaler.transform(train.loc[usable_train, MODEL_FEATURES]))
        test_raw = np.full(len(test), np.nan)
        test_flags = np.zeros(len(test), dtype=bool)
        test_raw[usable_test.to_numpy()] = model.decision_function(scaler.transform(test.loc[usable_test, MODEL_FEATURES]))
        test_flags[usable_test.to_numpy()] = test_raw[usable_test.to_numpy()] <= np.quantile(train_raw, .02)
        analysed = run_hybrid(test, test_raw, test_flags, reference_scores=train_raw, mode=mode)
        train_dates = pd.to_datetime(train["Date"], errors="coerce", utc=True)
        test_dates = pd.to_datetime(test["Date"], errors="coerce", utc=True)
        rows.append({
            "fold": fold, "ticker": ticker, "interval": interval, "training_start": train_dates.min().isoformat(), "training_end": train_dates.max().isoformat(),
            "testing_start": test_dates.min().isoformat(), "testing_end": test_dates.max().isoformat(), "training_records": int(usable_train.sum()), "testing_records": int(usable_test.sum()),
            "anomaly_count": int(analysed["final_anomaly_flag"].sum()), "anomaly_percentage": round(float(analysed["final_anomaly_flag"].mean() * 100), 2),
            "average_hybrid_score": float(analysed["hybrid_anomaly_score"].mean()), "detector_agreement": float(analysed["detector_agreement"].mean()),
            "model_metadata": {"feature_version": "2.0", "scaler_fit": "training_only", "window": window, "detection_mode": mode},
        })
    report = pd.DataFrame(rows)
    summary = {"folds": len(report), "total_test_records": int(report["testing_records"].sum()) if not report.empty else 0, "total_anomalies": int(report["anomaly_count"].sum()) if not report.empty else 0, "mean_anomaly_percentage": float(report["anomaly_percentage"].mean()) if not report.empty else None}
    return report, summary
