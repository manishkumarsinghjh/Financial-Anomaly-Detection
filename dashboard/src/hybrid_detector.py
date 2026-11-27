"""Hybrid detector combining normalized Isolation Forest, robust MAD and change points."""
from __future__ import annotations

import numpy as np
import pandas as pd

from robust_detector import detect_robust
from change_point_detector import detect_change_points


DETECTION_MODES = {
    "Conservative": {"weights": {"iforest": .60, "robust": .25, "change_point": .15}, "threshold": .80},
    "Balanced": {"weights": {"iforest": .40, "robust": .40, "change_point": .20}, "threshold": .70},
    "Sensitive": {"weights": {"iforest": .30, "robust": .50, "change_point": .20}, "threshold": .58},
}


def normalize_iforest_scores(scores, reference=None):
    values = pd.Series(scores, dtype=float)
    reference = values if reference is None else pd.Series(reference, dtype=float).dropna()
    if reference.empty:
        return pd.Series(np.nan, index=values.index)
    baseline, cutoff = reference.quantile(.50), reference.quantile(.02)
    if not np.isfinite(cutoff) or baseline <= cutoff:
        return pd.Series(0.0, index=values.index)
    # Isolation Forest decision_function is lower for more anomalous observations.
    return ((baseline - values) / (baseline - cutoff)).clip(0, 1)


def _severity(score, agreement, flag):
    if not flag: return "Normal"
    if score >= .90 and agreement >= 2: return "Critical"
    if score >= .75 or agreement >= 2: return "High"
    if score >= .55: return "Moderate"
    return "Low"


def run_hybrid(frame, iforest_scores=None, iforest_flags=None, reference_scores=None, mode="Balanced"):
    config = DETECTION_MODES.get(mode, DETECTION_MODES["Balanced"])
    result = frame.copy()
    robust = detect_robust(result)
    change = detect_change_points(result)
    result = pd.concat([result, robust, change], axis=1)
    if iforest_scores is None:
        result["iforest_score"] = np.nan
        result["iforest_flag"] = False
    else:
        result["iforest_score"] = normalize_iforest_scores(iforest_scores, reference_scores).to_numpy()
        result["iforest_flag"] = pd.Series(iforest_flags, index=result.index).fillna(False).astype(bool).to_numpy() if iforest_flags is not None else result["iforest_score"] >= .8
    parts = result[["iforest_score", "robust_score", "change_point_score"]]
    weights = config["weights"]
    weighted = parts.fillna(0).mul(pd.Series({"iforest_score": weights["iforest"], "robust_score": weights["robust"], "change_point_score": weights["change_point"]}), axis=1)
    available_weight = parts.notna().mul(pd.Series({"iforest_score": weights["iforest"], "robust_score": weights["robust"], "change_point_score": weights["change_point"]}), axis=1).sum(axis=1)
    result["hybrid_anomaly_score"] = weighted.sum(axis=1).div(available_weight.replace(0, np.nan)).clip(0, 1)
    result["detector_agreement"] = result[["iforest_flag", "robust_flag", "change_point_flag"]].sum(axis=1)
    result["final_anomaly_flag"] = (result["hybrid_anomaly_score"] >= config["threshold"]).fillna(False)
    result["anomaly_severity"] = [
        _severity(float(score) if pd.notna(score) else 0, int(agreement), bool(flag))
        for score, agreement, flag in zip(result["hybrid_anomaly_score"], result["detector_agreement"], result["final_anomaly_flag"])
    ]
    result["detection_mode"] = mode
    result["hybrid_threshold"] = config["threshold"]
    return result
