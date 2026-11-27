"""Structured, evidence-labeled explanations for one anomaly."""
from __future__ import annotations

import numpy as np
import pandas as pd


def explain_anomaly(row: pd.Series, ticker: str, interval: str):
    z_fields = {name: float(row.get(f"{name}_robust_z")) for name in ["Log_Return", "Volume_Z", "Volatility_20", "Gap_Return", "ATR_14", "Volume_Ratio"] if pd.notna(row.get(f"{name}_robust_z"))}
    categories = []
    if abs(z_fields.get("Log_Return", 0)) >= 3: categories.append("Price Shock")
    if abs(z_fields.get("Volume_Z", 0)) >= 3 or abs(z_fields.get("Volume_Ratio", 0)) >= 3: categories.append("Volume Shock")
    if abs(z_fields.get("Volatility_20", 0)) >= 3: categories.append("High Volatility")
    if abs(z_fields.get("Gap_Return", 0)) >= 3: categories.append("Gap Anomaly")
    if bool(row.get("change_point_flag", False)): categories.append("Regime Change")
    if not categories: categories.append("Unusual Feature Combination")
    facts = [{"type": "FACT", "statement": f"{name} observed value is {row.get(name)}."} for name in ["Log_Return", "Volume_Ratio", "Volatility_20", "Gap_Return", "ATR_14"] if pd.notna(row.get(name))]
    observations = [{"type": "OBSERVATION", "feature": name, "robust_z_score": value, "direction": "higher than history" if value > 0 else "lower than history"} for name, value in z_fields.items()]
    hypotheses = [{"type": "HYPOTHESIS", "statement": "The move may reflect a company, sector or market event; available price/volume data does not prove causation."}]
    evidence = sum(abs(value) >= 3 for value in z_fields.values())
    agreement = int(row.get("detector_agreement", 0) or 0)
    confidence = "High" if evidence >= 2 and agreement >= 2 else "Medium" if evidence >= 1 or agreement >= 1 else "Low"
    return {"ticker": ticker, "interval": interval, "timestamp": str(row.get("Date")), "anomaly_category": ", ".join(categories), "severity": row.get("anomaly_severity", "Low"), "hybrid_score": float(row.get("hybrid_anomaly_score")) if pd.notna(row.get("hybrid_anomaly_score")) else None, "detector_agreement": agreement, "detectors": {"iforest_score": row.get("iforest_score"), "robust_score": row.get("robust_score"), "change_point_score": row.get("change_point_score")}, "feature_contributions": z_fields, "facts": facts, "observations": observations, "hypotheses": hypotheses, "explanation_confidence": confidence, "data_limitations": ["Explanation describes statistical evidence, not the cause of the event.", "News and benchmark data are not proof of causality."]}
