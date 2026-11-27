"""Label persistence and honest supervised/unsupervised evaluation."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support


LABELS = {"True Anomaly", "Normal Market Movement", "Earnings/Event Driven", "Market-Wide Movement", "Data Error", "Uncertain"}
POSITIVE_LABELS = {"True Anomaly", "Earnings/Event Driven", "Market-Wide Movement"}
NEGATIVE_LABELS = {"Normal Market Movement", "Data Error"}


def _path(base_dir: Path):
    path = base_dir / "data" / "processed" / "anomaly_labels.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def load_labels(base_dir: Path):
    path = _path(base_dir)
    if not path.exists(): return []
    try: return json.loads(path.read_text(encoding="utf-8"))
    except (ValueError, OSError): return []


def save_label(base_dir: Path, ticker: str, interval: str, timestamp: str, label: str, notes: str = ""):
    if label not in LABELS: raise ValueError(f"Unsupported label: {label}")
    records = load_labels(base_dir)
    record = {"ticker": ticker, "interval": interval, "timestamp": timestamp, "label": label, "notes": notes, "created_at": datetime.now(timezone.utc).isoformat()}
    # Explicit POST is an intentional correction; history is preserved.
    records.append(record)
    _path(base_dir).write_text(json.dumps(records, indent=2), encoding="utf-8")
    return record


def evaluate_predictions(predictions, labels, top_k=None):
    joined = [item for item in labels if item.get("label") in POSITIVE_LABELS | NEGATIVE_LABELS]
    if not joined:
        return {"available": False, "message": "Ground-truth labels unavailable. Supervised evaluation metrics cannot be calculated.", "unsupervised": {"prediction_count": int(sum(bool(x) for x in predictions)), "label_count": 0}}
    pred_by_date = {str(item.get("timestamp", ""))[:10]: bool(item.get("prediction")) for item in predictions}
    y_true, y_pred = [], []
    for label in joined:
        key = str(label.get("timestamp", ""))[:10]
        if key not in pred_by_date: continue
        y_true.append(label["label"] in POSITIVE_LABELS); y_pred.append(pred_by_date[key])
    if not y_true:
        return {"available": False, "message": "Verified labels do not overlap the selected evaluation period.", "unsupervised": {"prediction_count": len(predictions), "label_count": len(joined)}}
    precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="binary", zero_division=0)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[False, True]).ravel()
    months = max(len({str(x.get("timestamp", ""))[:7] for x in joined}), 1)
    ranked = sorted(predictions, key=lambda x: float(x.get("score", 0)), reverse=True)[:top_k or max(1, sum(y_true))]
    precision_at_k = sum(str(x.get("timestamp", ""))[:10] in {str(y.get("timestamp", ""))[:10] for y in joined if y.get("label") in POSITIVE_LABELS} for x in ranked) / len(ranked)
    return {"available": True, "positive_labels": sorted(POSITIVE_LABELS), "negative_labels": sorted(NEGATIVE_LABELS), "excluded_labels": ["Uncertain"], "precision": float(precision), "recall": float(recall), "f1": float(f1), "confusion_matrix": {"true_negative": int(tn), "false_positive": int(fp), "false_negative": int(fn), "true_positive": int(tp)}, "false_positives_per_month": float(fp / months), "precision_at_top_k": float(precision_at_k), "evaluated_labels": len(y_true)}
