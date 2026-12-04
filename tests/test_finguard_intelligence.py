import json
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "dashboard" / "src"))

from robust_detector import robust_z_scores, detect_robust
from hybrid_detector import normalize_iforest_scores, run_hybrid
from change_point_detector import detect_change_points
from walk_forward_validation import chronological_splits
from model_evaluation import save_label, load_labels, evaluate_predictions
from anomaly_explainer import explain_anomaly


def sample_frame(n=100):
    dates = pd.date_range("2024-01-01", periods=n, freq="D", tz="UTC")
    close = pd.Series(100 + np.arange(n) * .1, dtype=float)
    return pd.DataFrame({
        "Date": dates, "Open": close, "High": close + 1, "Low": close - 1, "Close": close,
        "Volume": np.full(n, 1000.0), "Log_Return": np.zeros(n), "Volume_Z": np.zeros(n),
        "Volatility_20": np.full(n, .5), "Gap_Return": np.zeros(n), "ATR_14": np.full(n, 2.), "Volume_Ratio": np.ones(n),
    })


class FinGuardIntelligenceTests(unittest.TestCase):
    def test_robust_z_uses_past_only(self):
        frame = sample_frame(); frame.loc[80, "Log_Return"] = 20
        scores = robust_z_scores(frame, window=20, min_history=10)
        self.assertTrue(pd.isna(scores.loc[0, "Log_Return_robust_z"]))
        self.assertTrue(pd.isna(scores.loc[80, "Log_Return_robust_z"]) or np.isfinite(scores.loc[80, "Log_Return_robust_z"]))

    def test_zero_mad_and_missing_values(self):
        frame = sample_frame(); frame.loc[50, "Volume_Z"] = np.nan
        result = detect_robust(frame)
        self.assertFalse(bool(result.loc[50, "robust_flag"]))

    def test_zero_volume_is_not_crash(self):
        frame = sample_frame(); frame.loc[40, "Volume_Z"] = 0; frame.loc[40, "Volume_Ratio"] = 0
        self.assertEqual(len(detect_robust(frame)), len(frame))

    def test_iforest_normalization(self):
        result = normalize_iforest_scores([-2, -1, 0], [-2, -1, 0])
        self.assertGreaterEqual(result.iloc[0], result.iloc[-1])
        self.assertTrue(((result >= 0) & (result <= 1)).all())

    def test_hybrid_and_severity(self):
        frame = sample_frame(); frame.loc[80, ["Log_Return", "Volume_Z"]] = [8, 8]
        result = run_hybrid(frame, np.linspace(-1, 1, len(frame)), np.zeros(len(frame), dtype=bool))
        self.assertIn("hybrid_anomaly_score", result)
        self.assertIn("anomaly_severity", result)

    def test_change_point_cooldown(self):
        frame = sample_frame(); frame.loc[70:75, "Log_Return"] = 15
        result = detect_change_points(frame, history=20, minimum_history=10, cooldown=5)
        self.assertLessEqual(int(result.change_point_flag.sum()), 2)

    def test_walk_forward_is_chronological(self):
        frame = sample_frame(80)
        splits = list(chronological_splits(frame, min_train=30, test_size=10))
        self.assertTrue(all(train[-1] < test[0] for train, test in splits))
        self.assertEqual(splits[0][0][0], 0)

    def test_labels_persist_and_uncertain_excluded(self):
        base = ROOT / "tests" / "_label_fixture"
        base.mkdir(parents=True, exist_ok=True)
        try:
            save_label(base, "TEST", "1D", "2024-01-01", "Uncertain")
            labels = load_labels(base); self.assertEqual(labels[0]["label"], "Uncertain")
            evaluation = evaluate_predictions([], labels); self.assertFalse(evaluation["available"])
        finally:
            label_path = base / "data" / "processed" / "anomaly_labels.json"
            if label_path.exists(): label_path.unlink()
            for directory in [base / "data" / "processed", base / "data", base]:
                if directory.exists(): directory.rmdir()

    def test_evaluation_metrics_with_verified_labels(self):
        labels = [{"timestamp": "2024-01-01", "label": "True Anomaly"}, {"timestamp": "2024-01-02", "label": "Normal Market Movement"}]
        result = evaluate_predictions([{"timestamp": "2024-01-01", "prediction": True, "score": .9}, {"timestamp": "2024-01-02", "prediction": False, "score": .1}], labels)
        self.assertEqual(result["f1"], 1.0)

    def test_explanation_has_fact_observation_hypothesis(self):
        frame = sample_frame(); result = run_hybrid(frame, np.zeros(len(frame)), np.zeros(len(frame), dtype=bool)); row = result.iloc[-1]
        explanation = explain_anomaly(row, "TEST", "1D")
        self.assertTrue(explanation["facts"]); self.assertTrue(explanation["hypotheses"])

    def test_explanation_is_json_safe_when_a_detector_score_is_missing(self):
        row = pd.Series({"Date": "2024-01-01", "iforest_score": np.nan, "robust_score": 0.5, "change_point_score": np.nan})
        json.dumps(explain_anomaly(row, "TEST", "1h"), allow_nan=False)


if __name__ == "__main__":
    unittest.main()
