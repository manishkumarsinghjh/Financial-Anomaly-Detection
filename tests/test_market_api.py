import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "dashboard" / "backend"))
import main


class MarketApiTests(unittest.TestCase):
    def test_valuation_uses_latest_cash_flow_as_dcf_base(self):
        rows = [{"Operating Cash Flow": value, "Capital Expenditure": 0} for value in (200, 100)]  # newest first
        with mock.patch.object(main, "fundamental_ratios", return_value={"values": {}, "source": "", "last_updated": ""}), \
             mock.patch.object(main, "fundamental_financials", return_value={"cash_flow": rows}), \
             mock.patch.object(main, "fundamental_company", return_value={"shares_outstanding": 10}):
            estimate = main.fundamentals_valuation("TEST")["estimate"]
        self.assertEqual(estimate, main.calculate_dcf([100, 200], shares_outstanding=10))

    def test_market_analysis_is_cached_and_payload_trimmed(self):
        main._ANALYSIS_CACHE.clear()
        main._MARKET_CACHE.clear()
        offline = mock.patch.object(main, "yf", mock.Mock(download=mock.Mock(side_effect=OSError("offline"))))  # exercises the CSV fallback
        with offline, mock.patch.object(main, "_run_analysis", wraps=main._run_analysis) as run:
            first = main.get_market_data("RELIANCE.NS", "1D", "Balanced")
            second = main.get_market_data("RELIANCE.NS", "1D", "Balanced")
        self.assertEqual(run.call_count, 1)
        self.assertEqual(first, second)
        self.assertEqual(len(first["data"][0]), 8)

    def test_labels_require_the_server_token(self):
        payload = {"ticker": "TEST", "interval": "1D", "timestamp": "2024-01-01", "label": "Uncertain"}
        for configured, sent, status in [("", "", 403), ("secret-for-test", "wrong", 401)]:
            with mock.patch.dict(main.os.environ, {"LABEL_API_TOKEN": configured}), mock.patch.object(main, "save_label") as save:
                with self.assertRaises(main.HTTPException) as caught:
                    main.create_anomaly_label(payload, sent)
            self.assertEqual(caught.exception.status_code, status)
            save.assert_not_called()

    def test_intraday_investigation_matches_the_exact_candle(self):
        dates = main.pd.Series(["2024-01-01T04:00:00Z", "2024-01-01T05:00:00Z"])
        exact = main._candle_matches(dates, "2024-01-01", main.pd.Timestamp("2024-01-01T05:00:00+00:00"))
        self.assertEqual(exact.tolist(), [False, True])
        self.assertEqual(main._candle_matches(dates, "2024-01-01", None).tolist(), [True, True])

    def test_derived_valuation_is_withheld_across_currencies(self):
        from fundamental_analysis import _per_share_comparable
        self.assertTrue(_per_share_comparable("TCS.NS", {}))
        self.assertFalse(_per_share_comparable("INFY.NS", {}))
        self.assertFalse(_per_share_comparable("SHEL.L", {"currency": "GBp", "financialCurrency": "USD"}))


if __name__ == "__main__":
    unittest.main()
