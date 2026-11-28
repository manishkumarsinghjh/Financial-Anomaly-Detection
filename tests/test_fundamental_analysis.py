import sys
import types
import unittest

if "yfinance" not in sys.modules:
    sys.modules["yfinance"] = types.SimpleNamespace()

sys.path.insert(0, "dashboard/backend")
from fundamental_analysis import _free_cash_flow, calculate_dcf


class FundamentalCalculationTests(unittest.TestCase):
    def test_free_cash_flow_handles_provider_capex_sign(self):
        self.assertEqual(_free_cash_flow(100, -20), 80)
        self.assertEqual(_free_cash_flow(100, 20), 80)
        self.assertIsNone(_free_cash_flow(None, 20))

    def test_dcf_returns_estimated_range_with_valid_history(self):
        result = calculate_dcf([100, 110, 120], growth_rate=.08, discount_rate=.10,
                               terminal_growth=.03, years=5, shares_outstanding=10)
        self.assertTrue(result["estimated"])
        self.assertEqual(len(result["estimated_range"]), 2)
        self.assertLess(result["estimated_range"][0], result["estimated_range"][1])

    def test_dcf_with_insufficient_data_is_missing(self):
        self.assertIsNone(calculate_dcf([100], shares_outstanding=10))
        self.assertIsNone(calculate_dcf([100, 110], discount_rate=.03, terminal_growth=.03, shares_outstanding=10))


if __name__ == "__main__":
    unittest.main()
