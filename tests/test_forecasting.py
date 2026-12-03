import unittest

from src.forecasting_local import load_series, run_backtest


class TestInseeTimeSeries(unittest.TestCase):
    def test_series_integrity(self) -> None:
        dates, values = load_series()
        self.assertEqual(len(dates), 289)
        self.assertEqual(dates[0], "1999-01-01")
        self.assertEqual(dates[-1], "2023-01-01")
        self.assertTrue(all(v > 0 for v in values))

    def test_seasonality_peak_in_december(self) -> None:
        res = run_backtest(horizon=24)
        indices = res["seasonal_indices_m1_to_m12"]
        self.assertEqual(len(indices), 12)
        # Décembre (index 11) est historiquement le pic saisonnier annuel
        self.assertEqual(indices.index(max(indices)), 11)

    def test_holt_winters_beats_naive_baseline(self) -> None:
        res = run_backtest(horizon=24)
        m = res["backtest_metrics"]
        self.assertLess(
            m["Holt-Winters Multiplicative"]["rmse"],
            m["Seasonal Naive (t-12)"]["rmse"],
        )
        self.assertLess(m["Holt-Winters Multiplicative"]["mape_pct"], 8.0)
        self.assertEqual(len(res["forecast_next_12_months"]), 12)


if __name__ == "__main__":
    unittest.main()
