"""Modélisation SARIMA & Holt-Winters avec statsmodels sur la série mensuelle INSEE.

Compare sur les 24 derniers mois (backtesting strict) :
- Baseline naïve saisonnière,
- Holt-Winters multiplicatif (`ExponentialSmoothing`),
- SARIMA(p,d,q)(P,D,Q,12) sélectionné par AIC avec test de stationnarité ADF
  et diagnostics de résidus (Ljung-Box).
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

from src.forecasting_local import DEFAULT_CSV, compute_metrics, seasonal_naive_forecast


def run_sarima_benchmark(csv_path: Path = DEFAULT_CSV, horizon: int = 24) -> dict:
    import numpy as np
    import pandas as pd
    from statsmodels.stats.diagnostic import acorr_ljungbox
    from statsmodels.tsa.holtwinters import ExponentialSmoothing
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    from statsmodels.tsa.stattools import adfuller

    warnings.filterwarnings("ignore")

    df = pd.read_csv(csv_path, parse_dates=["date"]).set_index("date").asfreq("MS")
    y = df["ca_index"]
    train, test = y.iloc[:-horizon], y.iloc[-horizon:]

    # 1. Test de stationnarité ADF (série brute vs log-différenciée)
    adf_raw = adfuller(train)
    adf_diff = adfuller(np.log(train).diff().diff(12).dropna())

    # 2. Holt-Winters multiplicatif
    hw_fit = ExponentialSmoothing(
        train, trend="add", seasonal="mul", seasonal_periods=12
    ).fit(optimized=True)
    hw_pred = hw_fit.forecast(horizon).tolist()

    # 3. Sélection SARIMA sur log(y) pour stabiliser la variance multiplicative
    candidates = [
        ((1, 1, 1), (1, 1, 1, 12)),
        ((1, 1, 2), (1, 1, 1, 12)),
        ((0, 1, 1), (0, 1, 1, 12)),
        ((2, 1, 1), (0, 1, 1, 12)),
    ]
    best_aic, best_spec, best_fit = float("inf"), None, None
    for order, s_order in candidates:
        fit = SARIMAX(
            np.log(train), order=order, seasonal_order=s_order,
            enforce_stationarity=False, enforce_invertibility=False
        ).fit(disp=False)
        if fit.aic < best_aic:
            best_aic, best_spec, best_fit = float(fit.aic), (order, s_order), fit

    sarima_pred = np.exp(best_fit.forecast(horizon)).tolist()
    lb_pvalue = float(acorr_ljungbox(best_fit.resid.dropna(), lags=[12], return_df=True)["lb_pvalue"].iloc[0])

    naive_pred = seasonal_naive_forecast(train.tolist(), horizon)
    y_true = test.tolist()

    report = {
        "adf_raw_pvalue": round(float(adf_raw[1]), 6),
        "adf_log_diff1_diff12_pvalue": round(float(adf_diff[1]), 6),
        "best_sarima_spec": {"order": best_spec[0], "seasonal_order": best_spec[1], "aic": round(best_aic, 2)},
        "ljung_box_lag12_pvalue": round(lb_pvalue, 4),
        "backtest_24m": {
            "Seasonal Naive": compute_metrics(y_true, naive_pred),
            "Holt-Winters Multiplicative": compute_metrics(y_true, hw_pred),
            "Log-SARIMA": compute_metrics(y_true, sarima_pred),
        },
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return report


if __name__ == "__main__":
    run_sarima_benchmark()
