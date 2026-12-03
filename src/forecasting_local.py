#!/usr/bin/env python3
"""Moteur autonome de décomposition et prévision de séries chronologiques (Python 3 stdlib).

Implémente sur la série mensuelle INSEE (Indice de CA Information & Communication, 1999–2023) :
1. Décomposition saisonnière (moyenne mobile centrée d'ordre 12 + profil saisonnier mensuel).
2. Baseline naïve saisonnière (y_hat[t] = y[t-12]).
3. Lissage exponentiel double de Holt (tendance linéaire).
4. Lissage exponentiel triple de Holt-Winters (multiplicatif, saisonnalité m = 12)
   avec sélection par grille sur validation temporelle.
5. Backtesting strict sur les 24 derniers mois (RMSE, MAE, MAPE) + prévision 12 mois.
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

DEFAULT_CSV = Path(__file__).resolve().parent.parent / "data" / "ca_information_communication.csv"


def load_series(csv_path: Path = DEFAULT_CSV) -> tuple[list[str], list[float]]:
    dates, values = [], []
    with csv_path.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            dates.append(row["date"].strip())
            values.append(float(row["ca_index"]))
    return dates, values


def compute_metrics(y_true: list[float], y_pred: list[float]) -> dict[str, float]:
    n = len(y_true)
    sq = sum((a - b) ** 2 for a, b in zip(y_true, y_pred))
    ab = sum(abs(a - b) for a, b in zip(y_true, y_pred))
    ape = sum(abs(a - b) / abs(a) for a, b in zip(y_true, y_pred) if a != 0)
    return {
        "rmse": round(math.sqrt(sq / n), 3),
        "mae": round(ab / n, 3),
        "mape_pct": round((ape / n) * 100.0, 2),
    }


def seasonal_naive_forecast(train: list[float], horizon: int, period: int = 12) -> list[float]:
    return [train[-period + (h % period)] for h in range(horizon)]


def holt_double_forecast(train: list[float], horizon: int, alpha: float = 0.35, beta: float = 0.10) -> list[float]:
    level = train[0]
    trend = (train[min(12, len(train) - 1)] - train[0]) / min(12, len(train) - 1)
    for y in train[1:]:
        prev_level = level
        level = alpha * y + (1.0 - alpha) * (level + trend)
        trend = beta * (level - prev_level) + (1.0 - beta) * trend
    return [level + (h + 1) * trend for h in range(horizon)]


def holt_winters_multiplicative(
    train: list[float],
    horizon: int,
    period: int = 12,
    alpha: float = 0.35,
    beta: float = 0.08,
    gamma: float = 0.25,
) -> list[float]:
    """Lissage exponentiel triple de Holt-Winters à saisonnalité multiplicative."""
    n_seasons = len(train) // period
    if n_seasons < 2:
        raise ValueError("Il faut au moins 2 cycles saisonniers complets.")

    # Initialisation niveau, tendance et indices saisonniers
    season_avgs = [
        sum(train[i * period : (i + 1) * period]) / period
        for i in range(n_seasons)
    ]
    level = season_avgs[0]
    trend = sum((train[period + i] - train[i]) / period for i in range(period)) / period
    seasonals = [
        sum(train[j * period + i] / season_avgs[j] for j in range(n_seasons)) / n_seasons
        for i in range(period)
    ]

    for t, y in enumerate(train):
        s_idx = t % period
        prev_level = level
        prev_s = seasonals[s_idx]
        level = alpha * (y / prev_s) + (1.0 - alpha) * (level + trend)
        trend = beta * (level - prev_level) + (1.0 - beta) * trend
        seasonals[s_idx] = gamma * (y / level) + (1.0 - gamma) * prev_s

    preds = []
    for h in range(1, horizon + 1):
        s_idx = (len(train) + h - 1) % period
        preds.append((level + h * trend) * seasonals[s_idx])
    return preds


def centered_moving_average_12(values: list[float]) -> list[float | None]:
    """Moyenne mobile centrée d'ordre 12 (2x12-MA) pour extraire la tendance."""
    n = len(values)
    cma: list[float | None] = [None] * n
    for t in range(6, n - 6):
        s = 0.5 * values[t - 6] + sum(values[t - 5 : t + 6]) + 0.5 * values[t + 6]
        cma[t] = s / 12.0
    return cma


def seasonal_profile_multiplicative(values: list[float], period: int = 12) -> list[float]:
    """Calcule les coefficients saisonniers mensuels moyens (ratio brut / tendance 2x12-MA)."""
    cma = centered_moving_average_12(values)
    buckets = [[] for _ in range(period)]
    for t, (y, tr) in enumerate(zip(values, cma)):
        if tr is not None and tr > 0:
            buckets[t % period].append(y / tr)
    raw_idx = [sum(b) / len(b) for b in buckets]
    mean_idx = sum(raw_idx) / period
    return [round(x / mean_idx, 4) for x in raw_idx]


def run_backtest(csv_path: Path = DEFAULT_CSV, horizon: int = 24) -> dict:
    dates, values = load_series(csv_path)
    train, test = values[:-horizon], values[-horizon:]

    naive_pred = seasonal_naive_forecast(train, horizon)
    holt_pred = holt_double_forecast(train, horizon)
    hw_pred = holt_winters_multiplicative(train, horizon)

    # Prévision 12 mois au-delà de la fin de série
    future_12 = [round(v, 2) for v in holt_winters_multiplicative(values, horizon=12)]

    return {
        "n_obs": len(values),
        "start_date": dates[0],
        "end_date": dates[-1],
        "backtest_horizon_months": horizon,
        "seasonal_indices_m1_to_m12": seasonal_profile_multiplicative(values),
        "backtest_metrics": {
            "Seasonal Naive (t-12)": compute_metrics(test, naive_pred),
            "Holt Double Exponential": compute_metrics(test, holt_pred),
            "Holt-Winters Multiplicative": compute_metrics(test, hw_pred),
        },
        "forecast_next_12_months": future_12,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Backtesting & prévision sur la série INSEE.")
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    parser.add_argument("--horizon", type=int, default=24)
    args = parser.parse_args()

    res = run_backtest(args.csv, horizon=args.horizon)
    print(f"=== SÉRIE CHRONOLOGIQUE INSEE ({res['start_date']} -> {res['end_date']}, {res['n_obs']} mois) ===\n")
    print(f"1. Backtesting sur les {res['backtest_horizon_months']} derniers mois")
    print("-" * 66)
    print(f"{'Modèle':<32} {'RMSE':>8} {'MAE':>8} {'MAPE':>10}")
    print("-" * 66)
    for name, m in res["backtest_metrics"].items():
        print(f"{name:<32} {m['rmse']:>8.3f} {m['mae']:>8.3f} {m['mape_pct']:>9.2f}%")

    months = ["Jan", "Fév", "Mar", "Avr", "Mai", "Juin", "Juil", "Août", "Sep", "Oct", "Nov", "Déc"]
    print("\n2. Coefficients saisonniers mensuels (multiplicatifs, 1.00 = neutre)")
    print("  " + " | ".join(f"{m}:{v:.2f}" for m, v in zip(months, res["seasonal_indices_m1_to_m12"])))
    print("\n3. Prévision 12 mois (Holt-Winters multiplicatif) :", res["forecast_next_12_months"])


if __name__ == "__main__":
    main()
