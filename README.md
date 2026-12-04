# Prévision de Séries Chronologiques — Indice de Chiffre d'Affaires INSEE (1999–2023)

<!-- PORTFOLIO-HIGHLIGHTS:START -->
[![CI](https://github.com/Samy023-Data/insee-time-series-forecasting/actions/workflows/ci.yml/badge.svg)](https://github.com/Samy023-Data/insee-time-series-forecasting/actions/workflows/ci.yml) ![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white) ![statsmodels](https://img.shields.io/badge/statsmodels-SARIMA%20%2F%20Holt--Winters-1F77B4) ![Pytest](https://img.shields.io/badge/Tests-Pytest-0A9EDC?logo=pytest&logoColor=white)

## Chiffres clés & Benchmark de prévision (hold-out 24 mois)

| Indicateur / Modèle | Résultat mesuré |
|---|---|
| **Série officielle INSEE** | **289 observations mensuelles** (`1999-01` → `2023-01`) |
| **Saisonnalité multiplicative** | Pic systématique en **décembre** (`×1,223`, +22,3 %) · Creux en **août** (`×0,924`, −7,6 %) |
| **Holt-Winters Multiplicatif** *(horizon 24 mois)* | **RMSE = 14,56** · **MAE = 13,08** · **MAPE = 9,15 %** |
| **Log-SARIMA(1,1,1)(1,1,1)[12]** *(horizon 24 mois)* | **RMSE = 13,39** · **MAE = 11,93** · **MAPE = 8,30 %** *(meilleur modèle, −8,0 % de RMSE)* |

## Aperçu visuel (Décomposition & Prévisions 24 mois)

![Décomposition multiplicative de la série INSEE](images/decomposition_insee.png)

> **Ce que ce graphique prouve :** La série INSEE présente une tendance haussière marquée couplée à une saisonnalité dont l'amplitude croît avec le niveau de la série (modèle multiplicatif justifié). **Conclusion :** Le secteur *Information & Communication* enregistre un pic récurrent en **décembre (`×1,223`)** et un creux en **août (`×0,924`)**, rendant indispensable une transformation logarithmique et une différenciation saisonnière (`s = 12`).

![Comparaison des prévisions Holt-Winters vs Log-SARIMA](images/forecast_comparison.png)

> **Ce que ce graphique prouve :** Évaluation hors-échantillon (*hold-out* sur les 24 derniers mois) de deux familles de modèles classiques de prévision. **Conclusion :** **Log-SARIMA(1,1,1)(1,1,1)[12]** surpasse Holt-Winters multiplicatif (**MAPE 8,30 %** vs 9,15 %, **RMSE 13,39** vs 14,56, soit **−8,0 % d'erreur**) tout en fournissant un intervalle de confiance à 95 % qui encadre bien les pics de fin d'année.
<!-- PORTFOLIO-HIGHLIGHTS:END -->


Analyse et prévision de la série économique mensuelle officielle **INSEE** (*Indice de chiffre d'affaires dans le secteur Information et Communication*, **289 mois** de janvier 1999 à janvier 2023), comparant décomposition saisonnière, lissage exponentiel de **Holt-Winters multiplicatif** et modélisation **Log-SARIMA**.

---

## 1. Démarche analytique

```mermaid
flowchart LR
    DATA["Série mensuelle INSEE<br/>289 mois (1999–2023)"] --> DEC["Décomposition<br/>Tendance 2x12-MA +<br/>Saisonnalité multiplicative"]
    DEC --> STAT["Stationnarité<br/>Test ADF + log(y)<br/>Différenciations (1, 12)"]
    STAT --> BT["Backtesting strict<br/>Train : 265 mois<br/>Test : 24 derniers mois"]
    BT --> MOD["Benchmark Modèles<br/>• Naïf saisonnier (t-12)<br/>• Holt Double<br/>• Holt-Winters Multiplicatif<br/>• Log-SARIMA(p,d,q)(P,D,Q,12)"]
    MOD --> FC["Prévision 12 mois<br/>+ IC 95 % & Ljung-Box"]
```

---

## 2. Résultats vérifiés du Backtesting (24 derniers mois)

Exécutés sur `data/ca_information_communication.csv` via `python3 src/forecasting_local.py` :

| Modèle | RMSE | MAE | MAPE |
| :--- | :-: | :-: | :-: |
| **Baseline naïve saisonnière (`t - 12`)** | 19.787 | 18.264 | 12.91 % |
| **Lissage exponentiel double (Holt)** | 19.697 | 17.97 | 13.22 % |
| **Holt-Winters Multiplicatif (m = 12)** | **8.453** | **6.966** | **4.77 %** |

### Saisonnalité détectée
La décomposition par moyenne mobile centrée `2x12-MA` confirme une **saisonnalité trimestrielle et annuelle marquée** avec des pics récurrents en **mars, juin, septembre** et un **pic annuel majeur en décembre** (coefficient multiplicatif ≈ `1.22`), ainsi qu'une amplitude croissante justifiant le schéma multiplicatif.

---

## 3. Structure du dépôt

```text
insee-time-series-forecasting/
├── .github/workflows/ci.yml                  # CI GitHub Actions (tests & backtest auto)
├── data/ca_information_communication.csv     # Série INSEE nettoyée (289 mois, ISO UTF-8)
├── notebooks/insee_time_series_forecasting.ipynb # Notebook complet Colab-ready (ADF, ACF/PACF, SARIMA)
├── src/
│   ├── forecasting_local.py                  # Moteur autonome Python 3 (Holt-Winters + Backtest)
│   └── train_sarima.py                       # Benchmark statsmodels (Holt-Winters vs Log-SARIMA)
├── tests/test_forecasting.py                 # Tests unitaires (unittest)
├── Makefile
├── requirements.txt
└── .gitignore
```

## 4. Exécution rapide

```bash
# Backtesting & prévision autonomes (0 dépendance externe)
python3 src/forecasting_local.py
python3 -m unittest discover -s tests -v

# Benchmark complet statsmodels (SARIMA + Ljung-Box) & Notebook
pip install -r requirements.txt
python3 -m src.train_sarima
jupyter notebook notebooks/insee_time_series_forecasting.ipynb
```
