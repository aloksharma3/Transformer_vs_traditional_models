# Energy Demand Forecasting: Foundation Model vs Traditional on Real Grid Data

**SARIMAX vs XGBoost vs LSTM vs Chronos-2 on CAISO electricity demand data**

![Results](linkedin_results.png)

## Experiment

A new time series foundation model drops almost every month — Chronos-2, TimesFM, MOIRAI-2, Lag-Llama, TimeGEN. I wanted to test them against the models actually used in industry.

**Dataset:** [CAISO Renewable Energy and Electricity Demand](https://data.mendeley.com/datasets/fdfftr3tc2/1) — Real grid operator data, 5-minute intervals → resampled to daily

**Forecast Horizon:** 7-day-ahead daily net demand (aligns with day-ahead market planning)

**Evaluation:** 15 rolling windows × 7 days = 105 predictions | GIFT-Eval metrics (MASE, CRPS)

## Results

| Model | MAPE (%) | RMSE (MW) | MAE (MW) | MASE | CRPS |
|-------|----------|-----------|----------|------|------|
| **Chronos-2 (zero-shot)** | **5.58** | **1332.92** | **1026.85** | **0.4454** | **658.64** |
| XGBoost (25+ features) | 6.52 | 1448.03 | 1185.64 | 0.5143 | 1185.64 |
| SARIMAX (expanding) | 7.85 | 1972.62 | 1513.27 | 0.6565 | 1513.27 |
| LSTM (encoder-decoder) | 10.29 | 2285.87 | 1836.05 | 0.7965 | 1836.05 |

All four models beat the weekly naive baseline (MASE < 1). Chronos-2 beat it by 55%.

## Fairness Audit

Building the models wasn't the hard part — making the comparison fair was. Five issues were identified and fixed:

1. **Target leakage:** XGBoost had solar_prod, wind_prod, DHI, DNI as features — components/proxies of the target (net_demand = demand − solar − wind). Removed with runtime assertions.
2. **Horizon leakage:** Short lag features (lag_1 through lag_6) gave XGBoost access to actuals inside the 7-day forecast window. Enforced: all lags ≥ forecast horizon.
3. **Context asymmetry (SARIMAX):** SARIMAX was frozen at training end while Chronos-2 got expanding context. Fixed: SARIMAX appends revealed actuals each window via `append(refit=False)`.
4. **Information asymmetry (LSTM):** LSTM had no future weather while SARIMAX, XGBoost, and Chronos-2 all did. Fixed: custom encoder-decoder architecture concatenates 7-day weather forecast (temperature, GHI) with LSTM hidden state.
5. **Evaluation depth:** Initial evaluation used 7 test data points. Expanded to 105 predictions across 15 non-overlapping rolling windows.

| Model | Info Boundary | Forecast Method | Features at Prediction Time |
|-------|--------------|----------------|-----------------------------|
| SARIMAX | Expanding (append) | Autoregressive | Future temp, GHI (exog) |
| XGBoost | End of validation | Direct (lags ≥ 7) | Future temp, GHI, CDD/HDD — NO solar/wind/dhi/dni |
| LSTM | Expanding (context) | Direct multi-step | Future temp, GHI (concat with hidden state) |
| Chronos-2 | Expanding (context) | Direct multi-step | Future temp, GHI (covariates) |

## Key Files

| File | Description |
|------|-------------|
| `energy_demand_forecasting_exp.ipynb` | Full experiment notebook (GPU-optimized) |
| `requirements.txt` | Python dependencies |
| `results_summary.csv` | Final metrics for all models |
| `linkedin_results.png` | Results visualization |
| `xgboost_feature_importance.png` | XGBoost top 15 features |
| `eda_demand_patterns.png` | Exploratory data analysis plots |

## Setup

```bash
pip install -r requirements.txt
```

**GPU required** for LSTM (PyTorch) and Chronos-2. See `requirements.txt` for CUDA setup instructions.

**Dataset:** Download [Database.csv](https://data.mendeley.com/datasets/fdfftr3tc2/1) and place in the same directory as the notebook.

## Author

**Alok Sharma** | MS Applied Machine Intelligence, Northeastern University

Built with 6 years of industrial OT/IT experience at Schneider Electric and L&T — bridging operational technology domain depth with modern AI/ML.
