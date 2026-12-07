# GridShift: Explainable 24-Hour ERCOT Load Forecasting

GridShift is a weather-aware electricity-load forecasting project for the ERCOT grid. It combines **direct 24-hour forecasting**, **model explainability**, and a **weather what-if simulator** in a Python package and Streamlit dashboard.

> **Project results are reported from the GridShift implementation.** They are separate from the results in the upstream CNN-LSTM research repository on which the initial project was based.

## At a glance

- **Forecast target:** hourly ERCOT system load, 1–24 hours ahead
- **Dataset:** 61,368 hourly records from 2018-01-01 to 2025-01-01
- **Inputs:** historical demand, station-averaged weather, calendar variables and forecast horizon
- **Features:** 30 engineered features
- **Models:** Ridge Regression, LightGBM and CNN-LSTM-Attention
- **Evaluation:** chronological 2024 test period, shared forecast origins, pooled and horizon-wise metrics, and daily peak metrics
- **Analysis:** SHAP, permutation importance, PDP, ALE, coefficient analysis and weather sensitivity
- **Interface:** four-page Streamlit dashboard with forecast replay, scenario simulation and model insights

## Main findings

The final evaluation contains **69,144 origin–horizon prediction rows per model** (2,881 test origins × 24 forecast hours). Since forecast origins are three hours apart and each forecast covers 24 hours, the windows overlap; these rows are not 69,144 unique timestamps or independent observations.

| Metric | Ridge Regression | LightGBM | CNN-LSTM-Attention |
|---|---:|---:|---:|
| MAE (MW) | 2,385.28 | 3,209.68 | **2,279.05** |
| RMSE (MW) | **3,057.10** | 3,797.71 | 3,493.90 |
| MAPE (%) | 4.47 | 6.01 | **4.10** |
| R² | **0.9154** | 0.8694 | 0.8894 |
| Peak MAE (MW) | **2,712.00** | 3,727.17 | 2,781.34 |
| Peak bias (MW) | -2,027.49 | -3,458.85 | -2,437.52 |
| Peak MAPE (%) | 4.32 | 5.99 | 4.37 |

**Interpretation:** CNN-LSTM-Attention has the lowest overall MAE and MAPE, while Ridge has the lowest RMSE, highest R², lowest peak MAE and peak bias closest to zero. Ridge was selected as the primary model because of its balanced error profile, large-error robustness and interpretability—not because it wins every metric. All three models under-predict daily peaks on average.

## What the system does

1. **Prepares the data:** aligns hourly ERCOT load and weather, validates units, applies explicit missing-data rules and creates chronological splits.
2. **Builds features:** creates 30 demand, weather-derived, calendar and horizon features through a shared feature pipeline.
3. **Trains and compares models:** evaluates Ridge, LightGBM and CNN-LSTM-Attention using the same eligible forecast origins.
4. **Explains model behaviour:** uses complementary global and local interpretation methods, with explicit cautions around correlated inputs and non-causal interpretation.
5. **Simulates weather scenarios:** modifies selected weather variables over selected forecast hours, recomputes dependent features, and compares baseline and scenario forecasts.
6. **Presents results:** provides a Streamlit dashboard with Overview, 24-hour forecast, Scenario simulator and Model insights pages.

## Forecasting and evaluation protocol

At forecast origin \(T\), the system predicts load for \(T+1, T+2, \ldots, T+24\). Forecast origins are sampled every three hours. The chronological split uses training data before 2023, validation data in 2023, and the 2024 period for final testing. Scaling is fitted on training data only, and all models are evaluated on a common set of valid origins.

Metrics are calculated over pooled origin–horizon rows. Horizon-wise metrics are also calculated independently for each lead time from 1 to 24 hours. Peak metrics compare the maximum predicted and actual demand within each 24-hour forecast window. Because windows overlap, pooled scores are descriptive and the prediction rows are autocorrelated.

## Feature engineering

The 30-feature representation is organised into four groups:

- **Demand history (9):** origin load, recent lags, rolling 24-hour mean/maximum/minimum, and daily/weekly lags.
- **Weather (11):** temperature, relative humidity, wind, precipitation, apparent temperature (feels-like), cooling/heating degree measures, trailing temperature extremes/change and six-hour precipitation accumulation.
- **Calendar (9):** hour, weekday, month, weekend/holiday flags and cyclical encodings.
- **Forecast horizon (1):** lead time from 1 to 24.

The same feature-generation path is used for model inputs and weather-scenario recomputation, reducing training/simulation inconsistencies. See [GRIDSHIFT_README.md](GRIDSHIFT_README.md) for implementation details, units, missing-data policy and run commands.

## Explainability findings

The explainability analyses indicate that **demand history is the dominant source of model information**. Among weather inputs, temperature-related features are the most influential. The estimated temperature response is broadly U-shaped and varies by season.

These are explanations of fitted model behaviour, not evidence that a feature causes demand changes. Temperature, feels-like, degree-day and trailing-temperature variables are correlated, so individual feature attributions can divide shared information. Grouped explanations are therefore important when interpreting weather effects.

## Weather scenario simulator

The simulator supports weather perturbations over a selected forecast-hour window, including temperature and humidity offsets and wind/precipitation scaling or precipitation additions. It recomputes dependent weather features using the same feature functions used by the forecasting pipeline and compares the resulting 24-hour forecast with the baseline.

The simulator provides **model-based what-if estimates**, not causal estimates. It does not retrain the model.

## Important limitations

- **Observed future weather is used as a proxy for weather forecasts** in the historical replay evaluation. The reported accuracy is therefore optimistic relative to a live operational setting with imperfect weather forecasts.
- Forecast windows overlap (three-hour origin stride, 24-hour horizon); pooled prediction rows are not independent.
- The processed weather data contains upstream interpolation that cannot be fully identified or reversed from the processed CSV.
- All models under-predict daily peaks on average.
- The scenario simulator is not a causal model, and the reported analyses do not establish causal weather effects.
- Real-time data ingestion, probabilistic forecasting and production deployment are outside the current project scope.

## Repository layout

```text
gridshift/                 Core data, features, models, metrics, explainability and simulator modules
scripts/                   Data preparation, model training and explainability entry points
tests/                     Automated tests
artifacts/                 Generated datasets, models, metrics and analysis outputs (created locally)
streamlit_app.py           Main four-page Streamlit dashboard
app.py                     Legacy upstream app; not the main GridShift dashboard
GRIDSHIFT_README.md        Detailed setup, run guide, data policy and methodology notes
PROGRESS.md                Implementation status and verification notes
CHANGELOG.md               Data-handling and audit revision notes
```

## Run locally

Use Python 3.10–3.12. The ERCOT data and generated model artifacts may need to be supplied/generated locally; raw datasets are not necessarily included in the repository.

```bash
# Create and activate a virtual environment
python -m venv .venv

# Windows PowerShell
.venv\\Scripts\\Activate.ps1

# macOS / Linux
source .venv/bin/activate

# Install dependencies
pip install -r requirements-gridshift.txt

# Run tests
python -m pytest tests -q

# Prepare data, train models and generate explainability outputs
python scripts/01_prepare_data.py
python scripts/02_train_models.py
python scripts/02_train_models.py --deep       # optional CNN-LSTM-Attention training
python scripts/03_explain.py --quick           # quick analysis pass
python scripts/03_explain.py                   # full analysis pass

# Launch the dashboard
streamlit run streamlit_app.py
```

See [GRIDSHIFT_README.md](GRIDSHIFT_README.md) for configuration paths, dataset expectations, detailed preprocessing rules and the full workflow.

## Team and contributions

- **Aditya Jain:** feature engineering across demand, weather, calendar and horizon inputs; leakage prevention and consistency between training and scenario simulation; development, training, evaluation and integration of the CNN-LSTM-Attention model.
- **Yash Sharma:** explainability analyses, weather sensitivity analysis, contributions to the scenario simulator, and Streamlit dashboard/visualisations.
- **Aryama Swadha:** data ingestion and engineering, timestamp alignment, missing-data handling and chronological splitting; Ridge Regression and LightGBM implementation, evaluation and comparison.

System integration, testing, and interpretation/presentation of results were shared responsibilities.

## Background and attribution

GridShift began from the open-source [hybrid multiscale attention CNN-LSTM load forecasting repository](https://github.com/sajibdebnath/hybrid-multiscale-attn-cnn-lstm-load-forecasting). The upstream project and its published metrics are not the results reported here. GridShift reworked the pipeline for direct 24-hour forecasting, chronological evaluation, train-only scaling, explicit missing-data handling, comparable model evaluation, explainability and scenario simulation. Refer to the upstream repository and its authors when using the original architecture or code.

## Detailed documentation

- [Results, methodology and findings](docs/RESULTS_AND_FINDINGS.md)
- [Detailed run guide and data audit](GRIDSHIFT_README.md)
- [Implementation progress](PROGRESS.md)
- [Changelog](CHANGELOG.md)

---
