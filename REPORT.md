# AgentWeather — Project Report

**City:** Lahore, Pakistan (`31.5204°N, 74.3587°E`)  
**Forecast Horizon:** 24 hours ahead (hourly cadence)  
**Metrics Predicted:** AQI, Temperature (°C), Precipitation (mm + Rain Probability), Humidity (%), UV Index, Wind Speed (m/s) & Wind Direction (°)

---

## 1. Data Sources & Multi-Source Fusion

| Source | Live Data | Historical Backfill | Role in Fusion |
| :--- | :--- | :--- | :--- |
| **OpenWeather** (`/weather`, `/air_pollution`) | Temp, Humidity, Wind, Precip, PM2.5, PM10, NO₂, O₃ | — | Averaged with Open-Meteo for weather; priority PM2.5 (µg/m³) fallback for AQI |
| **AQICN** (`/feed/lahore/`) | Station AQI, PM2.5/PM10 sub-indices | — | Primary live AQI source |
| **Open-Meteo** (Forecast + ERA5 Archive + Air Quality API) | Temp, Humidity, Wind, Precip, UV Index | 60-day hourly Weather + US AQI + PM2.5 + UV Index | Averaged weather, primary UV source, and full historical backfill |

- **Time Alignment:** Every live observation is floored to the current UTC hour (`HH:00:00Z`), fused into one record per timestamp, and stored in two Hopsworks Feature Groups: `raw_observations` (source-specific raw columns preserved) and `weather_features` (fused, imputed, engineered features + 24h-ahead `target_*` columns).
- **Target Shifting:** Targets are created via `shift(-24)`. The newest 24 hourly rows have `NaN` targets and are used strictly for live forecasting (never training).

---

## 2. Imputation Strategy

Implemented in `src/features/imputation.py`:
1. Deduplicate timestamps and enforce a strict 1-hour UTC grid (`resample("1h").asfreq()`) so API outages become explicit missing rows.
2. Flag any row with missing core metrics via `was_imputed = 1`.
3. **Short gaps (≤ 3 hours):** Time-based linear interpolation (`interpolate(method="time", limit=3)`).
4. **Medium gaps (≤ 6 hours):** Forward fill (`ffill(limit=6)`).
5. **Remaining gaps:** Column median (fallback `0.0` if an entire column is empty).
6. **Circular `wind_direction`:** Forward-fill then back-fill modulo `360°`, then encoded as `wind_dir_sin` and `wind_dir_cos`.
7. **Consistency:** `rain_flag` is recomputed as `(precipitation > 0.1).astype(int)` after imputation.

---

## 3. Exploratory Data Analysis (60-Day Lahore Dataset)

Analyzed `1,441` hourly observations (`2026-10-07` to `2026-12-06`, `0` imputed rows, `38` rain hours / `2.64%`):

| Metric | Mean | Std | Min | Max | IQR Outliers |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **AQI (US)** | 185.95 | 49.06 | 80.00 | 357.00 | 51 |
| **Temperature (°C)** | 21.49 | 4.61 | 11.10 | 32.50 | 0 |
| **Precipitation (mm)** | 0.02 | 0.18 | 0.00 | 4.20 | 57 |
| **Humidity (%)** | 69.45 | 15.49 | 31.00 | 100.00 | 0 |
| **UV Index** | 0.83 | 1.37 | 0.00 | 6.05 | 143 |
| **Wind Speed (m/s)** | 1.18 | 0.68 | 0.00 | 4.82 | 52 |

Key EDA findings:
- **Strong diurnal cycles** in temperature, humidity, and UV index motivated cyclic time features (`hour_sin`, `hour_cos`) and 6h/24h rolling averages.
- **Seasonal transition (Oct → Dec):** Lahore transitions from warm autumn to cool winter smog, causing a sharp upward shift in AQI (`>300` spikes) and humidity in the final 20% validation window.

---

## 4. Model Choices & Validation Benchmarks

Chronological 80/20 split (`train = 1,114`, `val = 279`, `41` engineered features), comparing **3 model families** — Statistical (**SARIMAX**), Classical ML (**Ridge**, **Random Forest**), and Deep Learning (**PyTorch LSTM**, 24h sequence window) — against the **Naive 24h-ago Baseline**:

| Metric | Champion Model | Family | Val RMSE | Naive 24h RMSE | Improvement | MAE | R² |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **temperature** | `random_forest` | Classical ML | **0.8473** | 0.8862 | **+4.4%** | 0.6139 | **0.9415** |
| **precipitation** | `lstm` | Deep Learning | **0.1012** | 0.1344 | **+24.7%** | 0.0244 | 0.0160 |
| **uv_index** | `random_forest` | Classical ML | **0.3390** | 0.3435 | **+1.3%** | 0.1478 | **0.8793** |
| **wind_dir_sin** | `sarimax` | Statistical | **0.7330** | 0.9154 | **+19.9%** | 0.6550 | -0.1693 |
| **wind_dir_cos** | `ridge` | Classical ML | **0.5744** | 0.7184 | **+20.0%** | 0.4653 | 0.1548 |
| **rain_probability** | `random_forest_classifier` | Classical ML | **0.2014** | 0.2074 | **+2.9%** | — | — |
| **aqi** | `ridge` | Classical ML | 46.0233 | 42.0270 | -9.5% | 37.6269 | -0.1670 |
| **humidity** | `random_forest` | Classical ML | 9.8828 | 6.4818 | -52.5% | 7.8253 | 0.5614 |
| **wind_speed** | `ridge` | Classical ML | 0.6026 | 0.5874 | -2.6% | 0.4861 | -0.2525 |

- **Wind Direction Circular MAE:** `61.68°`.
- **Champion/Challenger Registry:** Models are saved to `models/registry/` and uploaded to **Hopsworks Model Registry** only when validation RMSE strictly improves over the existing champion.
- **Explainability:** SHAP (`TreeExplainer` / `LinearExplainer`) artifacts are generated per metric (`artifacts/shap/shap_*.png` and `shap_importance.json`) and surfaced in the dashboard.

---

## 5. Issues Encountered & Fixes

1. **ERA5 Historical Archive Lag (2–5 days):** Open-Meteo's ERA5 archive lags real time by 2–5 days, which would leave gaps at the end of a backfill. **Fix:** Added `fetch_open_meteo_recent(past_days=5)` to seamlessly patch recent hours up to the exact current UTC hour.
2. **AQICN PM2.5 Sub-Index vs Concentration Mismatch:** AQICN's `iaqi.pm25.v` returns an AQI sub-index (0–500), whereas OpenWeather/Open-Meteo return concentration in µg/m³. Mixing them corrupted PM2.5→AQI fallback conversions. **Fix:** Separated concentration (`ow_pm25` → `om_pm25`) from AQICN sub-index and applied US EPA breakpoint conversion only on true µg/m³ values.
3. **Seasonal Regime Shift on AQI & Humidity:** In Lahore's Oct→Dec transition, winter smog spikes and morning fog caused tree/linear models trained on October data to lag behind sudden December AQI/humidity shifts. **Fix:** Automated daily retraining + Drift Agent triggers allow models to adapt continuously as winter observations accumulate.
4. **Dependency Compatibility (`pandas 3.x` vs `hopsworks`):** `hopsworks==5.2.3` requires `pandas==2.3.3` and `hopsworks[python]` extras (`pyiceberg`, `confluent-kafka`). **Fix:** Pinned `hopsworks[python]==5.2.3` and `pandas==2.3.3` in `requirements.txt` and configured `time_travel_format="ICEBERG"` for all Hopsworks Feature Groups.
5. **Groq Model Deprecation & Reasoning Token Budget:** `agent_failure_logs` caught an HTTP 404 when `llama-3.3-70b-versatile` was unavailable on Groq, and an empty-content response when `openai/gpt-oss-20b` exhausted `max_tokens=500` on internal reasoning tokens. **Fix:** Switched default `GROQ_MODEL` to `openai/gpt-oss-20b` with `max_tokens=1500` and `reasoning_effort="low"`, verified live (`SOURCE: llm`).
6. **Hopsworks Arrow Flight Transient Timeouts:** Repeated logins inside the 4-node agent graph caused slowdowns and a Flight timeout on duplicate reads. **Fix:** Added session caching in `src/features/store.py` and per-run feature caching with local CSV fallback in `src/agents/graph.py`.

---

## 6. Agentic Layer Performance & Monitoring

All 4 agents run inside a single **LangGraph `StateGraph`** (`src/agents/graph.py`) sharing state persisted via the **Forecast Ledger**:

- **Forecast Agent:** Loads champion models for all 6 metrics (+ rain probability + circular wind direction), generates 24h-ahead forecasts, and logs every prediction to `forecast_ledger`.
- **Alert Agent:** Evaluates fixed hazard thresholds across all 6 metrics and generates audience-specific advisories for **General Public**, **Sensitive Groups**, and **Outdoor Workers**. Verified `6/6` hazard rules trigger accurately across extreme synthetic scenarios.
- **Weather Report Agent:** Produces a cohesive news-style weather report daily and whenever a new alert fires, persisted to `weather_reports`.
- **Drift Agent:** Evaluates both **Data Drift** (standardized mean shift `|μ_live - μ_ref| / σ_ref > 2.5`) and **Model Drift** (`recent_rmse / val_rmse > 1.35`). In verification on the Lahore dataset, the Drift Agent detected **model drift on `temperature`** (`ratio = 1.8869 > 1.35`), logged all 12 checks to `drift_logs`, and emitted `action_taken = retrain_requested_alert_team` (dispatches GitHub Actions `train.yml` when `GITHUB_TOKEN` is present).
- **LLM Call & Failure Handling:** Every Groq API call is timed and logged to `agent_call_logs`. When `GROQ_API_KEY` is absent or the API errors, the failure is recorded in `agent_failure_logs` with `fallback_used = True` and deterministic rule-based templates guarantee zero pipeline downtime.
