# AgentWeather — Serverless Multi-Agent 24-Hour Weather & AQI Forecasting

An end-to-end serverless machine learning and agentic forecasting system that predicts **six weather and air-quality metrics** 24 hours ahead for **Lahore** (configurable via `.env`):
- **AQI** (US EPA scale)
- **Temperature** (°C)
- **Precipitation** (mm + Rain Probability %)
- **Humidity** (%)
- **UV Index**
- **Wind** (Speed m/s + Circular Direction °)

> **Live Dashboard URL:** _Deploy `app.py` on Streamlit Community Cloud and paste the public URL here._  
> **Project Report:** See [REPORT.md](REPORT.md) for data sources, imputation, model benchmarks, issues & fixes, and agent performance.

---

## Architecture

```mermaid
flowchart LR
    APIs["OpenWeather + AQICN + Open-Meteo"] --> FP["Feature Pipeline\n(Fuse -> Impute -> Features -> 24h Targets)"]
    FP --> FS["Hopsworks Feature Store\n(raw_observations, weather_features)"]
    FS --> TR["Daily / Drift-Triggered Training\n(SARIMAX, Ridge/RF, PyTorch LSTM + SHAP)"]
    TR --> MR["Hopsworks Model Registry\n(Champion/Challenger)"]
    FS --> LG["LangGraph 4-Node Agent Graph"]
    MR --> LG
    LG --> Logs["Hopsworks Monitoring Logs\n(forecast_ledger, agent_call_logs,\nagent_failure_logs, drift_logs,\nweather_alerts, weather_reports)"]
    Logs --> UI["Streamlit Dashboard (app.py)"]
```

---

## Repository Structure

```text
├── .github/workflows/
│   ├── hourly_pipeline.yml        # Hourly ingestion + LangGraph agents
│   └── train.yml                  # Daily & drift-triggered training + EDA
├── src/
│   ├── config.py                  # Environment configuration
│   ├── ingestion/                 # OpenWeather, AQICN, Open-Meteo fetchers
│   ├── features/                  # Fusion, imputation, engineering, pipeline, Hopsworks store
│   ├── analytics/                 # EDA summary & visualization generator
│   ├── training/                  # 3 model families, evaluation, SHAP, Model Registry
│   ├── monitoring/                # Hopsworks + local logging tables
│   └── agents/                    # Groq LLM client with fallback, hazard rules, 4-node LangGraph
├── scripts/
│   ├── backfill.py                # Historical 60-day backfill CLI
│   ├── run_feature_pipeline.py    # Production hourly ingestion CLI
│   ├── run_eda.py                 # EDA generator CLI
│   ├── train.py                   # Training + SHAP + Registry CLI
│   └── run_agents.py              # LangGraph 4-agent runner CLI
├── app.py                         # Deployed Streamlit Web Dashboard
├── REPORT.md                      # Technical report (sources, models, issues, agent eval)
└── requirements.txt
```

---

## Quickstart

1. **Install dependencies**
   ```bash
   python -m venv venv
   source venv/bin/activate   # Windows: .\venv\Scripts\activate
   pip install -r requirements.txt
   ```

2. **Configure environment**
   Copy `.env.example` to `.env` and fill in:
   - `OPENWEATHER_API_KEY`, `AQICN_API_KEY`
   - `HOPSWORKS_API_KEY`, `HOPSWORKS_PROJECT`
   - `GROQ_API_KEY` (optional: deterministic fallbacks run and log failures automatically if omitted)

3. **Run Backfill, EDA, Training, and Agents**
   ```bash
   python -m scripts.backfill --days 60 --save-local
   python -m scripts.run_eda --source hopsworks
   python -m scripts.train --source hopsworks
   python -m scripts.run_agents --source hopsworks --mode daily
   ```
   *(Add `--dry-run` / `--source local` / `--no-registry-upload` to run completely offline without Hopsworks.)*

4. **Launch Dashboard**
   ```bash
   streamlit run app.py
   ```

---

## Deployment & CI/CD Setup

1. **GitHub Actions Secrets** (`Settings -> Secrets and variables -> Actions`):
   Add `OPENWEATHER_API_KEY`, `AQICN_API_KEY`, `HOPSWORKS_API_KEY`, `HOPSWORKS_PROJECT`, `GROQ_API_KEY`.
2. **Streamlit Community Cloud**:
   Connect this GitHub repository, set main file path to `app.py`, and add the same secrets under `App Settings -> Secrets`.
