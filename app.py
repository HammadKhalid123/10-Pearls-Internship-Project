import json
from pathlib import Path
import altair as alt
import pandas as pd
import streamlit as st

from src import config
from src.monitoring.logger import read_log_table

st.set_page_config(
    page_title=f"AgentWeather — {config.CITY_NAME}",
    page_icon="🌤️",
    layout="wide",
)

EDA_DIR = Path("artifacts/eda")
SHAP_DIR = Path("artifacts/shap")
TRAIN_REPORT_PATH = Path("artifacts/training/training_report.json")
LATEST_STATE_PATH = Path("artifacts/logs/latest_state.json")


def _load_json(path: Path) -> dict:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


def _aqi_category(aqi: float) -> str:
    if aqi <= 50:
        return "Good"
    if aqi <= 100:
        return "Moderate"
    if aqi <= 150:
        return "Unhealthy (Sensitive)"
    if aqi <= 200:
        return "Unhealthy"
    if aqi <= 300:
        return "Very Unhealthy"
    return "Hazardous"


def _wind_compass(deg: float) -> str:
    dirs = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]
    return dirs[int((deg + 22.5) // 45) % 8]


def _fmt_pkt_12h(ts_val) -> str:
    try:
        dt = pd.to_datetime(ts_val, utc=True).tz_convert("Asia/Karachi")
        return dt.strftime("%b %d, %Y %I:%M %p PKT")
    except Exception:
        return str(ts_val)


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
hw_configured = bool(config.HOPSWORKS_API_KEY and config.HOPSWORKS_PROJECT)
with st.sidebar:
    st.title("AgentWeather")
    st.caption(f"City: **{config.CITY_NAME}** ({config.CITY_LAT}, {config.CITY_LON})")
    prefer_hw = st.toggle(
        "Read logs from Hopsworks Feature Store",
        value=hw_configured,
        disabled=not hw_configured,
        help="Requires HOPSWORKS_API_KEY and HOPSWORKS_PROJECT in .env or Streamlit Secrets.",
    )
    st.markdown("---")
    st.markdown("**Stack**")
    st.markdown(
        "- Ingestion: OpenWeather, AQICN, Open-Meteo\n"
        "- Store & Registry: Hopsworks\n"
        "- Models: SARIMAX, Ridge/RF, PyTorch LSTM\n"
        "- Agents: LangGraph (4 nodes) + Groq LLM\n"
        "- Explainability: SHAP"
    )

# Load shared data
latest_state = _load_json(LATEST_STATE_PATH)
train_report = _load_json(TRAIN_REPORT_PATH)
eda_summary = _load_json(EDA_DIR / "eda_summary.json")
shap_summary = _load_json(SHAP_DIR / "shap_importance.json")

forecast_ledger = read_log_table("forecast_ledger", prefer_hopsworks=prefer_hw)
agent_calls = read_log_table("agent_call_logs", prefer_hopsworks=prefer_hw)
agent_failures = read_log_table("agent_failure_logs", prefer_hopsworks=prefer_hw)
drift_logs = read_log_table("drift_logs", prefer_hopsworks=prefer_hw)
weather_alerts = read_log_table("weather_alerts", prefer_hopsworks=prefer_hw)
weather_reports = read_log_table("weather_reports", prefer_hopsworks=prefer_hw)

# Build latest 24h forecast dict from Forecast Ledger (or latest_state snapshot)
forecasts = latest_state.get("forecasts", {})
target_ts = latest_state.get("target_timestamp", "N/A")
if not forecast_ledger.empty:
    latest_run_id = forecast_ledger.iloc[-1]["run_id"]
    run_rows = forecast_ledger[forecast_ledger["run_id"] == latest_run_id]
    forecasts = {r["metric"]: float(r["forecast"]) for _, r in run_rows.iterrows()}
    target_ts = str(run_rows.iloc[-1].get("target_timestamp", target_ts))

st.title(f"🌤️ AgentWeather — {config.CITY_NAME} 24-Hour Forecast & Agent Monitor")
st.caption(f"Forecast valid up to: **{_fmt_pkt_12h(target_ts)}** | Data Mode: **{'Hopsworks' if prefer_hw else 'Local Artifacts'}**")

tab_forecast, tab_agents, tab_eda, tab_shap, tab_drift = st.tabs(
    [
        "🌦️ 24h Forecast & Report",
        "🤖 Agent Activity & Alerts",
        "📊 EDA",
        "🧠 Models & SHAP",
        "📉 Drift Monitoring",
    ]
)

# ===========================================================================
# TAB 1: 24-Hour Forecast & News-Style Weather Report
# ===========================================================================
with tab_forecast:
    st.subheader("Next 24-Hour Forecasts (All 6 Metrics)")
    if forecasts:
        c1, c2, c3, c4, c5, c6 = st.columns(6)
        aqi_val = forecasts.get("aqi", 0.0)
        temp_val = forecasts.get("temperature", 0.0)
        t_min = latest_state.get("forecasts", {}).get("temperature_min_24h")
        t_max = latest_state.get("forecasts", {}).get("temperature_max_24h")
        precip_val = forecasts.get("precipitation", 0.0)
        rain_p = forecasts.get("rain_probability", 0.0) * 100.0
        hum_val = forecasts.get("humidity", 0.0)
        uv_val = forecasts.get("uv_index", 0.0)
        wind_val = forecasts.get("wind_speed", 0.0)
        wdir_val = forecasts.get("wind_direction", 0.0)

        c1.metric("Peak AQI (24h)", f"{aqi_val:.0f}", _aqi_category(aqi_val))
        temp_delta = f"24h range: {t_min:.1f}–{t_max:.1f} °C" if (t_min is not None and t_max is not None) else None
        c2.metric("Temperature (+24h)", f"{temp_val:.1f} °C", temp_delta)
        c3.metric("Precipitation (24h)", f"{precip_val:.2f} mm", f"Max rain prob: {rain_p:.0f}%")
        c4.metric("Avg Humidity", f"{hum_val:.1f} %")
        c5.metric("Peak UV Index", f"{uv_val:.2f}")
        c6.metric("Peak Wind", f"{wind_val:.2f} m/s", f"{wdir_val:.0f}° ({_wind_compass(wdir_val)})")
    else:
        st.info("No forecasts logged yet. Run `python -m scripts.run_agents --source local --mode daily --dry-run`.")

    # Full 24-Hour Hour-by-Hour Forecast Curves (+1h to +24h) in 12-hour AM/PM PKT format
    hourly_curve_path = Path("artifacts/logs/hourly_24h_forecast.csv")
    if hourly_curve_path.exists():
        st.markdown("---")
        st.subheader("📈 Hour-by-Hour Next 24-Hour Forecast (+1h → +24h, PKT 12-Hour)")
        hdf = pd.read_csv(hourly_curve_path)
        hdf["ts_pkt"] = pd.to_datetime(hdf["target_timestamp"], utc=True).dt.tz_convert("Asia/Karachi")
        hdf = hdf.sort_values("ts_pkt").reset_index(drop=True)
        hdf["PKT Time"] = hdf["ts_pkt"].dt.strftime("%b %d, %I:%M %p")
        time_order = hdf["PKT Time"].tolist()

        def _plot_series(cols: list[str], kind: str = "line"):
            melted = hdf.melt(id_vars=["PKT Time"], value_vars=cols, var_name="Metric", value_name="Value")
            base = alt.Chart(melted).encode(
                x=alt.X("PKT Time:N", sort=time_order, title="Time (PKT 12-Hour)", axis=alt.Axis(labelAngle=-45)),
                y=alt.Y("Value:Q", title=None),
                color=alt.Color("Metric:N", legend=alt.Legend(orient="top")),
                tooltip=["PKT Time", "Metric", alt.Tooltip("Value:Q", format=".2f")],
            )
            mark = base.mark_area(opacity=0.45) if kind == "area" else (base.mark_bar() if kind == "bar" else base.mark_line(point=True))
            return mark.properties(height=270)

        g1, g2 = st.columns(2)
        g1.markdown("**Temperature (°C) & Humidity (%)**")
        g1.altair_chart(_plot_series(["temperature", "humidity"], "line"), width="stretch")
        g2.markdown("**AQI (US) & Wind Speed (m/s)**")
        g2.altair_chart(_plot_series(["aqi", "wind_speed"], "line"), width="stretch")

        g3, g4 = st.columns(2)
        g3.markdown("**UV Index**")
        g3.altair_chart(_plot_series(["uv_index"], "area"), width="stretch")
        g4.markdown("**Precipitation (mm) & Rain Probability**")
        g4.altair_chart(_plot_series(["precipitation", "rain_probability"], "bar"), width="stretch")

    st.markdown("---")
    st.subheader("📰 News-Style Weather Report")
    if not weather_reports.empty:
        latest_rep = weather_reports.iloc[-1]
        st.markdown(f"### {latest_rep.get('headline', 'Weather Outlook')}")
        st.caption(
            f"Generated: `{_fmt_pkt_12h(latest_rep.get('timestamp', ''))}` | "
            f"Trigger: `{latest_rep.get('trigger_reason', 'N/A')}` | "
            f"Source: `{latest_rep.get('source', 'N/A')}`"
        )
        st.info(str(latest_rep.get("report_text", "")))
    else:
        st.info("No weather reports generated yet.")

    st.markdown("---")
    st.subheader("📒 Forecast Ledger (Recent Entries)")
    if not forecast_ledger.empty:
        st.dataframe(forecast_ledger.tail(24).iloc[::-1], width="stretch", hide_index=True)
    else:
        st.info("Forecast Ledger is empty.")

# ===========================================================================
# TAB 2: Agent Activity, Alerts & Failed Calls
# ===========================================================================
with tab_agents:
    st.subheader("🚨 Active Hazard Alerts (General Public / Sensitive Groups / Outdoor Workers)")
    if not weather_alerts.empty:
        for _, row in weather_alerts.tail(10).iloc[::-1].iterrows():
            sev = str(row.get("severity", "ADVISORY"))
            banner = st.error if sev in ("CRITICAL", "SEVERE") else st.warning
            with st.container(border=True):
                banner(
                    f"**[{sev}] {row.get('condition', row.get('metric'))}** — "
                    f"Forecast: `{row.get('value')}` (Threshold: `{row.get('threshold')}`) | "
                    f"Source: `{row.get('source')}`"
                )
                a1, a2, a3 = st.columns(3)
                a1.markdown(f"**General Public**\n\n{row.get('general_public', '')}")
                a2.markdown(f"**Sensitive Groups**\n\n{row.get('sensitive_groups', '')}")
                a3.markdown(f"**Outdoor Workers**\n\n{row.get('outdoor_workers', '')}")
    else:
        st.success("No hazardous weather alerts triggered in the latest runs.")

    st.markdown("---")
    k1, k2, k3 = st.columns(3)
    total_calls = len(agent_calls)
    failed_calls = len(agent_failures)
    avg_latency = float(agent_calls["latency_ms"].mean()) if (not agent_calls.empty and "latency_ms" in agent_calls) else 0.0
    k1.metric("Total LLM Agent Calls", total_calls)
    k2.metric("Failed LLM Calls (Fallback Used)", failed_calls)
    k3.metric("Avg LLM Call Latency", f"{avg_latency:.1f} ms")

    st.subheader("📜 Agent Call Log")
    if not agent_calls.empty:
        display_cols = [c for c in ["timestamp", "agent_name", "model", "status", "latency_ms", "error", "response"] if c in agent_calls.columns]
        st.dataframe(agent_calls[display_cols].tail(25).iloc[::-1], width="stretch", hide_index=True)
    else:
        st.info("No LLM calls recorded yet.")

    st.subheader("⚠️ Failed Agent Calls Log")
    if not agent_failures.empty:
        st.dataframe(agent_failures.tail(25).iloc[::-1], width="stretch", hide_index=True)
    else:
        st.success("Zero failed LLM calls recorded.")

# ===========================================================================
# TAB 3: Exploratory Data Analysis (EDA)
# ===========================================================================
with tab_eda:
    st.subheader("Exploratory Data Analysis")
    if eda_summary:
        e1, e2, e3, e4 = st.columns(4)
        e1.metric("Hourly Observations", eda_summary.get("rows", 0))
        e2.metric("Imputed Hours", eda_summary.get("imputed_hours", 0))
        e3.metric("Rain Hours", f"{eda_summary.get('rain_hours', 0)} ({eda_summary.get('rain_rate_pct', 0)}%)")
        e4.metric("Window (UTC)", f"{eda_summary.get('start_utc', '')[:10]} → {eda_summary.get('end_utc', '')[:10]}")

        metrics_tbl = pd.DataFrame.from_dict(eda_summary.get("metrics", {}), orient="index")
        st.dataframe(metrics_tbl, width="stretch")

        plot_files = [
            ("Distributions", EDA_DIR / "distributions.png"),
            ("Historical Hourly Trends", EDA_DIR / "time_series.png"),
            ("Diurnal Patterns (By Hour UTC)", EDA_DIR / "diurnal_patterns.png"),
            ("Feature Correlation Matrix", EDA_DIR / "correlation_heatmap.png"),
        ]
        for title, p in plot_files:
            if p.exists():
                st.markdown(f"#### {title}")
                st.image(str(p), width="stretch")
    else:
        st.info("EDA artifacts not found. Run `python -m scripts.run_eda --source local`.")

# ===========================================================================
# TAB 4: Model Comparison & SHAP Explainability
# ===========================================================================
with tab_shap:
    st.subheader("3-Family Model Evaluation vs Naive 24h Baseline")
    if train_report and "metrics" in train_report:
        rows = []
        for metric_name, mdata in train_report["metrics"].items():
            best_m = mdata["best_model"]
            base_rmse = mdata["models"].get("naive_24h", {}).get("rmse")
            for model_name, stats in mdata["models"].items():
                rows.append(
                    {
                        "Metric": metric_name,
                        "Model": model_name,
                        "Family": stats.get("family", "baseline"),
                        "Champion": "★" if model_name == best_m else "",
                        "RMSE": stats.get("rmse"),
                        "MAE": stats.get("mae"),
                        "R²": stats.get("r2"),
                        "Baseline RMSE": base_rmse,
                        "vs Baseline (%)": stats.get("rmse_improvement_vs_baseline_pct", 0.0),
                    }
                )
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
        if "wind_direction_angular_mae_deg" in train_report:
            st.caption(f"Reconstructed circular Wind Direction MAE: **{train_report['wind_direction_angular_mae_deg']}°**")
    else:
        st.info("Training report not found. Run `python -m scripts.train --source local --no-registry-upload`.")

    st.markdown("---")
    st.subheader("SHAP Feature Explanations")
    if shap_summary:
        chosen = st.selectbox("Select metric for SHAP explanation", list(shap_summary.keys()))
        col_img, col_tbl = st.columns([1.4, 1])
        img_path = SHAP_DIR / f"shap_{chosen}.png"
        if img_path.exists():
            col_img.image(str(img_path), width="stretch")
        col_tbl.dataframe(pd.DataFrame(shap_summary[chosen]), width="stretch", hide_index=True)
    else:
        st.info("SHAP artifacts not found. Run `python -m scripts.train --source local --no-registry-upload`.")

# ===========================================================================
# TAB 5: Drift Monitoring
# ===========================================================================
with tab_drift:
    st.subheader("Data Drift & Model Drift Monitoring")
    if not drift_logs.empty:
        latest_run = drift_logs.iloc[-1]["run_id"]
        latest_drift = drift_logs[drift_logs["run_id"] == latest_run]
        drifted_now = latest_drift[latest_drift["drifted"] == True]

        d1, d2, d3 = st.columns(3)
        d1.metric("Latest Drift Checks", len(latest_drift))
        d2.metric("Drifted Metrics", len(drifted_now))
        last_action = drifted_now.iloc[0]["action_taken"] if not drifted_now.empty else "none"
        d3.metric("Last Retrain Action", str(last_action))

        c_data, c_model = st.columns(2)
        dd = latest_drift[latest_drift["drift_type"] == "data_drift"].set_index("metric")
        md = latest_drift[latest_drift["drift_type"] == "model_drift"].set_index("metric")
        if not dd.empty:
            c_data.markdown("#### Data Drift (Standardized Mean Shift vs Threshold 2.5)")
            c_data.bar_chart(dd[["score", "threshold"]])
        if not md.empty:
            c_model.markdown("#### Model Drift (Recent/Val RMSE Ratio vs Threshold 1.35)")
            c_model.bar_chart(md[["score", "threshold"]])

        st.markdown("#### Full Drift Event Log")
        st.dataframe(drift_logs.tail(50).iloc[::-1], width="stretch", hide_index=True)
    else:
        st.info("No drift logs found yet. Run `python -m scripts.run_agents --source local --mode daily --dry-run`.")
