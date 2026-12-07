import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, TypedDict

import numpy as np
import pandas as pd
import requests
from langgraph.graph import END, START, StateGraph

from src import config
from src.agents.llm import call_llm_with_fallback
from src.agents.rules import (
    evaluate_hazard_rules,
    fallback_audience_advisory,
    fallback_weather_report,
)
from src.features import store
from src.monitoring.logger import make_log_id, read_log_table, utc_now, write_log_records
from src.training.registry import MANIFEST_PATH, load_champion_model

PRIMARY_METRICS = ["aqi", "temperature", "precipitation", "humidity", "uv_index", "wind_speed"]
DATA_DRIFT_Z_THRESHOLD = 2.5
MODEL_DRIFT_RATIO_THRESHOLD = 1.35


class AgentState(TypedDict, total=False):
    run_id: str
    run_timestamp: str
    target_timestamp: str
    mode: str  # "hourly" | "daily"
    source: str  # "hopsworks" | "local"
    local_path: str
    push_to_hopsworks: bool
    auto_retrain: bool
    forecasts: dict[str, float]
    model_meta: dict[str, dict[str, Any]]
    alerts: list[dict[str, Any]]
    has_new_alert: bool
    weather_report: dict[str, Any]
    drift_events: list[dict[str, Any]]
    retrain_triggered: bool


_FEATURE_DF_CACHE: dict[str, pd.DataFrame] = {}


def _load_feature_df(state: AgentState) -> pd.DataFrame:
    cache_key = state.get("run_id", "default")
    if cache_key in _FEATURE_DF_CACHE:
        return _FEATURE_DF_CACHE[cache_key]

    df = None
    if state.get("source") == "hopsworks":
        try:
            df = store.read_features()
        except Exception as e:
            print(f"[WARN] Hopsworks read_features failed ({e}); falling back to local CSV.")

    if df is None or df.empty:
        path = Path(state.get("local_path", "data/processed/backfill_features.csv"))
        df = pd.read_csv(path)

    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    df = df.sort_values("timestamp").reset_index(drop=True)
    _FEATURE_DF_CACHE[cache_key] = df
    return df


def _load_manifest() -> dict:
    if MANIFEST_PATH.exists():
        return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    return {}


# ---------------------------------------------------------------------------
# Node 1: Forecast Agent
# ---------------------------------------------------------------------------
def forecast_node(state: AgentState) -> AgentState:
    df = _load_feature_df(state)
    # Use the newest 24 hours (which have no target yet) to forecast the full next 24 hours (+1h .. +24h)
    forecast_input = df.tail(24).reset_index(drop=True)
    context_df = df.iloc[:-len(forecast_input)].tail(48)

    target_timestamps = pd.to_datetime(forecast_input["timestamp"], utc=True) + pd.Timedelta(hours=24)
    latest_target_ts = pd.Timestamp(target_timestamps.iloc[-1])
    manifest = _load_manifest()
    prefer_hw = state.get("source") == "hopsworks"

    hourly_df = pd.DataFrame({"target_timestamp": target_timestamps.astype(str)})
    model_meta: dict[str, dict[str, Any]] = {}

    all_targets = PRIMARY_METRICS + ["wind_dir_sin", "wind_dir_cos", "rain_flag"]
    for m in all_targets:
        model = load_champion_model(m, prefer_hopsworks=prefer_hw)
        preds = np.asarray(model.predict(forecast_input, context_df=context_df), dtype=float)

        if m in ("aqi", "precipitation", "uv_index", "wind_speed"):
            preds = np.clip(preds, 0.0, None)
        elif m == "humidity":
            preds = np.clip(preds, 0.0, 100.0)
        elif m == "rain_flag":
            preds = np.clip(preds, 0.0, 1.0)

        key = "rain_probability" if m == "rain_flag" else m
        hourly_df[key] = np.round(preds, 4)
        meta = manifest.get(m, {})
        model_meta[key] = {
            "model_name": meta.get("model_name", getattr(model, "name", "unknown")),
            "model_family": meta.get("model_family", getattr(model, "family", "unknown")),
        }

    # Reconstruct circular wind direction (0-360 deg) for all 24 hours
    w_sin = hourly_df.pop("wind_dir_sin").to_numpy(dtype=float)
    w_cos = hourly_df.pop("wind_dir_cos").to_numpy(dtype=float)
    hourly_df["wind_direction"] = np.round(np.degrees(np.arctan2(w_sin, w_cos)) % 360.0, 1)
    model_meta["wind_direction"] = {
        "model_name": f"{model_meta.get('wind_dir_sin', {}).get('model_name', 'sin')}+{model_meta.get('wind_dir_cos', {}).get('model_name', 'cos')}",
        "model_family": "circular_composite",
    }

    # Save full 24-hour hourly forecast curve locally for dashboard charts
    curve_path = Path("artifacts/logs/hourly_24h_forecast.csv")
    curve_path.parent.mkdir(parents=True, exist_ok=True)
    hourly_df.to_csv(curve_path, index=False)

    # Latest +24h point forecast + 24h peak/summary for alerts & ledger
    forecasts: dict[str, float] = {
        "aqi": round(float(hourly_df["aqi"].max()), 2),
        "temperature": round(float(hourly_df["temperature"].iloc[-1]), 2),
        "temperature_min_24h": round(float(hourly_df["temperature"].min()), 2),
        "temperature_max_24h": round(float(hourly_df["temperature"].max()), 2),
        "precipitation": round(float(hourly_df["precipitation"].sum()), 3),
        "rain_probability": round(float(hourly_df["rain_probability"].max()), 4),
        "humidity": round(float(hourly_df["humidity"].mean()), 2),
        "uv_index": round(float(hourly_df["uv_index"].max()), 2),
        "wind_speed": round(float(hourly_df["wind_speed"].max()), 2),
        "wind_direction": round(float(hourly_df["wind_direction"].iloc[-1]), 1),
    }

    ledger_records: list[dict] = []
    ledger_metrics = ["aqi", "temperature", "precipitation", "rain_probability", "humidity", "uv_index", "wind_speed", "wind_direction"]
    for metric in ledger_metrics:
        ledger_records.append(
            {
                "log_id": make_log_id("fc"),
                "run_id": state["run_id"],
                "timestamp": state["run_timestamp"],
                "target_timestamp": latest_target_ts.isoformat(),
                "metric": metric,
                "forecast": float(forecasts[metric]),
                "model_name": model_meta.get(metric, {}).get("model_name", "unknown"),
                "model_family": model_meta.get(metric, {}).get("model_family", "unknown"),
            }
        )

    write_log_records(
        "forecast_ledger",
        ledger_records,
        push_to_hopsworks=state.get("push_to_hopsworks", True),
    )

    return {
        "target_timestamp": latest_target_ts.isoformat(),
        "forecasts": forecasts,
        "model_meta": model_meta,
    }


# ---------------------------------------------------------------------------
# Node 2: Alert Agent
# ---------------------------------------------------------------------------
def alert_node(state: AgentState) -> AgentState:
    forecasts = state.get("forecasts", {})
    hazards = evaluate_hazard_rules(forecasts)
    alerts_out: list[dict[str, Any]] = []
    alert_records: list[dict] = []

    for h in hazards:
        fb = fallback_audience_advisory(h)
        prompt = (
            f"City: {config.CITY_NAME}. Hazard detected for next 24h: {h['condition']} "
            f"(metric={h['metric']}, forecast={h['value']}, threshold={h['threshold']}, severity={h['severity']}).\n"
            "Return valid JSON ONLY with three short 1-sentence keys: "
            '{"general_public": "...", "sensitive_groups": "...", "outdoor_workers": "..."}'
        )

        raw_text, src = call_llm_with_fallback(
            agent_name="alert_agent",
            run_id=state["run_id"],
            prompt=prompt,
            fallback_fn=lambda fb=fb: json.dumps(fb),
            push_to_hopsworks=state.get("push_to_hopsworks", True),
        )

        try:
            cleaned = raw_text.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
            parsed = json.loads(cleaned)
            advisories = {
                "general_public": str(parsed.get("general_public", fb["general_public"])),
                "sensitive_groups": str(parsed.get("sensitive_groups", fb["sensitive_groups"])),
                "outdoor_workers": str(parsed.get("outdoor_workers", fb["outdoor_workers"])),
            }
        except Exception:
            advisories = fb
            src = "fallback"

        alert_entry = {**h, **advisories, "source": src}
        alerts_out.append(alert_entry)
        alert_records.append(
            {
                "log_id": make_log_id("alrt"),
                "run_id": state["run_id"],
                "timestamp": state["run_timestamp"],
                "metric": h["metric"],
                "severity": h["severity"],
                "condition": h["condition"],
                "value": float(h["value"]),
                "threshold": h["threshold"],
                "general_public": advisories["general_public"],
                "sensitive_groups": advisories["sensitive_groups"],
                "outdoor_workers": advisories["outdoor_workers"],
                "source": src,
            }
        )

    if alert_records:
        write_log_records(
            "weather_alerts",
            alert_records,
            push_to_hopsworks=state.get("push_to_hopsworks", True),
        )

    return {
        "alerts": alerts_out,
        "has_new_alert": len(alerts_out) > 0,
    }


# ---------------------------------------------------------------------------
# Node 3: Weather Report Agent
# ---------------------------------------------------------------------------
def report_node(state: AgentState) -> AgentState:
    should_run = state.get("mode") == "daily" or state.get("has_new_alert", False)
    if not should_run:
        return {"weather_report": {"skipped": True, "reason": "hourly_no_new_alert"}}

    forecasts = state.get("forecasts", {})
    alerts = state.get("alerts", [])
    target_ts = state.get("target_timestamp", "")
    trigger_reason = "daily_and_alert" if (state.get("mode") == "daily" and alerts) else (
        "daily_schedule" if state.get("mode") == "daily" else "new_alert"
    )

    prompt = (
        f"Write a concise, engaging 2-paragraph news-style 24-hour weather and air-quality report for {config.CITY_NAME} "
        f"(valid for {target_ts[:16]} UTC).\n"
        f"Forecasts: {json.dumps(forecasts)}\n"
        f"Active Alerts: {json.dumps([{'metric': a['metric'], 'severity': a['severity'], 'condition': a['condition']} for a in alerts])}\n"
        "Start with 'HEADLINE: ...' on the first line."
    )

    report_text, src = call_llm_with_fallback(
        agent_name="weather_report_agent",
        run_id=state["run_id"],
        prompt=prompt,
        fallback_fn=lambda: fallback_weather_report(forecasts, alerts, target_ts),
        system_prompt="You are a professional broadcast meteorologist writing crisp news-style weather briefings.",
        push_to_hopsworks=state.get("push_to_hopsworks", True),
    )

    first_line = report_text.splitlines()[0] if report_text else f"{config.CITY_NAME} 24h Weather Outlook"
    headline = first_line.replace("HEADLINE:", "").strip()

    write_log_records(
        "weather_reports",
        [
            {
                "log_id": make_log_id("rep"),
                "run_id": state["run_id"],
                "timestamp": state["run_timestamp"],
                "trigger_reason": trigger_reason,
                "headline": headline[:250],
                "report_text": report_text[:3000],
                "source": src,
            }
        ],
        push_to_hopsworks=state.get("push_to_hopsworks", True),
    )

    return {
        "weather_report": {
            "skipped": False,
            "trigger_reason": trigger_reason,
            "headline": headline,
            "report_text": report_text,
            "source": src,
        }
    }


# ---------------------------------------------------------------------------
# Node 4: Drift Agent (Data Drift + Model Drift)
# ---------------------------------------------------------------------------
def _trigger_github_retrain() -> bool:
    if not (config.GITHUB_TOKEN and config.GITHUB_REPOSITORY):
        return False
    try:
        url = f"https://api.github.com/repos/{config.GITHUB_REPOSITORY}/actions/workflows/train.yml/dispatches"
        resp = requests.post(
            url,
            headers={
                "Authorization": f"Bearer {config.GITHUB_TOKEN}",
                "Accept": "application/vnd.github+json",
            },
            json={"ref": "main", "inputs": {"reason": "drift_detected"}},
            timeout=15,
        )
        return resp.status_code in (200, 204)
    except Exception:
        return False


def drift_node(state: AgentState) -> AgentState:
    df = _load_feature_df(state)
    manifest = _load_manifest()
    prefer_hw = state.get("source") == "hopsworks"

    # Split baseline reference (older training history) vs live recent window (last 24h)
    live_win = df.tail(24)
    ref_win = df.iloc[:-24] if len(df) > 48 else df

    drift_events: list[dict[str, Any]] = []
    any_drift = False

    # 1. Data Drift: standardized mean shift (|mean_live - mean_ref| / std_ref)
    for m in PRIMARY_METRICS:
        ref_s = ref_win[m].dropna()
        live_s = live_win[m].dropna()
        if len(ref_s) < 10 or len(live_s) == 0:
            continue
        std_ref = float(ref_s.std())
        z_score = abs(float(live_s.mean()) - float(ref_s.mean())) / std_ref if std_ref > 1e-6 else 0.0
        drifted = z_score > DATA_DRIFT_Z_THRESHOLD
        if drifted:
            any_drift = True
        drift_events.append(
            {
                "log_id": make_log_id("drf"),
                "run_id": state["run_id"],
                "timestamp": state["run_timestamp"],
                "metric": m,
                "drift_type": "data_drift",
                "score": round(z_score, 4),
                "threshold": DATA_DRIFT_Z_THRESHOLD,
                "drifted": drifted,
                "action_taken": "pending_check" if drifted else "none",
            }
        )

    # 2. Model Drift: recent realized forecast error vs validation RMSE
    ledger = read_log_table("forecast_ledger", prefer_hopsworks=prefer_hw)
    obs_lookup = df.set_index("timestamp")

    for m in PRIMARY_METRICS:
        val_rmse = float(manifest.get(m, {}).get("metrics", {}).get("rmse", 0.0))
        if val_rmse <= 1e-6:
            continue

        recent_rmse = None
        if not ledger.empty and "target_timestamp" in ledger.columns:
            m_fc = ledger[ledger["metric"] == m].copy()
            if not m_fc.empty:
                m_fc["target_timestamp"] = pd.to_datetime(m_fc["target_timestamp"], utc=True)
                matched = m_fc[m_fc["target_timestamp"].isin(obs_lookup.index)].tail(24)
                if len(matched) >= 3:
                    actuals = obs_lookup.loc[matched["target_timestamp"], m].to_numpy(dtype=float)
                    preds = matched["forecast"].to_numpy(dtype=float)
                    recent_rmse = float(np.sqrt(np.mean((actuals - preds) ** 2)))

        # Fallback: evaluate current champion on the most recent 24 labeled rows
        if recent_rmse is None and f"target_{m}" in df.columns:
            labeled = df.dropna(subset=[f"target_{m}"]).tail(24)
            if len(labeled) >= 6:
                try:
                    model = load_champion_model(m, prefer_hopsworks=prefer_hw)
                    preds = model.predict(labeled, context_df=df.iloc[:-48].tail(48))
                    actuals = labeled[f"target_{m}"].to_numpy(dtype=float)
                    recent_rmse = float(np.sqrt(np.mean((actuals - preds) ** 2)))
                except Exception:
                    recent_rmse = None

        if recent_rmse is None:
            continue

        ratio = recent_rmse / val_rmse
        drifted = ratio > MODEL_DRIFT_RATIO_THRESHOLD
        if drifted:
            any_drift = True
        drift_events.append(
            {
                "log_id": make_log_id("drf"),
                "run_id": state["run_id"],
                "timestamp": state["run_timestamp"],
                "metric": m,
                "drift_type": "model_drift",
                "score": round(ratio, 4),
                "threshold": MODEL_DRIFT_RATIO_THRESHOLD,
                "drifted": drifted,
                "action_taken": "pending_check" if drifted else "none",
            }
        )

    # Trigger retraining if drift crossed threshold
    retrain_triggered = False
    action_label = "none"
    if any_drift:
        if _trigger_github_retrain():
            retrain_triggered = True
            action_label = "triggered_github_actions_retrain"
        elif state.get("auto_retrain", False):
            from scripts.train import train_all

            train_all(df, upload_to_hopsworks=state.get("push_to_hopsworks", True), run_shap=False, lstm_epochs=15)
            retrain_triggered = True
            action_label = "executed_local_retrain"
        else:
            retrain_triggered = True
            action_label = "retrain_requested_alert_team"

        for ev in drift_events:
            if ev["drifted"]:
                ev["action_taken"] = action_label

    write_log_records(
        "drift_logs",
        drift_events,
        push_to_hopsworks=state.get("push_to_hopsworks", True),
    )

    return {
        "drift_events": drift_events,
        "retrain_triggered": retrain_triggered,
    }


def build_agent_graph():
    """Compile the 4-node AgentWeather LangGraph graph."""
    g = StateGraph(AgentState)
    g.add_node("forecast_agent", forecast_node)
    g.add_node("alert_agent", alert_node)
    g.add_node("weather_report_agent", report_node)
    g.add_node("drift_agent", drift_node)

    g.add_edge(START, "forecast_agent")
    g.add_edge("forecast_agent", "alert_agent")
    g.add_edge("alert_agent", "weather_report_agent")
    g.add_edge("weather_report_agent", "drift_agent")
    g.add_edge("drift_agent", END)
    return g.compile()


def run_agent_graph(
    mode: str = "hourly",
    source: str = "hopsworks",
    local_path: str = "data/processed/backfill_features.csv",
    push_to_hopsworks: bool = True,
    auto_retrain: bool = False,
) -> AgentState:
    app = build_agent_graph()
    init_state: AgentState = {
        "run_id": f"run_{uuid.uuid4().hex[:10]}",
        "run_timestamp": utc_now().isoformat(),
        "mode": mode,
        "source": source,
        "local_path": local_path,
        "push_to_hopsworks": push_to_hopsworks,
        "auto_retrain": auto_retrain,
    }
    final_state = app.invoke(init_state)

    # Persist latest shared state snapshot for quick dashboard inspection
    snap_path = Path("artifacts/logs/latest_state.json")
    snap_path.parent.mkdir(parents=True, exist_ok=True)
    snap_path.write_text(json.dumps(final_state, indent=2, default=str), encoding="utf-8")
    return final_state
