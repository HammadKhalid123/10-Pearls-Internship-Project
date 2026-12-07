import uuid
from datetime import datetime, timezone
from pathlib import Path
import pandas as pd

from src import config
from src.features import store

LOGS_DIR = Path("artifacts/logs")

TABLE_DESCRIPTIONS = {
    "forecast_ledger": "Every 24h-ahead model forecast with timestamp, metric, value, and model metadata",
    "agent_call_logs": "Every LLM agent call with prompt, response, latency_ms, status, and error",
    "agent_failure_logs": "Failed LLM agent calls with error details and fallback indicator",
    "drift_logs": "Data drift and model drift detection events with score, threshold, and action taken",
    "weather_alerts": "Hazard alerts generated for general public, sensitive groups, and outdoor workers",
    "weather_reports": "Daily and alert-triggered news-style weather reports",
}


def make_log_id(prefix: str = "log") -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


def utc_now() -> pd.Timestamp:
    return pd.Timestamp(datetime.now(timezone.utc))


def _append_local_csv(table_name: str, df: pd.DataFrame):
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    path = LOGS_DIR / f"{table_name}.csv"
    if path.exists():
        existing = pd.read_csv(path)
        combined = pd.concat([existing, df], ignore_index=True)
    else:
        combined = df.copy()
    combined.to_csv(path, index=False)


def _write_hopsworks_table(table_name: str, df: pd.DataFrame):
    if not (config.HOPSWORKS_API_KEY and config.HOPSWORKS_PROJECT):
        return False
    try:
        fs = store.get_fs()
        out = df.copy()
        out["timestamp"] = pd.to_datetime(out["timestamp"], utc=True)
        for col in out.columns:
            if out[col].dtype == "object":
                out[col] = out[col].fillna("").astype(str)
        fg = fs.get_or_create_feature_group(
            name=table_name,
            version=1,
            primary_key=["log_id"],
            event_time="timestamp",
            time_travel_format="ICEBERG",
            description=TABLE_DESCRIPTIONS.get(table_name, f"AgentWeather {table_name}"),
        )
        fg.insert(out, write_options={"wait_for_job": False})
        return True
    except Exception as e:
        print(f"[WARN] Failed to write {table_name} to Hopsworks: {e}")
        return False


def write_log_records(table_name: str, records: list[dict], push_to_hopsworks: bool = True) -> pd.DataFrame:
    """Persist structured log records to local CSV mirror and Hopsworks Feature Store."""
    if not records:
        return pd.DataFrame()
    df = pd.DataFrame(records)
    if "log_id" not in df.columns:
        df.insert(0, "log_id", [make_log_id(table_name[:4]) for _ in range(len(df))])
    if "timestamp" not in df.columns:
        df["timestamp"] = utc_now().isoformat()
    else:
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True).astype(str)

    _append_local_csv(table_name, df)
    if push_to_hopsworks:
        _write_hopsworks_table(table_name, df)
    return df


def read_log_table(table_name: str, prefer_hopsworks: bool = False) -> pd.DataFrame:
    """Read a log table from Hopsworks (if preferred & configured) or local CSV mirror."""
    if prefer_hopsworks and config.HOPSWORKS_API_KEY and config.HOPSWORKS_PROJECT:
        try:
            fs = store.get_fs()
            fg = fs.get_feature_group(table_name, version=1)
            if fg is not None:
                df = fg.read()
                if "timestamp" in df.columns:
                    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
                    df = df.sort_values("timestamp").reset_index(drop=True)
                return df
        except Exception as e:
            print(f"[WARN] Falling back to local log for {table_name}: {e}")

    path = LOGS_DIR / f"{table_name}.csv"
    if not path.exists():
        return pd.DataFrame()
    df = pd.read_csv(path)
    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
        df = df.sort_values("timestamp").reset_index(drop=True)
    return df
