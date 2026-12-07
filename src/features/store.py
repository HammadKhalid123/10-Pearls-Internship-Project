import hopsworks
import pandas as pd
from src import config

RAW_COLUMNS = [
    "timestamp",
    "ow_temp", "ow_humidity", "ow_wind_speed", "ow_wind_deg", "ow_precip",
    "ow_pm25", "ow_pm10", "ow_no2", "ow_o3",
    "aqicn_aqi", "aqicn_pm25", "aqicn_pm10",
    "om_temp", "om_humidity", "om_precip", "om_wind_speed", "om_wind_deg", "om_uv",
    "om_aqi", "om_pm25", "om_pm10", "om_no2", "om_o3",
]


_CACHED_PROJECT = None


def get_project():
    global _CACHED_PROJECT
    if _CACHED_PROJECT is not None:
        return _CACHED_PROJECT
    if not config.HOPSWORKS_API_KEY or not config.HOPSWORKS_PROJECT:
        raise EnvironmentError(
            "HOPSWORKS_API_KEY and HOPSWORKS_PROJECT must be set in .env or environment."
        )
    _CACHED_PROJECT = hopsworks.login(
        host=config.HOPSWORKS_HOST,
        port=443,
        api_key_value=config.HOPSWORKS_API_KEY,
        project=config.HOPSWORKS_PROJECT,
    )
    return _CACHED_PROJECT


def get_fs():
    return get_project().get_feature_store()


def _prepare(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    for col in df.columns:
        if col != "timestamp" and df[col].dtype == "object":
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def write_raw(df: pd.DataFrame, fs=None):
    """Store raw hourly observations from all weather & air-quality APIs."""
    fs = fs or get_fs()
    df = _prepare(df).reindex(columns=RAW_COLUMNS)
    for col in RAW_COLUMNS:
        if col != "timestamp":
            df[col] = df[col].astype("float64")
    fg = fs.get_or_create_feature_group(
        name="raw_observations",
        version=1,
        primary_key=["timestamp"],
        event_time="timestamp",
        time_travel_format="ICEBERG",
        description="Raw hourly observations from OpenWeather, AQICN, and Open-Meteo",
    )
    fg.insert(df, write_options={"wait_for_job": True})
    return fg


def read_raw(fs=None) -> pd.DataFrame:
    """Read raw observations from Hopsworks (returns empty DataFrame if not created yet)."""
    fs = fs or get_fs()
    fg = fs.get_feature_group("raw_observations", version=1)
    if fg is None:
        return pd.DataFrame(columns=RAW_COLUMNS)
    df = fg.read()
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    return df.sort_values("timestamp").reset_index(drop=True)


def write_features(df: pd.DataFrame, fs=None):
    """Store fused, imputed, engineered features and 24h-ahead targets."""
    fs = fs or get_fs()
    df = _prepare(df)
    fg = fs.get_or_create_feature_group(
        name="weather_features",
        version=1,
        primary_key=["timestamp"],
        event_time="timestamp",
        time_travel_format="ICEBERG",
        description="Fused, imputed, engineered hourly features and 24h-ahead targets",
    )
    fg.insert(df, write_options={"wait_for_job": True})
    return fg


def read_features(fs=None) -> pd.DataFrame:
    """Read engineered features from Hopsworks (returns empty DataFrame if not created yet)."""
    fs = fs or get_fs()
    fg = fs.get_feature_group("weather_features", version=1)
    if fg is None:
        return pd.DataFrame()
    df = fg.read()
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    return df.sort_values("timestamp").reset_index(drop=True)
