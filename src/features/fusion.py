from datetime import datetime, timezone
import numpy as np
import pandas as pd
from src.ingestion.openweather import fetch_openweather
from src.ingestion.aqicn import fetch_aqicn
from src.ingestion.open_meteo import fetch_open_meteo_current

# US EPA PM2.5 (ug/m3) -> AQI breakpoints: (c_low, c_high, i_low, i_high)
_PM25_BREAKPOINTS = [
    (0.0, 12.0, 0, 50),
    (12.1, 35.4, 51, 100),
    (35.5, 55.4, 101, 150),
    (55.5, 150.4, 151, 200),
    (150.5, 250.4, 201, 300),
    (250.5, 350.4, 301, 400),
    (350.5, 500.4, 401, 500),
]

EXPECTED_RAW_COLS = [
    "ow_temp", "om_temp",
    "ow_humidity", "om_humidity",
    "ow_wind_speed", "om_wind_speed",
    "ow_wind_deg", "om_wind_deg",
    "ow_precip", "om_precip",
    "aqicn_aqi", "aqicn_pm25", "aqicn_pm10",
    "ow_pm25", "ow_pm10", "ow_no2", "ow_o3",
    "om_aqi", "om_pm25", "om_pm10", "om_no2", "om_o3", "om_uv",
]


def _pm25_to_us_aqi(pm25: float) -> float:
    """Convert PM2.5 (ug/m3) to US EPA AQI as fallback when AQICN/OM AQI is missing."""
    if pd.isna(pm25) or pm25 < 0:
        return np.nan
    c = min(float(pm25), 500.4)
    for c_lo, c_hi, i_lo, i_hi in _PM25_BREAKPOINTS:
        if c <= c_hi:
            return round(((i_hi - i_lo) / (c_hi - c_lo)) * (c - c_lo) + i_lo, 2)
    return 500.0


def _safe(fn):
    """API fail ho to NaN record, pipeline na toote."""
    try:
        return fn()
    except Exception as e:
        print(f"[WARN] {fn.__name__} failed: {e}")
        return {}


def collect_raw_record() -> dict:
    ts = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
    rec = {"timestamp": ts}
    for fn in (fetch_openweather, fetch_aqicn, fetch_open_meteo_current):
        rec.update(_safe(fn))
    return rec


def fuse(raw: pd.DataFrame) -> pd.DataFrame:
    """Fusion strategy:
    - temp/humidity/wind_speed/precip: average of available sources (OpenWeather + Open-Meteo)
    - wind_direction: OpenWeather priority, fallback Open-Meteo
    - pm25: AQICN priority -> OpenWeather -> Open-Meteo
    - AQI: AQICN priority -> Open-Meteo US AQI -> US EPA AQI estimated from PM2.5
    - UV: Open-Meteo
    Raw source columns are stored separately in raw_observations.
    """
    df = raw.copy()
    for c in EXPECTED_RAW_COLS:
        if c not in df:
            df[c] = np.nan
        else:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    out = pd.DataFrame({"timestamp": pd.to_datetime(df["timestamp"], utc=True)})
    out["temperature"] = df[["ow_temp", "om_temp"]].mean(axis=1)
    out["humidity"] = df[["ow_humidity", "om_humidity"]].mean(axis=1)
    out["wind_speed"] = df[["ow_wind_speed", "om_wind_speed"]].mean(axis=1)
    out["wind_direction"] = df["ow_wind_deg"].fillna(df["om_wind_deg"])
    out["precipitation"] = df[["ow_precip", "om_precip"]].mean(axis=1)
    out["rain_flag"] = np.where(
        out["precipitation"].isna(), np.nan, (out["precipitation"] > 0.1).astype(float)
    )
    out["pm25"] = df["ow_pm25"].fillna(df["om_pm25"])
    pm25_aqi_fallback = out["pm25"].apply(_pm25_to_us_aqi)
    out["aqi"] = df["aqicn_aqi"].fillna(df["om_aqi"]).fillna(pm25_aqi_fallback)
    out["uv_index"] = df["om_uv"]
    return out
