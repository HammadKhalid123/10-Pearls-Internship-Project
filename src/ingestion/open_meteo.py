import pandas as pd
import requests
from src import config

WEATHER_VARS = "temperature_2m,relative_humidity_2m,precipitation,wind_speed_10m,wind_direction_10m"
CURRENT_VARS = f"{WEATHER_VARS},uv_index"
AQ_VARS = "us_aqi,pm2_5,pm10,nitrogen_dioxide,ozone,uv_index"


def fetch_open_meteo_current() -> dict:
    """Current weather + UV index from Open-Meteo Forecast API."""
    r = requests.get(
        "https://api.open-meteo.com/v1/forecast",
        params={
            "latitude": config.CITY_LAT,
            "longitude": config.CITY_LON,
            "current": CURRENT_VARS,
            "wind_speed_unit": "ms",
            "timezone": "UTC",
        },
        timeout=config.REQUEST_TIMEOUT,
    )
    r.raise_for_status()
    c = r.json()["current"]
    return {
        "om_temp": c.get("temperature_2m"),
        "om_humidity": c.get("relative_humidity_2m"),
        "om_precip": c.get("precipitation"),
        "om_wind_speed": c.get("wind_speed_10m"),
        "om_wind_deg": c.get("wind_direction_10m"),
        "om_uv": c.get("uv_index"),
    }


def fetch_open_meteo_history(start: str, end: str) -> pd.DataFrame:
    """Historical hourly weather + air quality + UV for backfill.
    start/end format: 'YYYY-MM-DD' (UTC).
    """
    w_resp = requests.get(
        "https://archive-api.open-meteo.com/v1/archive",
        params={
            "latitude": config.CITY_LAT,
            "longitude": config.CITY_LON,
            "start_date": start,
            "end_date": end,
            "hourly": WEATHER_VARS,
            "wind_speed_unit": "ms",
            "timezone": "UTC",
        },
        timeout=60,
    )
    w_resp.raise_for_status()
    w_df = pd.DataFrame(w_resp.json()["hourly"]).rename(
        columns={
            "time": "timestamp",
            "temperature_2m": "om_temp",
            "relative_humidity_2m": "om_humidity",
            "precipitation": "om_precip",
            "wind_speed_10m": "om_wind_speed",
            "wind_direction_10m": "om_wind_deg",
        }
    )
    w_df["timestamp"] = pd.to_datetime(w_df["timestamp"], utc=True)

    aq_resp = requests.get(
        "https://air-quality-api.open-meteo.com/v1/air-quality",
        params={
            "latitude": config.CITY_LAT,
            "longitude": config.CITY_LON,
            "start_date": start,
            "end_date": end,
            "hourly": AQ_VARS,
            "timezone": "UTC",
        },
        timeout=60,
    )
    aq_resp.raise_for_status()
    aq_df = pd.DataFrame(aq_resp.json()["hourly"]).rename(
        columns={
            "time": "timestamp",
            "us_aqi": "om_aqi",
            "pm2_5": "om_pm25",
            "pm10": "om_pm10",
            "nitrogen_dioxide": "om_no2",
            "ozone": "om_o3",
            "uv_index": "om_uv",
        }
    )
    aq_df["timestamp"] = pd.to_datetime(aq_df["timestamp"], utc=True)

    df = pd.merge(w_df, aq_df, on="timestamp", how="outer")
    return df.sort_values("timestamp").reset_index(drop=True)


def fetch_open_meteo_recent(past_days: int = 5) -> pd.DataFrame:
    """Fetch recent hourly weather + air quality + UV up to the current UTC hour.
    Used to patch the 2-5 day lag of the ERA5 archive API during backfill.
    """
    now_utc = pd.Timestamp.now(tz="UTC").floor("h")

    w_resp = requests.get(
        "https://api.open-meteo.com/v1/forecast",
        params={
            "latitude": config.CITY_LAT,
            "longitude": config.CITY_LON,
            "past_days": past_days,
            "forecast_days": 1,
            "hourly": CURRENT_VARS,
            "wind_speed_unit": "ms",
            "timezone": "UTC",
        },
        timeout=60,
    )
    w_resp.raise_for_status()
    w_df = pd.DataFrame(w_resp.json()["hourly"]).rename(
        columns={
            "time": "timestamp",
            "temperature_2m": "om_temp",
            "relative_humidity_2m": "om_humidity",
            "precipitation": "om_precip",
            "wind_speed_10m": "om_wind_speed",
            "wind_direction_10m": "om_wind_deg",
            "uv_index": "om_uv",
        }
    )
    w_df["timestamp"] = pd.to_datetime(w_df["timestamp"], utc=True)

    aq_resp = requests.get(
        "https://air-quality-api.open-meteo.com/v1/air-quality",
        params={
            "latitude": config.CITY_LAT,
            "longitude": config.CITY_LON,
            "past_days": past_days,
            "forecast_days": 1,
            "hourly": AQ_VARS,
            "timezone": "UTC",
        },
        timeout=60,
    )
    aq_resp.raise_for_status()
    aq_df = pd.DataFrame(aq_resp.json()["hourly"]).rename(
        columns={
            "time": "timestamp",
            "us_aqi": "om_aqi",
            "pm2_5": "om_pm25",
            "pm10": "om_pm10",
            "nitrogen_dioxide": "om_no2",
            "ozone": "om_o3",
            "uv_index": "om_uv_aq",
        }
    )
    aq_df["timestamp"] = pd.to_datetime(aq_df["timestamp"], utc=True)

    df = pd.merge(w_df, aq_df, on="timestamp", how="outer")
    df["om_uv"] = df["om_uv"].fillna(df.pop("om_uv_aq"))
    df = df[df["timestamp"] <= now_utc]
    return df.sort_values("timestamp").reset_index(drop=True)

