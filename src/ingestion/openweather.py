import requests
from src import config

BASE = "https://api.openweathermap.org/data/2.5"


def fetch_openweather() -> dict:
    """Current weather + air pollution from OpenWeather."""
    params = {"lat": config.CITY_LAT, "lon": config.CITY_LON,
              "appid": config.OPENWEATHER_API_KEY, "units": "metric"}
    w = requests.get(f"{BASE}/weather", params=params, timeout=config.REQUEST_TIMEOUT)
    w.raise_for_status()
    w = w.json()

    a = requests.get(f"{BASE}/air_pollution", params=params, timeout=config.REQUEST_TIMEOUT)
    a.raise_for_status()
    comp = a.json()["list"][0]["components"]

    return {
        "ow_temp": w["main"]["temp"],
        "ow_humidity": w["main"]["humidity"],
        "ow_wind_speed": w["wind"]["speed"],
        "ow_wind_deg": w["wind"].get("deg"),
        "ow_precip": w.get("rain", {}).get("1h", 0.0),
        "ow_pm25": comp.get("pm2_5"),
        "ow_pm10": comp.get("pm10"),
        "ow_no2": comp.get("no2"),
        "ow_o3": comp.get("o3"),
    }