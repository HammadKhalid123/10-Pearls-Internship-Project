import requests
from src import config


def fetch_aqicn() -> dict:
    url = f"https://api.waqi.info/feed/{config.CITY_NAME.lower()}/"
    r = requests.get(url, params={"token": config.AQICN_API_KEY},
                     timeout=config.REQUEST_TIMEOUT)
    r.raise_for_status()
    body = r.json()
    if body.get("status") != "ok":
        raise ValueError(f"AQICN error: {body}")
    d = body["data"]
    iaqi = d.get("iaqi", {})
    get = lambda k: iaqi.get(k, {}).get("v")
    return {
        "aqicn_aqi": d.get("aqi"),
        "aqicn_pm25": get("pm25"),
        "aqicn_pm10": get("pm10"),
    }