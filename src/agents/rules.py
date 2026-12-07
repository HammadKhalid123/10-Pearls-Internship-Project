from src import config


def evaluate_hazard_rules(forecasts: dict) -> list[dict]:
    """Fixed hazard threshold rules across all six weather & air-quality metrics."""
    hazards = []

    # 1. AQI (US EPA scale)
    aqi = float(forecasts.get("aqi", 0.0))
    if aqi >= 301:
        hazards.append(
            {
                "metric": "aqi",
                "severity": "CRITICAL",
                "value": round(aqi, 1),
                "threshold": ">= 301 (Hazardous)",
                "condition": "Hazardous Air Quality",
            }
        )
    elif aqi >= 201:
        hazards.append(
            {
                "metric": "aqi",
                "severity": "SEVERE",
                "value": round(aqi, 1),
                "threshold": ">= 201 (Very Unhealthy)",
                "condition": "Very Unhealthy Air Quality",
            }
        )
    elif aqi >= 151:
        hazards.append(
            {
                "metric": "aqi",
                "severity": "WARNING",
                "value": round(aqi, 1),
                "threshold": ">= 151 (Unhealthy)",
                "condition": "Unhealthy Air Quality",
            }
        )

    # 2. Temperature (°C)
    temp = float(forecasts.get("temperature", 20.0))
    if temp >= 38.0:
        hazards.append(
            {
                "metric": "temperature",
                "severity": "SEVERE" if temp >= 42.0 else "WARNING",
                "value": round(temp, 1),
                "threshold": ">= 38.0 °C",
                "condition": "Extreme Heat / Heatwave",
            }
        )
    elif temp <= 5.0:
        hazards.append(
            {
                "metric": "temperature",
                "severity": "WARNING",
                "value": round(temp, 1),
                "threshold": "<= 5.0 °C",
                "condition": "Cold Wave",
            }
        )

    # 3. Precipitation (mm) & Rain Probability
    precip = float(forecasts.get("precipitation", 0.0))
    rain_prob = float(forecasts.get("rain_probability", 0.0))
    if precip >= 10.0 or rain_prob >= 0.70:
        hazards.append(
            {
                "metric": "precipitation",
                "severity": "SEVERE" if precip >= 25.0 else "WARNING",
                "value": round(precip, 2),
                "threshold": ">= 10 mm or rain_prob >= 70%",
                "condition": f"Heavy Rain Risk ({rain_prob * 100:.0f}% prob)",
            }
        )

    # 4. Humidity (%)
    hum = float(forecasts.get("humidity", 50.0))
    if hum >= 85.0:
        hazards.append(
            {
                "metric": "humidity",
                "severity": "ADVISORY",
                "value": round(hum, 1),
                "threshold": ">= 85%",
                "condition": "Very High Humidity / Fog Risk",
            }
        )
    elif hum <= 20.0:
        hazards.append(
            {
                "metric": "humidity",
                "severity": "ADVISORY",
                "value": round(hum, 1),
                "threshold": "<= 20%",
                "condition": "Extreme Dryness",
            }
        )

    # 5. UV Index
    uv = float(forecasts.get("uv_index", 0.0))
    if uv >= 8.0:
        hazards.append(
            {
                "metric": "uv_index",
                "severity": "SEVERE" if uv >= 11.0 else "WARNING",
                "value": round(uv, 1),
                "threshold": ">= 8.0 (Very High UV)",
                "condition": "Extreme UV Radiation" if uv >= 11.0 else "Very High UV Radiation",
            }
        )

    # 6. Wind Speed (m/s)
    wind = float(forecasts.get("wind_speed", 0.0))
    if wind >= 10.8:
        hazards.append(
            {
                "metric": "wind_speed",
                "severity": "SEVERE" if wind >= 17.2 else "WARNING",
                "value": round(wind, 2),
                "threshold": ">= 10.8 m/s",
                "condition": "Gale Force Winds" if wind >= 17.2 else "Strong Winds",
            }
        )

    return hazards


def fallback_audience_advisory(hazard: dict) -> dict:
    """Deterministic rule-based advisories when the LLM is unavailable."""
    m = hazard["metric"]
    val = hazard["value"]
    cond = hazard["condition"]

    templates = {
        "aqi": {
            "general_public": f"{cond} (AQI {val}). Limit prolonged outdoor exertion and keep windows closed.",
            "sensitive_groups": f"Children, elderly, and asthma/heart patients should stay indoors and use air purifiers (AQI {val}).",
            "outdoor_workers": f"Wear N95/KN95 respirators, rotate shifts indoors, and schedule heavy labor for lower-AQI hours.",
        },
        "temperature": {
            "general_public": f"{cond} ({val}°C). Stay hydrated and avoid peak afternoon exposure.",
            "sensitive_groups": f"Check on elderly and young children frequently; stay in climate-controlled rooms ({val}°C).",
            "outdoor_workers": f"Enforce mandatory shade/hydration breaks every 30 minutes and monitor for heat/cold stress.",
        },
        "precipitation": {
            "general_public": f"{cond} ({val} mm). Carry rain gear and allow extra travel time on wet roads.",
            "sensitive_groups": f"Avoid unnecessary travel during heavy downpours and watch for slippery walkways.",
            "outdoor_workers": f"Secure loose equipment, pause electrical outdoor tasks, and wear waterproof visibility gear.",
        },
        "humidity": {
            "general_public": f"{cond} ({val}%). Expect reduced visibility in fog or muggy conditions; drive cautiously.",
            "sensitive_groups": f"High/low humidity ({val}%) may irritate airways; keep inhalers or hydration handy.",
            "outdoor_workers": f"Monitor visibility and heat-index fatigue; use anti-fog eye protection if needed.",
        },
        "uv_index": {
            "general_public": f"{cond} (UV {val}). Apply SPF 30+ sunscreen, sunglasses, and seek shade midday.",
            "sensitive_groups": f"Avoid direct sun between 10 AM and 4 PM; wear protective clothing.",
            "outdoor_workers": f"Wear UPF-rated long sleeves, wide-brim hats, UV sunglasses, and reapply sunscreen every 2 hours.",
        },
        "wind_speed": {
            "general_public": f"{cond} ({val} m/s). Secure outdoor items and watch for falling branches.",
            "sensitive_groups": f"Stay indoors away from loose structures and blowing dust ({val} m/s).",
            "outdoor_workers": f"Halt high-altitude/crane operations and anchor scaffolding securely.",
        },
    }
    return templates.get(
        m,
        {
            "general_public": f"{cond} ({val}). Take standard weather precautions.",
            "sensitive_groups": f"{cond} ({val}). Limit exposure and monitor local updates.",
            "outdoor_workers": f"{cond} ({val}). Follow site safety protocols.",
        },
    )


def fallback_weather_report(forecasts: dict, alerts: list[dict], target_ts: str) -> str:
    """Deterministic news-style weather report fallback."""
    city = config.CITY_NAME
    aqi = forecasts.get("aqi", 0.0)
    temp = forecasts.get("temperature", 0.0)
    hum = forecasts.get("humidity", 0.0)
    precip = forecasts.get("precipitation", 0.0)
    rain_p = forecasts.get("rain_probability", 0.0) * 100.0
    uv = forecasts.get("uv_index", 0.0)
    wind = forecasts.get("wind_speed", 0.0)
    wdir = forecasts.get("wind_direction", 0.0)

    alert_summary = (
        f"{len(alerts)} active weather/air-quality alert(s): "
        + ", ".join(f"{a['condition']} ({a['severity']})" for a in alerts)
        if alerts
        else "No hazardous weather alerts are currently active."
    )

    return (
        f"HEADLINE: {city} 24-Hour Weather & Air Quality Outlook ({target_ts[:16]} UTC)\n\n"
        f"{city} is forecast to experience temperatures around {temp:.1f}°C with relative humidity near "
        f"{hum:.0f}% over the next 24 hours. Winds are expected at {wind:.1f} m/s from {wdir:.0f}°, "
        f"with precipitation estimated at {precip:.2f} mm ({rain_p:.0f}% chance of rain) and a UV index of {uv:.1f}. "
        f"Air quality is projected at US AQI {aqi:.0f}.\n\n"
        f"ADVISORIES: {alert_summary}"
    )
