import pandas as pd

CORE_METRICS = [
    "aqi",
    "temperature",
    "precipitation",
    "humidity",
    "uv_index",
    "wind_speed",
    "wind_direction",
]


def impute(df: pd.DataFrame) -> pd.DataFrame:
    """Documented imputation strategy:
    1. Deduplicate timestamps and enforce a strict 1-hour UTC grid so API gaps are explicit.
    2. Flag rows with any missing core metric (`was_imputed = 1`).
    3. Short gaps (<=3h): time-based linear interpolation.
    4. Medium gaps (<=6h): forward fill.
    5. Remaining gaps: column median (fallback 0.0 if entire column is empty).
    6. Circular `wind_direction`: forward-fill then back-fill (fallback 0.0).
    7. Recompute `rain_flag` from imputed `precipitation` for consistency.
    """
    df = df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    df = df.sort_values("timestamp").drop_duplicates(subset=["timestamp"], keep="last")
    df = df.set_index("timestamp").resample("1h").asfreq()

    present_core = [c for c in CORE_METRICS if c in df.columns]
    df["was_imputed"] = df[present_core].isna().any(axis=1).astype(int)

    num = [c for c in df.columns if c not in ("wind_direction", "was_imputed", "rain_flag")]
    df[num] = df[num].interpolate(method="time", limit=3)
    df[num] = df[num].ffill(limit=6)
    medians = df[num].median().fillna(0.0)
    df[num] = df[num].fillna(medians)

    if "wind_direction" in df.columns:
        df["wind_direction"] = df["wind_direction"].ffill().bfill().fillna(0.0) % 360.0

    if "precipitation" in df.columns:
        df["precipitation"] = df["precipitation"].clip(lower=0.0)
        df["rain_flag"] = (df["precipitation"] > 0.1).astype(int)
    else:
        df["rain_flag"] = 0

    return df.reset_index()
