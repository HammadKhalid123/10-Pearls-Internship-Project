import numpy as np
import pandas as pd

METRICS = ["aqi", "temperature", "precipitation", "humidity", "uv_index", "wind_speed"]

TARGET_COLS = [
    "aqi",
    "temperature",
    "precipitation",
    "rain_flag",
    "humidity",
    "uv_index",
    "wind_speed",
    "wind_dir_sin",
    "wind_dir_cos",
]


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    df = df.sort_values("timestamp").reset_index(drop=True)
    ts = df["timestamp"]

    # Time features
    df["hour"] = ts.dt.hour.astype(int)
    df["day"] = ts.dt.day.astype(int)
    df["month"] = ts.dt.month.astype(int)
    df["dayofweek"] = ts.dt.dayofweek.astype(int)
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)

    # Circular wind direction encoding
    rad = np.deg2rad(df["wind_direction"])
    df["wind_dir_sin"] = np.sin(rad)
    df["wind_dir_cos"] = np.cos(rad)

    # Derived features (rate of change, rolling means, 24h lag for naive baseline)
    for m in METRICS:
        df[f"{m}_diff1"] = df[m].diff(1)
        df[f"{m}_roll6"] = df[m].rolling(6, min_periods=1).mean()
        df[f"{m}_roll24"] = df[m].rolling(24, min_periods=1).mean()
        df[f"{m}_lag24"] = df[m].shift(24)

    return df


def add_targets(df: pd.DataFrame, horizon: int = 24) -> pd.DataFrame:
    """Create 24-hour-ahead targets by shifting observations backwards.
    The newest `horizon` rows have NaN targets and are used for forecasting only.
    """
    df = df.sort_values("timestamp").reset_index(drop=True)
    for col in TARGET_COLS:
        if col in df.columns:
            df[f"target_{col}"] = df[col].shift(-horizon)
    return df
