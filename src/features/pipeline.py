from datetime import datetime, timedelta, timezone
from pathlib import Path
import pandas as pd

from src import config
from src.ingestion.open_meteo import fetch_open_meteo_history, fetch_open_meteo_recent
from src.features.fusion import collect_raw_record, fuse
from src.features.imputation import impute
from src.features.engineering import add_features, add_targets
from src.features import store


def build_feature_dataset(raw_df: pd.DataFrame, horizon: int = 24) -> pd.DataFrame:
    """Unified feature pipeline used by both historical backfill and live hourly ingestion:
    raw -> fuse -> impute -> time/derived features -> 24h-ahead targets.
    """
    fused = fuse(raw_df)
    imputed = impute(fused)
    featured = add_features(imputed)
    with_targets = add_targets(featured, horizon=horizon)
    return with_targets


def fetch_backfill_raw(days: int = None) -> pd.DataFrame:
    """Fetch `days` of hourly historical data up to the current UTC hour,
    patching the recent ERA5 archive lag with Open-Meteo Forecast past_days.
    """
    days = days or config.BACKFILL_DAYS
    now_utc = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
    start_date = (now_utc - timedelta(days=days)).strftime("%Y-%m-%d")
    archive_end = (now_utc - timedelta(days=2)).strftime("%Y-%m-%d")

    parts = []
    if days > 2:
        hist_df = fetch_open_meteo_history(start_date, archive_end)
        parts.append(hist_df)

    recent_df = fetch_open_meteo_recent(past_days=min(5, days))
    parts.append(recent_df)

    combined = pd.concat(parts, ignore_index=True)
    combined["timestamp"] = pd.to_datetime(combined["timestamp"], utc=True)
    combined = (
        combined.sort_values("timestamp")
        .drop_duplicates(subset=["timestamp"], keep="last")
        .reset_index(drop=True)
    )
    # Trim to exact requested window
    cutoff = pd.Timestamp(now_utc - timedelta(days=days))
    combined = combined[(combined["timestamp"] >= cutoff) & (combined["timestamp"] <= pd.Timestamp(now_utc))]
    return combined.reset_index(drop=True)


def run_backfill(
    days: int = None,
    push_to_hopsworks: bool = True,
    save_local: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run historical backfill through the unified feature pipeline."""
    raw_df = fetch_backfill_raw(days=days)
    features_df = build_feature_dataset(raw_df, horizon=24)

    if save_local:
        raw_dir = Path("data/raw")
        proc_dir = Path("data/processed")
        raw_dir.mkdir(parents=True, exist_ok=True)
        proc_dir.mkdir(parents=True, exist_ok=True)
        raw_df.to_csv(raw_dir / "backfill_raw.csv", index=False)
        features_df.to_csv(proc_dir / "backfill_features.csv", index=False)

    if push_to_hopsworks:
        fs = store.get_fs()
        store.write_raw(raw_df, fs=fs)
        store.write_features(features_df, fs=fs)

    return raw_df, features_df


def run_hourly_ingestion(push_to_hopsworks: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run one hourly live ingestion cycle:
    1. Collect live record from OpenWeather, AQICN, and Open-Meteo.
    2. Write raw observation to Hopsworks `raw_observations`.
    3. Read recent 72h raw history so rolling/lag/diff features and 24h-ago targets are exact.
    4. Run unified feature pipeline and upsert updated rows (last 48h) to `weather_features`.
    """
    live_raw = pd.DataFrame([collect_raw_record()])
    live_raw["timestamp"] = pd.to_datetime(live_raw["timestamp"], utc=True)

    if not push_to_hopsworks:
        features_df = build_feature_dataset(live_raw, horizon=24)
        return live_raw, features_df

    fs = store.get_fs()
    store.write_raw(live_raw, fs=fs)

    hist_raw = store.read_raw(fs=fs)
    cutoff = live_raw["timestamp"].iloc[0] - pd.Timedelta(hours=72)
    recent_raw = hist_raw[hist_raw["timestamp"] >= cutoff]
    combined_raw = (
        pd.concat([recent_raw, live_raw], ignore_index=True)
        .sort_values("timestamp")
        .drop_duplicates(subset=["timestamp"], keep="last")
        .reset_index(drop=True)
    )

    full_features = build_feature_dataset(combined_raw, horizon=24)
    # Upsert the newest 48h (updates 24h-ago targets + inserts current hour)
    upsert_cutoff = live_raw["timestamp"].iloc[0] - pd.Timedelta(hours=48)
    to_upsert = full_features[full_features["timestamp"] >= upsert_cutoff].reset_index(drop=True)
    store.write_features(to_upsert, fs=fs)

    return live_raw, to_upsert
