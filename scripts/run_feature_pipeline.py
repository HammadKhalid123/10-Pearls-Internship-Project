import argparse
from src import config
from src.features.pipeline import run_hourly_ingestion


def main():
    parser = argparse.ArgumentParser(
        description="Run the hourly live weather ingestion and feature pipeline."
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Collect live APIs and run feature pipeline locally without pushing to Hopsworks.",
    )
    args = parser.parse_args()

    print(f"[HOURLY] Running live ingestion for {config.CITY_NAME}...")
    raw_df, feat_df = run_hourly_ingestion(push_to_hopsworks=not args.dry_run)

    latest = feat_df.iloc[-1]
    print(f"[HOURLY] Timestamp (UTC): {latest['timestamp']}")
    print(
        f"[HOURLY] Temp={latest['temperature']:.2f}C | Humidity={latest['humidity']:.1f}% | "
        f"AQI={latest['aqi']:.1f} | UV={latest['uv_index']:.2f} | "
        f"Wind={latest['wind_speed']:.2f} m/s @ {latest['wind_direction']:.0f} deg | "
        f"Precip={latest['precipitation']:.2f} mm"
    )
    if args.dry_run:
        print("[HOURLY] Dry-run complete (skipped Hopsworks upload).")
    else:
        print(f"[HOURLY] Upserted {len(feat_df)} feature rows to Hopsworks.")


if __name__ == "__main__":
    main()
