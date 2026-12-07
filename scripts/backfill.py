import argparse
from src import config
from src.features.pipeline import run_backfill


def main():
    parser = argparse.ArgumentParser(
        description="Backfill historical weather & air-quality data into Hopsworks Feature Store."
    )
    parser.add_argument(
        "--days",
        type=int,
        default=config.BACKFILL_DAYS,
        help=f"Number of past days to backfill (default: {config.BACKFILL_DAYS})",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run API fetch and feature pipeline locally without pushing to Hopsworks.",
    )
    parser.add_argument(
        "--save-local",
        action="store_true",
        help="Save raw and engineered datasets to data/raw and data/processed as CSV.",
    )
    args = parser.parse_args()

    print(f"[BACKFILL] Fetching {args.days} days for {config.CITY_NAME} ({config.CITY_LAT}, {config.CITY_LON})...")
    raw_df, feat_df = run_backfill(
        days=args.days,
        push_to_hopsworks=not args.dry_run,
        save_local=args.save_local,
    )

    train_rows = feat_df["target_temperature"].notna().sum()
    forecast_only_rows = feat_df["target_temperature"].isna().sum()
    imputed_rows = int(feat_df["was_imputed"].sum())

    print(f"[BACKFILL] Raw rows:           {len(raw_df)}")
    print(f"[BACKFILL] Feature rows:       {len(feat_df)} x {feat_df.shape[1]} cols")
    print(f"[BACKFILL] Date range (UTC):   {feat_df['timestamp'].min()} -> {feat_df['timestamp'].max()}")
    print(f"[BACKFILL] Imputed rows:       {imputed_rows}")
    print(f"[BACKFILL] Training rows:      {train_rows} (have 24h-ahead targets)")
    print(f"[BACKFILL] Forecast-only rows: {forecast_only_rows} (newest 24h, no target yet)")
    if args.dry_run:
        print("[BACKFILL] Dry-run complete (skipped Hopsworks upload).")
    else:
        print("[BACKFILL] Uploaded raw_observations and weather_features to Hopsworks.")


if __name__ == "__main__":
    main()
