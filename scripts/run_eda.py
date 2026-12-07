import argparse
from pathlib import Path
import pandas as pd

from src.features import store
from src.analytics.eda import generate_eda_artifacts


def main():
    parser = argparse.ArgumentParser(description="Run EDA on weather features dataset.")
    parser.add_argument(
        "--source",
        choices=["hopsworks", "local"],
        default="local",
        help="Read features from Hopsworks or local backfill CSV (default: local).",
    )
    parser.add_argument(
        "--local-path",
        default="data/processed/backfill_features.csv",
        help="Path to local features CSV when --source local is used.",
    )
    parser.add_argument("--out-dir", default="artifacts/eda", help="Output directory for EDA artifacts.")
    args = parser.parse_args()

    if args.source == "hopsworks":
        df = store.read_features()
    else:
        path = Path(args.local_path)
        if not path.exists():
            raise FileNotFoundError(f"Local dataset not found at {path}. Run scripts/backfill.py --save-local first.")
        df = pd.read_csv(path)

    summary = generate_eda_artifacts(df, out_dir=args.out_dir)
    print(f"[EDA] Analyzed {summary['rows']} rows ({summary['start_utc']} -> {summary['end_utc']})")
    print(f"[EDA] Imputed hours: {summary['imputed_hours']} | Rain hours: {summary['rain_hours']} ({summary['rain_rate_pct']}%)")
    for m, stats in summary["metrics"].items():
        print(
            f"  - {m:14s}: mean={stats['mean']:7.2f}, std={stats['std']:6.2f}, "
            f"min={stats['min']:6.2f}, max={stats['max']:6.2f}, outliers={stats['iqr_outliers']}"
        )
    print(f"[EDA] Saved summary & plots to {args.out_dir}/")


if __name__ == "__main__":
    main()
