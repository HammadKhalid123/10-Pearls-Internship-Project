import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd

from src.features import store
from src.training.evaluate import (
    angular_mae_deg,
    compare_against_baseline,
    regression_metrics,
    time_train_val_split,
)
from src.training.models import (
    LSTMModel,
    NaiveBaselineModel,
    RainProbabilityModel,
    RandomForestModel,
    RidgeModel,
    SARIMAXModel,
    get_feature_columns,
)
from src.training.explain import explain_metric_model, save_shap_summary
from src.training.registry import register_if_better

REGRESSION_METRICS = [
    "aqi",
    "temperature",
    "precipitation",
    "humidity",
    "uv_index",
    "wind_speed",
    "wind_dir_sin",
    "wind_dir_cos",
]

SHAP_METRICS = ["aqi", "temperature", "precipitation", "humidity", "uv_index", "wind_speed"]


def train_all(
    df: pd.DataFrame,
    upload_to_hopsworks: bool = True,
    run_shap: bool = True,
    lstm_epochs: int = 25,
) -> dict:
    df = df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    df = df.sort_values("timestamp").reset_index(drop=True)

    # Drop newest 24h forecast-only rows (NaN targets) and initial warmup rows (NaN lag24)
    target_cols = [f"target_{m}" for m in REGRESSION_METRICS + ["rain_flag"] if f"target_{m}" in df.columns]
    train_pool = df.dropna(subset=target_cols + ["temperature_lag24"]).reset_index(drop=True)
    feature_cols = get_feature_columns(train_pool)

    train_df, val_df = time_train_val_split(train_pool, val_ratio=0.2)
    print(
        f"[TRAIN] Dataset: {len(train_pool)} labeled rows "
        f"(train={len(train_df)}, val={len(val_df)}, features={len(feature_cols)})"
    )

    report = {
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "train_rows": len(train_df),
        "val_rows": len(val_df),
        "feature_count": len(feature_cols),
        "metrics": {},
        "registry_decisions": {},
    }
    shap_results = {}
    val_preds_wind = {}

    for metric in REGRESSION_METRICS:
        target_col = f"target_{metric}"
        y_val = val_df[target_col].to_numpy(dtype=float)

        # 1. Naive 24h-ago baseline
        baseline = NaiveBaselineModel(source_col=metric).fit(train_df, target_col)
        base_metrics = regression_metrics(y_val, baseline.predict(val_df))

        # 2. Candidate models across all 3 required families
        candidates = [
            SARIMAXModel(metric=metric),
            RidgeModel(feature_cols=feature_cols, alpha=10.0),
            RandomForestModel(feature_cols=feature_cols),
            LSTMModel(feature_cols=feature_cols, seq_len=24, epochs=lstm_epochs),
        ]

        results = {"naive_24h": base_metrics}
        fitted = {}
        best_name, best_model, best_metrics = None, None, None
        best_pred = None

        for cand in candidates:
            cand.fit(train_df, target_col)
            pred = cand.predict(val_df, context_df=train_df)
            if metric in ("aqi", "precipitation", "uv_index", "wind_speed"):
                pred = np.clip(pred, 0.0, None)
            elif metric == "humidity":
                pred = np.clip(pred, 0.0, 100.0)

            m_eval = compare_against_baseline(regression_metrics(y_val, pred), base_metrics)
            results[cand.name] = {"family": cand.family, **m_eval}
            fitted[cand.name] = cand

            if best_metrics is None or m_eval["rmse"] < best_metrics["rmse"]:
                best_name = cand.name
                best_model = cand
                best_metrics = m_eval
                best_pred = pred

        if metric in ("wind_dir_sin", "wind_dir_cos"):
            val_preds_wind[metric] = best_pred

        decision = register_if_better(
            metric=metric,
            model_wrapper=best_model,
            val_metrics=best_metrics,
            feature_cols=feature_cols,
            upload_to_hopsworks=upload_to_hopsworks,
        )

        report["metrics"][metric] = {
            "best_model": best_name,
            "best_family": best_model.family,
            "models": results,
        }
        report["registry_decisions"][metric] = decision

        print(
            f"[TRAIN] {metric:14s} | best={best_name:13s} "
            f"RMSE={best_metrics['rmse']:.4f} (baseline={base_metrics['rmse']:.4f}, "
            f"impr={best_metrics['rmse_improvement_vs_baseline_pct']:+.1f}%) "
            f"| MAE={best_metrics['mae']:.4f} | R2={best_metrics['r2']:.4f} "
            f"| champion_updated={decision['replaced_champion']}"
        )

        # SHAP explainability for the 6 primary weather & AQI metrics
        if run_shap and metric in SHAP_METRICS:
            shap_model = best_model if isinstance(best_model, (RandomForestModel, RidgeModel)) else fitted["random_forest"]
            shap_results[metric] = explain_metric_model(
                metric=metric,
                model_wrapper=shap_model,
                X_background=train_df[feature_cols],
                X_eval=val_df[feature_cols],
            )

    # Rain probability classifier (`target_rain_flag`)
    if "target_rain_flag" in train_df.columns:
        y_val_rain = val_df["target_rain_flag"].to_numpy(dtype=float)
        base_rain = NaiveBaselineModel(source_col="rain_flag").fit(train_df, "target_rain_flag")
        base_rain_m = regression_metrics(y_val_rain, base_rain.predict(val_df))

        rain_clf = RainProbabilityModel(feature_cols=feature_cols).fit(train_df, "target_rain_flag")
        rain_probs = rain_clf.predict(val_df)
        rain_eval = compare_against_baseline(regression_metrics(y_val_rain, rain_probs), base_rain_m)
        rain_dec = register_if_better(
            metric="rain_flag",
            model_wrapper=rain_clf,
            val_metrics=rain_eval,
            feature_cols=feature_cols,
            upload_to_hopsworks=upload_to_hopsworks,
        )
        report["metrics"]["rain_probability"] = {
            "best_model": rain_clf.name,
            "best_family": rain_clf.family,
            "models": {"naive_24h": base_rain_m, rain_clf.name: {"family": rain_clf.family, **rain_eval}},
        }
        report["registry_decisions"]["rain_flag"] = rain_dec
        print(
            f"[TRAIN] {'rain_prob':14s} | best={rain_clf.name:13s} "
            f"RMSE={rain_eval['rmse']:.4f} (baseline={base_rain_m['rmse']:.4f})"
        )

    # Reconstructed circular wind direction angular MAE
    if "wind_dir_sin" in val_preds_wind and "wind_dir_cos" in val_preds_wind:
        w_mae = angular_mae_deg(
            val_df["target_wind_dir_sin"].to_numpy(),
            val_df["target_wind_dir_cos"].to_numpy(),
            val_preds_wind["wind_dir_sin"],
            val_preds_wind["wind_dir_cos"],
        )
        report["wind_direction_angular_mae_deg"] = w_mae
        print(f"[TRAIN] Wind direction circular MAE: {w_mae:.2f} deg")

    if run_shap and shap_results:
        save_shap_summary(shap_results)

    out_dir = Path("artifacts/training")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "training_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description="Train AgentWeather forecasting models across 3 families.")
    parser.add_argument(
        "--source",
        choices=["hopsworks", "local"],
        default="hopsworks",
        help="Load features from Hopsworks or local backfill CSV.",
    )
    parser.add_argument(
        "--local-path",
        default="data/processed/backfill_features.csv",
        help="Path to local features CSV when --source local.",
    )
    parser.add_argument(
        "--no-registry-upload",
        action="store_true",
        help="Skip uploading champions to Hopsworks Model Registry (local registry still updates).",
    )
    parser.add_argument("--skip-shap", action="store_true", help="Skip SHAP generation.")
    parser.add_argument("--lstm-epochs", type=int, default=25, help="Training epochs for PyTorch LSTM.")
    args = parser.parse_args()

    if args.source == "hopsworks":
        df = store.read_features()
    else:
        path = Path(args.local_path)
        if not path.exists():
            raise FileNotFoundError(f"Local dataset not found at {path}. Run scripts/backfill.py --save-local first.")
        df = pd.read_csv(path)

    train_all(
        df,
        upload_to_hopsworks=not args.no_registry_upload,
        run_shap=not args.skip_shap,
        lstm_epochs=args.lstm_epochs,
    )


if __name__ == "__main__":
    main()
