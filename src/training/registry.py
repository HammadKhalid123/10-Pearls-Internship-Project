import json
from datetime import datetime, timezone
from pathlib import Path
import joblib

from src import config
from src.features import store

LOCAL_REGISTRY_DIR = Path("models/registry")
MANIFEST_PATH = LOCAL_REGISTRY_DIR / "manifest.json"


def _load_local_manifest() -> dict:
    if MANIFEST_PATH.exists():
        return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    return {}


def _save_local_manifest(manifest: dict):
    LOCAL_REGISTRY_DIR.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def _get_hopsworks_champion_rmse(mr, model_name: str) -> float | None:
    try:
        models = mr.get_models(model_name)
        if not models:
            return None
        best = max(models, key=lambda m: m.version)
        metrics = best.training_metrics or {}
        val = metrics.get("rmse")
        return float(val) if val is not None else None
    except Exception:
        return None


def register_if_better(
    metric: str,
    model_wrapper,
    val_metrics: dict,
    feature_cols: list[str],
    upload_to_hopsworks: bool = True,
) -> dict:
    """Champion/Challenger registry logic:
    Replace the current champion ONLY when the new model achieves a strictly lower validation RMSE.
    Always maintains local registry under `models/registry/` and optionally uploads to Hopsworks Model Registry.
    """
    model_name = f"agentweather_{metric}"
    new_rmse = float(val_metrics["rmse"])
    manifest = _load_local_manifest()
    prev_entry = manifest.get(metric)
    prev_local_rmse = float(prev_entry["metrics"]["rmse"]) if prev_entry else None

    mr = None
    prev_hw_rmse = None
    if upload_to_hopsworks and config.HOPSWORKS_API_KEY and config.HOPSWORKS_PROJECT:
        try:
            mr = store.get_project().get_model_registry()
            prev_hw_rmse = _get_hopsworks_champion_rmse(mr, model_name)
        except Exception as e:
            print(f"[WARN] Hopsworks Model Registry unavailable for {metric}: {e}")
            mr = None

    current_best_rmse = prev_hw_rmse if mr is not None else prev_local_rmse
    improved = current_best_rmse is None or (new_rmse < current_best_rmse)

    decision = {
        "metric": metric,
        "candidate_model": model_wrapper.name,
        "candidate_family": model_wrapper.family,
        "candidate_rmse": new_rmse,
        "previous_champion_rmse": current_best_rmse,
        "replaced_champion": improved,
        "uploaded_to_hopsworks": False,
    }

    if not improved:
        return decision

    # Save champion artifact locally
    artifact_dir = LOCAL_REGISTRY_DIR / metric
    artifact_dir.mkdir(parents=True, exist_ok=True)
    model_path = artifact_dir / "model.joblib"
    metadata_path = artifact_dir / "metadata.json"

    joblib.dump(model_wrapper, model_path)
    metadata = {
        "metric": metric,
        "model_name": model_wrapper.name,
        "model_family": model_wrapper.family,
        "metrics": val_metrics,
        "feature_cols": feature_cols,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    manifest[metric] = metadata
    _save_local_manifest(manifest)

    # Upload to Hopsworks Model Registry if connected
    if mr is not None:
        try:
            hw_model = mr.python.create_model(
                name=model_name,
                metrics={
                    "rmse": float(val_metrics["rmse"]),
                    "mae": float(val_metrics["mae"]),
                    "r2": float(val_metrics["r2"]),
                },
                description=f"AgentWeather 24h-ahead champion ({model_wrapper.name}, {model_wrapper.family}) for {metric}",
            )
            hw_model.save(str(artifact_dir), keep_original_files=True)
            decision["uploaded_to_hopsworks"] = True
        except Exception as e:
            print(f"[WARN] Failed uploading {model_name} to Hopsworks: {e}")

    return decision


def load_champion_model(metric: str, prefer_hopsworks: bool = False):
    """Load the registered champion model for a metric (from Hopsworks or local registry)."""
    if prefer_hopsworks and config.HOPSWORKS_API_KEY and config.HOPSWORKS_PROJECT:
        try:
            mr = store.get_project().get_model_registry()
            models = mr.get_models(f"agentweather_{metric}")
            if models:
                best = max(models, key=lambda m: m.version)
                dl_dir = Path(best.download())
                return joblib.load(dl_dir / "model.joblib")
        except Exception as e:
            print(f"[WARN] Falling back to local registry for {metric}: {e}")

    local_path = LOCAL_REGISTRY_DIR / metric / "model.joblib"
    if not local_path.exists():
        raise FileNotFoundError(f"No champion model found for '{metric}' at {local_path}")
    return joblib.load(local_path)
