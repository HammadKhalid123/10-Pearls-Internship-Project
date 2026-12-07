import json
from pathlib import Path
import numpy as np
import pandas as pd
import shap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.training.models import RandomForestModel, RidgeModel


def explain_metric_model(
    metric: str,
    model_wrapper,
    X_background: pd.DataFrame,
    X_eval: pd.DataFrame,
    out_dir: str = "artifacts/shap",
    max_samples: int = 120,
) -> list[dict]:
    """Compute SHAP feature importances and save bar plot for a trained metric model."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    X_bg = X_background.fillna(0.0).tail(min(len(X_background), 150))
    X_ev = X_eval.fillna(0.0).tail(min(len(X_eval), max_samples))

    if isinstance(model_wrapper, RandomForestModel):
        explainer = shap.TreeExplainer(model_wrapper.model)
        shap_vals = explainer.shap_values(X_ev)
    elif isinstance(model_wrapper, RidgeModel):
        scaler = model_wrapper.pipeline.named_steps["scaler"]
        ridge = model_wrapper.pipeline.named_steps["model"]
        explainer = shap.LinearExplainer(ridge, scaler.transform(X_bg))
        shap_vals = explainer.shap_values(scaler.transform(X_ev))
    else:
        # Fallback for non-tree/non-linear models
        bg_sample = shap.sample(X_bg, min(30, len(X_bg)))
        ev_sample = X_ev.tail(min(30, len(X_ev)))
        explainer = shap.KernelExplainer(
            lambda arr: model_wrapper.predict(pd.DataFrame(arr, columns=X_ev.columns)),
            bg_sample,
        )
        shap_vals = explainer.shap_values(ev_sample, nsamples=50)
        X_ev = ev_sample

    shap_vals = np.asarray(shap_vals, dtype=float)
    mean_abs = np.abs(shap_vals).mean(axis=0)
    order = np.argsort(mean_abs)[::-1]

    top_features = [
        {"feature": str(X_ev.columns[i]), "mean_abs_shap": round(float(mean_abs[i]), 4)}
        for i in order[:12]
    ]

    # Save clean horizontal bar plot of top 10 SHAP features
    top10 = top_features[:10][::-1]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.barh([d["feature"] for d in top10], [d["mean_abs_shap"] for d in top10], color="#2563eb")
    ax.set_xlabel("Mean |SHAP value| (impact on 24h forecast)")
    ax.set_title(f"SHAP Feature Importance — {metric} ({model_wrapper.name})", fontweight="bold")
    fig.tight_layout()
    fig.savefig(out / f"shap_{metric}.png", dpi=130)
    plt.close(fig)

    return top_features


def save_shap_summary(shap_results: dict, out_dir: str = "artifacts/shap"):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "shap_importance.json").write_text(json.dumps(shap_results, indent=2), encoding="utf-8")
