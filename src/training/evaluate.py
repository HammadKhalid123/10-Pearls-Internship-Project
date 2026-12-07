import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Compute RMSE, MAE, and R2 for regression targets."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mask = ~(np.isnan(y_true) | np.isnan(y_pred))
    y_true, y_pred = y_true[mask], y_pred[mask]
    if len(y_true) == 0:
        return {"rmse": float("nan"), "mae": float("nan"), "r2": float("nan")}

    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    # Avoid misleading -inf R2 when validation target has zero variance (e.g. zero rain)
    r2 = float(r2_score(y_true, y_pred)) if np.std(y_true) > 1e-9 else 0.0
    return {
        "rmse": round(rmse, 4),
        "mae": round(mae, 4),
        "r2": round(r2, 4),
    }


def angular_mae_deg(sin_true, cos_true, sin_pred, cos_pred) -> float:
    """Circular angular MAE in degrees (0-180) from wind direction sin/cos components."""
    a_true = np.degrees(np.arctan2(sin_true, cos_true)) % 360.0
    a_pred = np.degrees(np.arctan2(sin_pred, cos_pred)) % 360.0
    diff = np.abs(a_true - a_pred)
    circ_diff = np.minimum(diff, 360.0 - diff)
    return round(float(np.mean(circ_diff)), 2)


def time_train_val_split(df: pd.DataFrame, val_ratio: float = 0.2) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Chronological train/validation split (no shuffling, zero leakage)."""
    df = df.sort_values("timestamp").reset_index(drop=True)
    split_idx = int(len(df) * (1.0 - val_ratio))
    return df.iloc[:split_idx].reset_index(drop=True), df.iloc[split_idx:].reset_index(drop=True)


def compare_against_baseline(model_metrics: dict, baseline_metrics: dict) -> dict:
    """Compare model RMSE against naive 24h-ago baseline."""
    b_rmse = baseline_metrics["rmse"]
    m_rmse = model_metrics["rmse"]
    if b_rmse > 1e-9:
        improvement_pct = round(100.0 * (b_rmse - m_rmse) / b_rmse, 2)
    else:
        improvement_pct = 0.0
    return {
        **model_metrics,
        "beats_baseline": bool(m_rmse < b_rmse),
        "rmse_improvement_vs_baseline_pct": improvement_pct,
    }
