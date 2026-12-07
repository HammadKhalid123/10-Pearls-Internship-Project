import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

EDA_METRICS = [
    ("aqi", "AQI (US Index)"),
    ("temperature", "Temperature (°C)"),
    ("precipitation", "Precipitation (mm)"),
    ("humidity", "Humidity (%)"),
    ("uv_index", "UV Index"),
    ("wind_speed", "Wind Speed (m/s)"),
]


def compute_eda_summary(df: pd.DataFrame) -> dict:
    """Compute structured EDA statistics for all six weather & air-quality metrics."""
    df = df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    df = df.sort_values("timestamp").reset_index(drop=True)

    metric_stats = {}
    diurnal = {}

    for col, label in EDA_METRICS:
        s = df[col].dropna()
        q1, q3 = float(s.quantile(0.25)), float(s.quantile(0.75))
        iqr = q3 - q1
        outliers = int(((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)).sum())
        metric_stats[col] = {
            "label": label,
            "count": int(s.count()),
            "missing": int(df[col].isna().sum()),
            "mean": round(float(s.mean()), 3),
            "std": round(float(s.std()), 3),
            "min": round(float(s.min()), 3),
            "q25": round(q1, 3),
            "median": round(float(s.median()), 3),
            "q75": round(q3, 3),
            "max": round(float(s.max()), 3),
            "skew": round(float(s.skew()), 3),
            "iqr_outliers": outliers,
        }
        hourly_means = df.groupby(df["timestamp"].dt.hour)[col].mean().round(3)
        diurnal[col] = {str(int(h)): float(v) for h, v in hourly_means.items()}

    corr_cols = [c for c, _ in EDA_METRICS] + ["wind_direction", "rain_flag"]
    corr_cols = [c for c in corr_cols if c in df.columns]
    corr_matrix = df[corr_cols].corr().round(3).fillna(0.0).to_dict()

    rain_hours = int((df["rain_flag"] == 1).sum()) if "rain_flag" in df.columns else 0
    imputed_hours = int(df["was_imputed"].sum()) if "was_imputed" in df.columns else 0

    return {
        "rows": int(len(df)),
        "start_utc": df["timestamp"].min().isoformat(),
        "end_utc": df["timestamp"].max().isoformat(),
        "imputed_hours": imputed_hours,
        "rain_hours": rain_hours,
        "rain_rate_pct": round(100.0 * rain_hours / max(len(df), 1), 2),
        "metrics": metric_stats,
        "diurnal_hourly_means": diurnal,
        "correlation_matrix": corr_matrix,
    }


def generate_eda_artifacts(df: pd.DataFrame, out_dir: str = "artifacts/eda") -> dict:
    """Run full EDA: save JSON summary and publication-ready PNG plots."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    df = df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    df = df.sort_values("timestamp").reset_index(drop=True)

    summary = compute_eda_summary(df)
    (out / "eda_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    sns.set_theme(style="whitegrid")

    # 1. Distributions
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for ax, (col, label) in zip(axes.flat, EDA_METRICS):
        s = df[col].dropna()
        sns.histplot(s, bins=30, kde=(s.nunique() > 5), ax=ax, color="#2563eb", alpha=0.75)
        ax.axvline(s.mean(), color="#dc2626", linestyle="--", linewidth=1.2, label=f"Mean: {s.mean():.2f}")
        ax.set_title(label, fontsize=11, fontweight="bold")
        ax.set_xlabel("")
        ax.legend(fontsize=8)
    fig.suptitle("AgentWeather — Metric Distributions", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out / "distributions.png", dpi=140)
    plt.close(fig)

    # 2. Time series trends
    fig, axes = plt.subplots(3, 2, figsize=(15, 10), sharex=True)
    for ax, (col, label) in zip(axes.flat, EDA_METRICS):
        ax.plot(df["timestamp"], df[col], linewidth=0.9, color="#0f766e", alpha=0.85)
        roll24 = df[col].rolling(24, min_periods=1).mean()
        ax.plot(df["timestamp"], roll24, linewidth=1.6, color="#ea580c", label="24h Rolling Mean")
        ax.set_title(label, fontsize=11, fontweight="bold")
        ax.legend(fontsize=8, loc="upper right")
    fig.suptitle("AgentWeather — Historical Hourly Trends", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out / "time_series.png", dpi=140)
    plt.close(fig)

    # 3. Diurnal patterns (mean +/- std by UTC hour)
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    hours = df["timestamp"].dt.hour
    for ax, (col, label) in zip(axes.flat, EDA_METRICS):
        grp = df.groupby(hours)[col].agg(["mean", "std"]).fillna(0.0)
        ax.plot(grp.index, grp["mean"], marker="o", linewidth=1.8, color="#7c3aed")
        ax.fill_between(
            grp.index,
            grp["mean"] - grp["std"],
            grp["mean"] + grp["std"],
            alpha=0.18,
            color="#7c3aed",
        )
        ax.set_title(f"{label} — Diurnal Profile", fontsize=11, fontweight="bold")
        ax.set_xlabel("Hour (UTC)")
        ax.set_xticks(range(0, 24, 3))
    fig.suptitle("AgentWeather — Hourly Diurnal Patterns", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out / "diurnal_patterns.png", dpi=140)
    plt.close(fig)

    # 4. Correlation heatmap
    corr_cols = [c for c, _ in EDA_METRICS] + ["wind_direction", "rain_flag"]
    corr_cols = [c for c in corr_cols if c in df.columns]
    corr = df[corr_cols].corr()
    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, square=True, ax=ax)
    ax.set_title("AgentWeather — Feature Correlation Matrix", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out / "correlation_heatmap.png", dpi=140)
    plt.close(fig)

    return summary
