import numpy as np
import pandas as pd
from src.features.fusion import collect_raw_record, fuse
from src.features.pipeline import build_feature_dataset

raw = pd.DataFrame([collect_raw_record()])
print("RAW:\n", raw.T)

fused = fuse(raw)
print("\nFUSED:\n", fused.T)

# Test AQI fallback when AQICN is missing
raw_no_aqicn = raw.copy()
raw_no_aqicn["aqicn_aqi"] = np.nan
fused_fallback = fuse(raw_no_aqicn)
print("\nAQI with fallback (AQICN removed):", fused_fallback["aqi"].iloc[0])

# Test unified pipeline (imputation + features + 24h targets) on 60h synthetic timeline
fake = pd.concat([raw] * 60, ignore_index=True)
fake["timestamp"] = pd.date_range(end=raw["timestamp"].iloc[0], periods=60, freq="1h")
fake.loc[10:12, ["ow_temp", "om_temp"]] = np.nan
final = build_feature_dataset(fake, horizon=24)

print("\nFINAL shape:", final.shape)
print("Imputed rows:", int(final["was_imputed"].sum()))
print("Rows with targets:", int(final["target_temperature"].notna().sum()))
print("Forecast-only rows (newest 24h):", int(final["target_temperature"].isna().sum()))
print(final[["timestamp", "temperature", "aqi", "uv_index", "was_imputed", "target_temperature"]].tail(3))
