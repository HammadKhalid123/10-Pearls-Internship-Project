import numpy as np
import pandas as pd
from src.features.fusion import collect_raw_record, fuse
from src.features.imputation import impute
from src.features.engineering import add_features
from src.features import store

fs = store.get_fs()
print("Connected to Hopsworks")

# 1) Raw record
raw = pd.DataFrame([collect_raw_record()])
store.write_raw(raw, fs)
print("Raw inserted")

# 2) Features (30 ghante ka test data, jaisa pehle test mein tha)
fused = fuse(raw)
fake = pd.concat([fused] * 30, ignore_index=True)
fake["timestamp"] = pd.date_range(end=fused["timestamp"].iloc[0], periods=30, freq="1h")
fake.loc[10:12, "temperature"] = np.nan
feats = add_features(impute(fake))
store.write_features(feats, fs)
print("Features inserted")

# 3) Wapis parho
back = store.read_features(fs)
print(back.shape)
print(back.tail(3).T)