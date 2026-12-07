import warnings
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.statespace.sarimax import SARIMAX

NON_FEATURE_PREFIXES = ("target_",)
NON_FEATURE_COLS = {"timestamp", "was_imputed"}


def get_feature_columns(df: pd.DataFrame) -> list[str]:
    return [
        c
        for c in df.columns
        if c not in NON_FEATURE_COLS and not c.startswith(NON_FEATURE_PREFIXES)
    ]


class NaiveBaselineModel:
    """24-hour persistence baseline: predicts y(t+24) = y(t)."""

    family = "baseline"
    name = "naive_24h"

    def __init__(self, source_col: str):
        self.source_col = source_col

    def fit(self, train_df: pd.DataFrame, target_col: str):
        return self

    def predict(self, df: pd.DataFrame, context_df: pd.DataFrame = None) -> np.ndarray:
        return df[self.source_col].to_numpy(dtype=float)


class SARIMAXModel:
    """Statistical family: SARIMAX(1, 0, 1) with compact scaled exogenous weather/time features."""

    family = "statistical"
    name = "sarimax"

    def __init__(self, metric: str):
        self.metric = metric
        self.exog_cols: list[str] = []
        self.scaler = StandardScaler()
        self.result_ = None
        self.fallback_mean_ = 0.0

    def _select_exog(self, df: pd.DataFrame) -> list[str]:
        candidates = [
            self.metric,
            f"{self.metric}_roll6",
            f"{self.metric}_roll24",
            "hour_sin",
            "hour_cos",
            "temperature",
            "humidity",
        ]
        seen = []
        for c in candidates:
            if c in df.columns and c not in seen:
                seen.append(c)
        return seen

    def fit(self, train_df: pd.DataFrame, target_col: str):
        self.exog_cols = self._select_exog(train_df)
        y = train_df[target_col].to_numpy(dtype=float)
        self.fallback_mean_ = float(np.nanmean(y))
        X = train_df[self.exog_cols].fillna(0.0).to_numpy(dtype=float)
        X_s = self.scaler.fit_transform(X)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                model = SARIMAX(
                    y,
                    exog=X_s,
                    order=(1, 0, 1),
                    enforce_stationarity=False,
                    enforce_invertibility=False,
                )
                self.result_ = model.fit(disp=False, maxiter=80)
            except Exception:
                self.result_ = None
        return self

    def predict(self, df: pd.DataFrame, context_df: pd.DataFrame = None) -> np.ndarray:
        if self.result_ is None:
            return np.full(len(df), self.fallback_mean_, dtype=float)
        X = df[self.exog_cols].fillna(0.0).to_numpy(dtype=float)
        X_s = self.scaler.transform(X)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fc = self.result_.get_forecast(steps=len(df), exog=X_s)
            preds = np.asarray(fc.predicted_mean, dtype=float)
        return np.nan_to_num(preds, nan=self.fallback_mean_)


class RidgeModel:
    """Classical ML family: Standardized Ridge Regression."""

    family = "classical_ml"
    name = "ridge"

    def __init__(self, feature_cols: list[str], alpha: float = 10.0):
        self.feature_cols = feature_cols
        self.pipeline = Pipeline([("scaler", StandardScaler()), ("model", Ridge(alpha=alpha))])

    def fit(self, train_df: pd.DataFrame, target_col: str):
        X = train_df[self.feature_cols].fillna(0.0)
        y = train_df[target_col].to_numpy(dtype=float)
        self.pipeline.fit(X, y)
        return self

    def predict(self, df: pd.DataFrame, context_df: pd.DataFrame = None) -> np.ndarray:
        X = df[self.feature_cols].fillna(0.0)
        return self.pipeline.predict(X)


class RandomForestModel:
    """Classical ML family: Random Forest Regressor."""

    family = "classical_ml"
    name = "random_forest"

    def __init__(self, feature_cols: list[str], n_estimators: int = 120, max_depth: int = 12):
        self.feature_cols = feature_cols
        self.model = RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_leaf=3,
            random_state=42,
            n_jobs=-1,
        )

    def fit(self, train_df: pd.DataFrame, target_col: str):
        X = train_df[self.feature_cols].fillna(0.0)
        y = train_df[target_col].to_numpy(dtype=float)
        self.model.fit(X, y)
        return self

    def predict(self, df: pd.DataFrame, context_df: pd.DataFrame = None) -> np.ndarray:
        X = df[self.feature_cols].fillna(0.0)
        return self.model.predict(X)


class RainProbabilityModel:
    """Classical ML classifier for 24h-ahead rain probability (0.0 - 1.0)."""

    family = "classical_ml"
    name = "random_forest_classifier"

    def __init__(self, feature_cols: list[str]):
        self.feature_cols = feature_cols
        self.model = RandomForestClassifier(
            n_estimators=120,
            max_depth=10,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        )
        self.constant_prob_ = None

    def fit(self, train_df: pd.DataFrame, target_col: str):
        X = train_df[self.feature_cols].fillna(0.0)
        y = train_df[target_col].astype(int).to_numpy()
        if len(np.unique(y)) < 2:
            self.constant_prob_ = float(y[0]) if len(y) > 0 else 0.0
        else:
            self.model.fit(X, y)
        return self

    def predict(self, df: pd.DataFrame, context_df: pd.DataFrame = None) -> np.ndarray:
        if self.constant_prob_ is not None:
            return np.full(len(df), self.constant_prob_, dtype=float)
        X = df[self.feature_cols].fillna(0.0)
        return self.model.predict_proba(X)[:, 1]


class _LSTMNet(nn.Module):
    def __init__(self, input_size: int, hidden_size: int = 32):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers=1, batch_first=True)
        self.head = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :]).squeeze(-1)


class LSTMModel:
    """Deep Learning family: PyTorch LSTM on 24-hour sliding sequences."""

    family = "deep_learning"
    name = "lstm"

    def __init__(
        self,
        feature_cols: list[str],
        seq_len: int = 24,
        hidden_size: int = 32,
        epochs: int = 25,
        lr: float = 1e-3,
        batch_size: int = 64,
    ):
        self.feature_cols = feature_cols
        self.seq_len = seq_len
        self.hidden_size = hidden_size
        self.epochs = epochs
        self.lr = lr
        self.batch_size = batch_size
        self.scaler_x = StandardScaler()
        self.scaler_y = StandardScaler()
        self.net_: _LSTMNet | None = None

    def _make_sequences(self, X_s: np.ndarray, y_s: np.ndarray = None):
        seqs, targets = [], []
        for i in range(self.seq_len - 1, len(X_s)):
            seqs.append(X_s[i - self.seq_len + 1 : i + 1])
            if y_s is not None:
                targets.append(y_s[i])
        X_seq = np.asarray(seqs, dtype=np.float32)
        if y_s is None:
            return X_seq
        return X_seq, np.asarray(targets, dtype=np.float32)

    def fit(self, train_df: pd.DataFrame, target_col: str):
        torch.manual_seed(42)
        X = train_df[self.feature_cols].fillna(0.0).to_numpy(dtype=float)
        y = train_df[target_col].to_numpy(dtype=float).reshape(-1, 1)

        X_s = self.scaler_x.fit_transform(X)
        y_s = self.scaler_y.fit_transform(y).ravel()

        X_seq, y_seq = self._make_sequences(X_s, y_s)
        dataset = torch.utils.data.TensorDataset(
            torch.from_numpy(X_seq), torch.from_numpy(y_seq)
        )
        loader = torch.utils.data.DataLoader(dataset, batch_size=self.batch_size, shuffle=True)

        self.net_ = _LSTMNet(input_size=len(self.feature_cols), hidden_size=self.hidden_size)
        opt = torch.optim.Adam(self.net_.parameters(), lr=self.lr)
        loss_fn = nn.MSELoss()

        self.net_.train()
        for _ in range(self.epochs):
            for bx, by in loader:
                opt.zero_grad()
                pred = self.net_(bx)
                loss = loss_fn(pred, by)
                loss.backward()
                opt.step()
        self.net_.eval()
        return self

    def predict(self, df: pd.DataFrame, context_df: pd.DataFrame = None) -> np.ndarray:
        if context_df is not None and len(context_df) > 0:
            ctx = context_df.tail(self.seq_len - 1)
            combined = pd.concat([ctx, df], ignore_index=True)
        else:
            # Pad leading rows if predicting without historical context
            pad_n = max(self.seq_len - 1, 0)
            pad = pd.concat([df.iloc[[0]]] * pad_n, ignore_index=True) if pad_n > 0 else pd.DataFrame()
            combined = pd.concat([pad, df], ignore_index=True)

        X = combined[self.feature_cols].fillna(0.0).to_numpy(dtype=float)
        X_s = self.scaler_x.transform(X)
        X_seq = self._make_sequences(X_s)
        # Keep only the predictions corresponding to `df`
        X_seq = X_seq[-len(df) :]

        self.net_.eval()
        with torch.no_grad():
            preds_s = self.net_(torch.from_numpy(X_seq)).numpy().reshape(-1, 1)
        return self.scaler_y.inverse_transform(preds_s).ravel()
