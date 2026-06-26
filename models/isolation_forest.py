import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
import joblib


FEATURES = [
    "dep_delay", "arr_delay", "carrier_delay", "weather_delay",
    "nas_delay", "cancelled", "dep_hour", "distance",
]


def build_features(df: pd.DataFrame) -> np.ndarray:
    X = df[FEATURES].copy()
    X["dep_delay"] = X["dep_delay"].fillna(X["dep_delay"].median())
    X["arr_delay"] = X["arr_delay"].fillna(X["arr_delay"].median())
    return X.values


def train(df: pd.DataFrame, contamination: float = 0.05):
    X = build_features(df)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    model = IsolationForest(
        n_estimators=200,
        contamination=contamination,
        max_features=len(FEATURES),
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_scaled)
    return model, scaler


def score(df: pd.DataFrame, model: IsolationForest, scaler: StandardScaler) -> np.ndarray:
    X = build_features(df)
    X_scaled = scaler.transform(X)
    # decision_function: lower = more anomalous; negate and shift to [0,1]
    raw = model.decision_function(X_scaled)
    scores = 1 - (raw - raw.min()) / (raw.max() - raw.min() + 1e-9)
    return scores


def save(model, scaler, path_prefix: str = "models/if"):
    joblib.dump(model, f"{path_prefix}_model.pkl")
    joblib.dump(scaler, f"{path_prefix}_scaler.pkl")


def load(path_prefix: str = "models/if"):
    model = joblib.load(f"{path_prefix}_model.pkl")
    scaler = joblib.load(f"{path_prefix}_scaler.pkl")
    return model, scaler
