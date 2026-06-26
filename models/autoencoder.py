"""
LSTM Autoencoder for time-series anomaly detection on route-level daily metrics.

Each route produces a daily time series of [mean_dep_delay, cancellation_rate,
weather_delay_rate, flight_volume_norm]. A 30-day sliding window is encoded
by the LSTM and then decoded; high reconstruction MSE on any day flags an anomaly.
"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import MinMaxScaler
import joblib

WINDOW = 30
TS_FEATURES = ["mean_dep_delay", "cancel_rate", "weather_rate", "vol_norm"]


def build_route_timeseries(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])

    agg = (
        df.groupby(["date", "route"])
        .agg(
            mean_dep_delay=("dep_delay", "mean"),
            cancel_rate=("cancelled", "mean"),
            weather_rate=("weather_delay", lambda x: (x > 0).mean()),
            flight_count=("cancelled", "count"),
        )
        .reset_index()
    )

    max_count = agg["flight_count"].max()
    agg["vol_norm"] = agg["flight_count"] / max_count
    agg["mean_dep_delay"] = agg["mean_dep_delay"].fillna(0)

    route_ts = {}
    for route, grp in agg.groupby("route"):
        grp = grp.set_index("date").sort_index()
        # Fill missing dates with forward-fill then zeros
        full_idx = pd.date_range(grp.index.min(), grp.index.max(), freq="D")
        grp = grp.reindex(full_idx).ffill().fillna(0)
        route_ts[route] = grp[TS_FEATURES]

    return route_ts


def make_windows(series: np.ndarray, window: int = WINDOW):
    X = []
    for i in range(len(series) - window + 1):
        X.append(series[i : i + window])
    return np.array(X, dtype=np.float32)


class LSTMAutoencoder(nn.Module):
    def __init__(self, input_size: int = 4, hidden_size: int = 32, num_layers: int = 2):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        self.encoder = nn.LSTM(
            input_size, hidden_size, num_layers,
            batch_first=True, dropout=0.1
        )
        self.decoder = nn.LSTM(
            hidden_size, hidden_size, num_layers,
            batch_first=True, dropout=0.1
        )
        self.output_proj = nn.Linear(hidden_size, input_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq_len, input_size)
        _, (h, c) = self.encoder(x)
        # Seed decoder with the encoded context, replicated across seq_len
        context = h[-1].unsqueeze(1).expand(-1, x.size(1), -1)
        dec_out, _ = self.decoder(context, (h, c))
        return self.output_proj(dec_out)


def train(route_ts: dict, epochs: int = 60, lr: float = 1e-3, device: str = "cpu"):
    scalers = {}
    all_windows = []

    for route, ts in route_ts.items():
        scaler = MinMaxScaler()
        scaled = scaler.fit_transform(ts.values)
        scalers[route] = scaler
        windows = make_windows(scaled)
        if len(windows) > 0:
            all_windows.append(windows)

    X = np.concatenate(all_windows, axis=0)
    tensor = torch.tensor(X).to(device)
    dataset = TensorDataset(tensor, tensor)
    loader = DataLoader(dataset, batch_size=64, shuffle=True)

    model = LSTMAutoencoder(input_size=len(TS_FEATURES)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    criterion = nn.MSELoss()

    model.train()
    for epoch in range(epochs):
        total_loss = 0.0
        for xb, yb in loader:
            optimizer.zero_grad()
            out = model(xb)
            loss = criterion(out, yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item() * len(xb)
        if (epoch + 1) % 10 == 0:
            avg = total_loss / len(dataset)
            print(f"  Epoch {epoch+1:3d}/{epochs}  loss={avg:.6f}")

    return model, scalers


def score_route(
    ts: pd.DataFrame,
    model: LSTMAutoencoder,
    scaler: MinMaxScaler,
    device: str = "cpu",
) -> pd.Series:
    scaled = scaler.transform(ts.values).astype(np.float32)
    windows = make_windows(scaled)
    if len(windows) == 0:
        return pd.Series(np.zeros(len(ts)), index=ts.index)

    model.eval()
    with torch.no_grad():
        tensor = torch.tensor(windows).to(device)
        recon = model(tensor).cpu().numpy()

    # Per-window reconstruction error; assign error to the last day of each window
    errors = np.mean((windows - recon) ** 2, axis=(1, 2))

    # Align errors back to dates: window i corresponds to days [i .. i+WINDOW-1],
    # but we attribute its score to the last day (index i + WINDOW - 1)
    daily_scores = np.zeros(len(ts))
    daily_counts = np.zeros(len(ts))
    for i, err in enumerate(errors):
        last_idx = i + WINDOW - 1
        daily_scores[last_idx] += err
        daily_counts[last_idx] += 1

    daily_counts = np.where(daily_counts == 0, 1, daily_counts)
    avg_scores = daily_scores / daily_counts

    # Normalize to [0, 1]
    mn, mx = avg_scores.min(), avg_scores.max()
    if mx > mn:
        avg_scores = (avg_scores - mn) / (mx - mn)

    return pd.Series(avg_scores, index=ts.index)


def score_all(
    route_ts: dict,
    model: LSTMAutoencoder,
    scalers: dict,
    device: str = "cpu",
) -> pd.DataFrame:
    rows = []
    for route, ts in route_ts.items():
        s = score_route(ts, model, scalers[route], device)
        for date, val in s.items():
            rows.append({"date": date, "route": route, "lstm_score": val})
    return pd.DataFrame(rows)


def save(model, scalers, model_path: str = "models/lstm_ae.pt", scalers_path: str = "models/lstm_scalers.pkl"):
    torch.save(model.state_dict(), model_path)
    joblib.dump(scalers, scalers_path)


def load(model_path: str = "models/lstm_ae.pt", scalers_path: str = "models/lstm_scalers.pkl", device: str = "cpu"):
    model = LSTMAutoencoder()
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    scalers = joblib.load(scalers_path)
    return model, scalers
