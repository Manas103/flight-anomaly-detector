# Flight Anomaly Detector

End-to-end ML system for detecting anomalous patterns in airline operations data. Uses an ensemble of Isolation Forest (flight-level) and a PyTorch LSTM Autoencoder (route time-series) to surface unusual delay events, carrier disruptions, and weather incidents.

## Architecture

```
Raw Flight Data (BTS-format)
        │
        ├── Flight-level features ──► Isolation Forest ──► IF Score [0,1]
        │
        └── Route daily aggregates ──► LSTM Autoencoder ──► Reconstruction Error [0,1]
                                                                      │
                                              Weighted Ensemble (50/50) ──► Anomaly Score
```

**Models:**
- **Isolation Forest** — 200 trees, trained on 8 flight-level features (dep_delay, arr_delay, component delays, distance, hour). Contamination rate: 5%.
- **LSTM Autoencoder** — 2-layer encoder + 2-layer decoder, hidden size 32, trained on 30-day sliding windows of route-level daily metrics. High reconstruction MSE = anomaly.
- **Ensemble** — 50/50 weighted average of both scores. Threshold at 0.6 for binary classification.

## Setup

```bash
pip install -r requirements.txt
python train.py       # ~2 min, generates data + trains models
streamlit run app.py  # launches dashboard at localhost:8501
```

## Dashboard Tabs

| Tab | What it shows |
|-----|---------------|
| Overview | Anomaly rate by carrier, daily anomaly time series, per-event recall |
| Route Map | Geographic heatmap of anomaly rates across US routes |
| Time Series | Per-route daily delay + LSTM reconstruction error with flagged events |
| Raw Data | Sortable flight table with all model scores |

## Dataset

Synthetic data generated to match BTS domestic airline statistics (2023–2024): 20 top US routes, 6 carriers, ~150k flights. Includes 5 injected anomalous events:

| Event | Dates | Impact |
|-------|-------|--------|
| Northeast Blizzard | Jan 14–16, 2023 | JFK/BOS/MSP routes, 55% cancellation |
| Southeast Hurricane | Sep 3–6, 2023 | MIA/ATL routes, 60% cancellation |
| Carrier Meltdown | Dec 26–30, 2023 | WN carrier system-wide, 75% cancellation |
| Chicago ATC Ground Stop | Mar 18, 2024 | ORD routes, 30% cancellation |
| West Coast Fog | Jan 22–23, 2024 | LAX/SFO routes, 15% cancellation |

## Docker

```bash
docker build -t flight-anomaly-detector .
docker run -p 8501:8501 flight-anomaly-detector
```

## Tech Stack

Python · PyTorch · scikit-learn · Streamlit · Plotly · Pandas · NumPy
