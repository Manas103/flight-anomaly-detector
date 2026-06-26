"""
Run this once before launching the Streamlit app:
    python train.py
"""

import os
import pandas as pd
import numpy as np
from data.generate_data import generate
from models import isolation_forest as IF
from models import autoencoder as AE
from models.ensemble import merge

os.makedirs("models", exist_ok=True)
os.makedirs("data", exist_ok=True)

print("=" * 50)
print("Step 1/4  Generating flight data")
print("=" * 50)
csv_path = "data/flights.csv"
if os.path.exists(csv_path):
    print("  Found existing data/flights.csv — loading")
    df = pd.read_csv(csv_path)
else:
    df = generate()
    df.to_csv(csv_path, index=False)
print(f"  {len(df):,} flights  |  {df['is_anomalous'].sum():,} anomalous ({df['is_anomalous'].mean():.1%})")

print("\n" + "=" * 50)
print("Step 2/4  Training Isolation Forest")
print("=" * 50)
if_model, if_scaler = IF.train(df, contamination=0.05)
IF.save(if_model, if_scaler)
if_scores = IF.score(df, if_model, if_scaler)
print(f"  Mean IF score: {if_scores.mean():.4f}  |  >0.6: {(if_scores > 0.6).mean():.1%}")

print("\n" + "=" * 50)
print("Step 3/4  Training LSTM Autoencoder (this may take ~2 min)")
print("=" * 50)
route_ts = AE.build_route_timeseries(df)
print(f"  Built time series for {len(route_ts)} routes")
lstm_model, scalers = AE.train(route_ts, epochs=60)
AE.save(lstm_model, scalers)
lstm_daily = AE.score_all(route_ts, lstm_model, scalers)
lstm_daily.to_csv("data/lstm_daily_scores.csv", index=False)

print("\n" + "=" * 50)
print("Step 4/4  Building ensemble scores")
print("=" * 50)
result = merge(df, if_scores, lstm_daily)
result.to_csv("data/scored_flights.csv", index=False)

prec = (result[result["predicted_anomaly"] == 1]["is_anomalous"]).mean()
rec = result[result["is_anomalous"] == 1]["predicted_anomaly"].mean()
print(f"  Precision: {prec:.3f}  |  Recall: {rec:.3f}")
print(f"  Scored data saved to data/scored_flights.csv")

print("\nDone. Run:  streamlit run app.py")
