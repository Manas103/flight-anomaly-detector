"""
Ensemble scorer: combines Isolation Forest (flight-level) and LSTM AE
(route-daily-level) scores into a single anomaly score per flight.
"""

import numpy as np
import pandas as pd

IF_WEIGHT = 0.5
LSTM_WEIGHT = 0.5


def merge(
    df: pd.DataFrame,
    if_scores: np.ndarray,
    lstm_daily: pd.DataFrame,
) -> pd.DataFrame:
    result = df.copy()
    result["if_score"] = if_scores

    # Join LSTM route-daily scores back to flight level (string dates on both sides)
    lstm_join = lstm_daily.copy()
    lstm_join["date"] = pd.to_datetime(lstm_join["date"]).dt.strftime("%Y-%m-%d")
    result = result.merge(
        lstm_join[["date", "route", "lstm_score"]],
        on=["date", "route"],
        how="left",
    )

    result["lstm_score"] = result["lstm_score"].fillna(0.0)
    result["ensemble_score"] = (
        IF_WEIGHT * result["if_score"] + LSTM_WEIGHT * result["lstm_score"]
    )
    result["predicted_anomaly"] = (result["ensemble_score"] > 0.6).astype(int)

    return result
