import numpy as np
import pandas as pd
from datetime import datetime, timedelta

ROUTES = [
    ("JFK", "LAX"), ("ORD", "ATL"), ("DFW", "LAX"), ("JFK", "MIA"),
    ("SEA", "SFO"), ("DEN", "ORD"), ("BOS", "DCA"), ("LAS", "LAX"),
    ("PHX", "ORD"), ("MSP", "JFK"), ("ATL", "LAX"), ("ORD", "JFK"),
    ("DFW", "ATL"), ("LAX", "SFO"), ("JFK", "SFO"), ("DEN", "LAX"),
    ("ATL", "MIA"), ("BOS", "JFK"), ("LAS", "DEN"), ("SFO", "ORD"),
]

CARRIERS = ["AA", "DL", "UA", "WN", "B6", "AS"]

np.random.seed(42)
ROUTE_DISTANCES = {r: int(np.random.randint(300, 2800)) for r in ROUTES}

# Ground-truth anomalous events for labeling
ANOMALOUS_EVENTS = [
    {
        "name": "Northeast Blizzard",
        "start": "2023-01-14",
        "days": 3,
        "routes": [r for r in ROUTES if "BOS" in r or "JFK" in r or "MSP" in r],
        "carriers": None,
        "dep_delay_scale": 180,
        "cancel_prob": 0.55,
    },
    {
        "name": "Southeast Hurricane",
        "start": "2023-09-03",
        "days": 4,
        "routes": [r for r in ROUTES if "MIA" in r or "ATL" in r],
        "carriers": None,
        "dep_delay_scale": 150,
        "cancel_prob": 0.60,
    },
    {
        "name": "Carrier Meltdown",
        "start": "2023-12-26",
        "days": 5,
        "routes": ROUTES,
        "carriers": ["WN"],
        "dep_delay_scale": 200,
        "cancel_prob": 0.75,
    },
    {
        "name": "Chicago ATC Ground Stop",
        "start": "2024-03-18",
        "days": 1,
        "routes": [r for r in ROUTES if "ORD" in r],
        "carriers": None,
        "dep_delay_scale": 90,
        "cancel_prob": 0.30,
    },
    {
        "name": "West Coast Fog",
        "start": "2024-01-22",
        "days": 2,
        "routes": [r for r in ROUTES if "LAX" in r or "SFO" in r],
        "carriers": None,
        "dep_delay_scale": 60,
        "cancel_prob": 0.15,
    },
]


def _get_event(date: datetime, route: tuple, carrier: str):
    for event in ANOMALOUS_EVENTS:
        start = datetime.strptime(event["start"], "%Y-%m-%d")
        end = start + timedelta(days=event["days"])
        if start <= date < end:
            route_match = route in event["routes"]
            carrier_match = event["carriers"] is None or carrier in event["carriers"]
            if route_match and carrier_match:
                return event
    return None


def generate(start_date="2023-01-01", end_date="2024-12-31", flights_per_route_day=5):
    records = []
    current = datetime.strptime(start_date, "%Y-%m-%d")
    end = datetime.strptime(end_date, "%Y-%m-%d")

    while current <= end:
        for route in ROUTES:
            n = max(1, np.random.poisson(flights_per_route_day))
            carriers = np.random.choice(CARRIERS, size=n)

            for carrier in carriers:
                event = _get_event(current, route, carrier)
                anomalous = event is not None

                dep_hour = int(np.random.randint(6, 23))
                base_cancel = 0.02
                cancel_prob = event["cancel_prob"] if anomalous else base_cancel
                cancelled = bool(np.random.random() < cancel_prob)

                if cancelled:
                    dep_delay = np.nan
                    arr_delay = np.nan
                    carrier_delay = 0.0
                    weather_delay = 0.0
                    nas_delay = 0.0
                else:
                    scale = event["dep_delay_scale"] if anomalous else 1
                    weather_delay = float(max(0, np.random.exponential(2 + scale * 0.3)))
                    carrier_delay = float(max(0, np.random.exponential(3 + scale * 0.3)))
                    nas_delay = float(max(0, np.random.exponential(2)))
                    base = float(np.random.normal(8, 18))
                    dep_delay = float(max(-10, base + weather_delay + carrier_delay + nas_delay))
                    arr_delay = float(dep_delay + np.random.normal(0, 5))

                records.append({
                    "date": current.strftime("%Y-%m-%d"),
                    "origin": route[0],
                    "destination": route[1],
                    "route": f"{route[0]}-{route[1]}",
                    "carrier": carrier,
                    "dep_hour": dep_hour,
                    "dep_delay": round(dep_delay, 1) if not cancelled else np.nan,
                    "arr_delay": round(arr_delay, 1) if not cancelled else np.nan,
                    "carrier_delay": round(carrier_delay, 1),
                    "weather_delay": round(weather_delay, 1),
                    "nas_delay": round(nas_delay, 1),
                    "distance": ROUTE_DISTANCES[route],
                    "cancelled": int(cancelled),
                    "is_anomalous": int(anomalous),
                    "event_name": event["name"] if anomalous else "",
                })

        current += timedelta(days=1)

    return pd.DataFrame(records)


if __name__ == "__main__":
    import os
    os.makedirs("data", exist_ok=True)
    print("Generating synthetic flight data (2023–2024)...")
    df = generate()
    df.to_csv("data/flights.csv", index=False)
    print(f"  {len(df):,} total flight records")
    print(f"  {df['is_anomalous'].sum():,} anomalous ({df['is_anomalous'].mean():.1%})")
    print("  Saved to data/flights.csv")
