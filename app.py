import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import os

st.set_page_config(
    page_title="Flight Anomaly Detector",
    page_icon="✈",
    layout="wide",
)

AIRPORT_COORDS = {
    "JFK": (40.64, -73.78), "LAX": (33.94, -118.41), "ORD": (41.98, -87.91),
    "ATL": (33.64, -84.43), "DFW": (32.90, -97.04), "MIA": (25.80, -80.29),
    "SEA": (47.45, -122.31), "SFO": (37.62, -122.38), "DEN": (39.86, -104.67),
    "DCA": (38.85, -77.04), "BOS": (42.36, -71.01), "LAS": (36.08, -115.15),
    "PHX": (33.44, -112.01), "MSP": (44.88, -93.22),
}


@st.cache_data
def load_data():
    scored = pd.read_csv("data/scored_flights.csv", parse_dates=["date"])
    lstm = pd.read_csv("data/lstm_daily_scores.csv", parse_dates=["date"])
    return scored, lstm


def check_trained():
    if not os.path.exists("data/scored_flights.csv"):
        st.error("Model not trained yet. Run `python train.py` first.")
        st.stop()


check_trained()
df, lstm_daily = load_data()

st.title("✈ Flight Operations Anomaly Detector")
st.caption(
    "Ensemble model: Isolation Forest (flight-level) + LSTM Autoencoder "
    "(route time-series). Trained on synthetic BTS-format data, 2023–2024."
)

tab1, tab2, tab3, tab4 = st.tabs(
    ["📊 Overview", "🗺 Route Map", "📈 Time Series", "🔍 Raw Data"]
)

# ── Tab 1: Overview ───────────────────────────────────────────────────────────
with tab1:
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Flights", f"{len(df):,}")
    col2.metric("Flagged Anomalies", f"{df['predicted_anomaly'].sum():,}")
    col3.metric("Anomaly Rate", f"{df['predicted_anomaly'].mean():.1%}")
    precision = df[df["predicted_anomaly"] == 1]["is_anomalous"].mean()
    col4.metric("Precision vs Ground Truth", f"{precision:.1%}")

    st.markdown("---")
    col_a, col_b = st.columns(2)

    with col_a:
        st.subheader("Anomaly Rate by Carrier")
        car = (
            df.groupby("carrier")["predicted_anomaly"]
            .mean()
            .reset_index()
            .rename(columns={"predicted_anomaly": "anomaly_rate"})
            .sort_values("anomaly_rate", ascending=True)
        )
        fig = px.bar(
            car, x="anomaly_rate", y="carrier", orientation="h",
            color="anomaly_rate", color_continuous_scale="Reds",
            labels={"anomaly_rate": "Anomaly Rate", "carrier": "Carrier"},
        )
        fig.update_coloraxes(showscale=False)
        st.plotly_chart(fig, use_container_width=True)

    with col_b:
        st.subheader("Daily Anomaly Rate (2023–2024)")
        daily = (
            df.groupby("date")["predicted_anomaly"]
            .mean()
            .reset_index()
            .rename(columns={"predicted_anomaly": "anomaly_rate"})
        )
        fig2 = px.line(
            daily, x="date", y="anomaly_rate",
            labels={"anomaly_rate": "Anomaly Rate", "date": ""},
        )
        fig2.update_traces(line_color="#e74c3c", line_width=1.2)
        st.plotly_chart(fig2, use_container_width=True)

    st.subheader("Top Anomalous Events (Ground Truth)")
    event_summary = (
        df[df["event_name"] != ""]
        .groupby("event_name")
        .agg(
            flights=("event_name", "count"),
            detected=("predicted_anomaly", "sum"),
            recall=("predicted_anomaly", "mean"),
        )
        .reset_index()
        .sort_values("recall", ascending=False)
    )
    st.dataframe(
        event_summary.style.format({"recall": "{:.1%}"}),
        use_container_width=True,
        hide_index=True,
    )

# ── Tab 2: Route Map ──────────────────────────────────────────────────────────
with tab2:
    st.subheader("Anomaly Rate by Route")

    route_stats = (
        df.groupby("route")
        .agg(
            anomaly_rate=("predicted_anomaly", "mean"),
            mean_delay=("dep_delay", "mean"),
            total_flights=("route", "count"),
        )
        .reset_index()
        .sort_values("anomaly_rate", ascending=False)
    )

    # Build arc plot using midpoints
    lats, lons, texts, colors = [], [], [], []
    for _, row in route_stats.iterrows():
        orig, dest = row["route"].split("-")
        if orig in AIRPORT_COORDS and dest in AIRPORT_COORDS:
            lat = (AIRPORT_COORDS[orig][0] + AIRPORT_COORDS[dest][0]) / 2
            lon = (AIRPORT_COORDS[orig][1] + AIRPORT_COORDS[dest][1]) / 2
            lats.append(lat)
            lons.append(lon)
            texts.append(
                f"{row['route']}<br>Anomaly rate: {row['anomaly_rate']:.1%}<br>"
                f"Avg delay: {row['mean_delay']:.0f} min"
            )
            colors.append(row["anomaly_rate"])

    fig_map = go.Figure(go.Scattergeo(
        lat=lats,
        lon=lons,
        text=texts,
        hoverinfo="text",
        mode="markers",
        marker=dict(
            size=12,
            color=colors,
            colorscale="Reds",
            showscale=True,
            colorbar_title="Anomaly Rate",
            cmin=0,
            cmax=max(colors) if colors else 1,
        ),
    ))
    fig_map.update_layout(
        geo=dict(scope="usa", projection_type="albers usa"),
        height=450,
        margin=dict(l=0, r=0, t=0, b=0),
    )
    st.plotly_chart(fig_map, use_container_width=True)

    st.dataframe(
        route_stats.style.format({
            "anomaly_rate": "{:.1%}",
            "mean_delay": "{:.1f} min",
        }),
        use_container_width=True,
        hide_index=True,
    )

# ── Tab 3: Time Series ────────────────────────────────────────────────────────
with tab3:
    st.subheader("Route Deep-Dive: Daily Delay + Anomaly Signal")

    routes = sorted(df["route"].unique())
    selected_route = st.selectbox("Select route", routes, index=0)

    route_df = df[df["route"] == selected_route].copy()
    daily_route = (
        route_df.groupby("date")
        .agg(
            mean_delay=("dep_delay", "mean"),
            cancel_rate=("cancelled", "mean"),
            anomaly_rate=("predicted_anomaly", "mean"),
            is_anomalous=("is_anomalous", "max"),
        )
        .reset_index()
    )

    lstm_route = lstm_daily[lstm_daily["route"] == selected_route].copy()

    fig_ts = go.Figure()
    fig_ts.add_trace(go.Scatter(
        x=daily_route["date"], y=daily_route["mean_delay"],
        name="Avg Dep Delay (min)", line=dict(color="#3498db", width=1.5),
    ))

    anomalous_days = daily_route[daily_route["is_anomalous"] == 1]
    fig_ts.add_trace(go.Scatter(
        x=anomalous_days["date"], y=anomalous_days["mean_delay"],
        name="Ground-Truth Anomaly", mode="markers",
        marker=dict(color="#e74c3c", size=8, symbol="x"),
    ))

    fig_ts.update_layout(
        xaxis_title="Date",
        yaxis_title="Avg Departure Delay (min)",
        legend=dict(orientation="h", y=1.1),
        height=350,
    )
    st.plotly_chart(fig_ts, use_container_width=True)

    if not lstm_route.empty:
        fig_lstm = go.Figure()
        fig_lstm.add_trace(go.Scatter(
            x=lstm_route["date"], y=lstm_route["lstm_score"],
            name="LSTM Reconstruction Error", line=dict(color="#9b59b6", width=1.5),
            fill="tozeroy", fillcolor="rgba(155,89,182,0.15)",
        ))
        fig_lstm.add_hline(y=0.6, line_dash="dash", line_color="#e74c3c",
                           annotation_text="Anomaly threshold (0.6)")
        fig_lstm.update_layout(
            xaxis_title="Date",
            yaxis_title="LSTM Anomaly Score",
            height=250,
        )
        st.plotly_chart(fig_lstm, use_container_width=True)

# ── Tab 4: Raw Data ───────────────────────────────────────────────────────────
with tab4:
    st.subheader("Scored Flights")

    col1, col2 = st.columns(2)
    show_only_anomalies = col1.checkbox("Show flagged anomalies only", value=False)
    route_filter = col2.selectbox("Filter by route", ["All"] + sorted(df["route"].unique()), key="raw_route")

    view = df.copy()
    if show_only_anomalies:
        view = view[view["predicted_anomaly"] == 1]
    if route_filter != "All":
        view = view[view["route"] == route_filter]

    display_cols = [
        "date", "route", "carrier", "dep_delay", "arr_delay",
        "weather_delay", "cancelled", "if_score", "lstm_score",
        "ensemble_score", "predicted_anomaly", "is_anomalous",
    ]
    st.dataframe(
        view[display_cols].sort_values("ensemble_score", ascending=False).head(2000),
        use_container_width=True,
        hide_index=True,
    )
