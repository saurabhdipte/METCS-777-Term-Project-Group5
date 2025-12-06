import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import numpy as np

# THEME & PAGE CONFIG

st.set_page_config(
    page_title="Urban Sentiment & Mobility Intelligence - MET CS 777",
    layout="wide"
)

# HEADER

st.markdown(
    """
    <div style="text-align:center;">
        <h1 style="
            font-size:3.2em;
            background: linear-gradient(90deg, #19547B 30%, #28A3D1 100%);
            color: transparent;
            background-clip: text;
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            margin-bottom:-14px;
            font-weight:900;
            letter-spacing:1px;
        ">
            Urban Sentiment & Mobility Intelligence
        </h1>
        <h2 style="
            background: linear-gradient(90deg, #28A3D1 60%, #19547B 100%);
            color: transparent;
            background-clip: text;
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            font-size:2em;
            margin-top:-8px;margin-bottom:0px;
            font-weight:700;">
            MET CS 777 – Big Data Analytics @ BU
        </h2>
        <div style='color:#94e9ff; margin-bottom:18px; font-style:italic; font-size:18px;'>
            2023 Congestion, Weather & Social Mood in NYC
        </div>
    </div>
    """, unsafe_allow_html=True
)
st.markdown("---")

DATA_PATH = (
    "/Users/tanmayharwani/Documents/CS 777 Big Data Analytics/"
    "Term Project/Term Project Code/data/processed/predicted_congestion_with_umi.parquet"
)

@st.cache_data
def load_data():
    df = pd.read_parquet(DATA_PATH)
    df["pickup_month"] = df["pickup_month"].astype(int)
    df["pickup_hour"] = df["pickup_hour"].astype(int)
    return df

df = load_data()


with st.sidebar:
    st.title("Filters")
    months = sorted(df["pickup_month"].unique())
    hours  = sorted(df["pickup_hour"].unique())
    month_map = {i: pd.Timestamp(f"2023-{i:02d}-01").strftime("%b") for i in months}
    selected_month = st.selectbox(
        "Month", [0] + months, format_func=lambda x: "All" if x == 0 else month_map.get(x, str(x))
    )
    selected_hour = st.selectbox(
        "Hour of Day", [-1] + hours, format_func=lambda x: "All" if x == -1 else str(x)
    )

filtered = df.copy()
if selected_month != 0:
    filtered = filtered[filtered["pickup_month"] == selected_month]
if selected_hour != -1:
    filtered = filtered[filtered["pickup_hour"] == selected_hour]


k1, k2, k3, k4 = st.columns(4)
k1.metric(
    "Avg. Congestion Level",
    f"{filtered['pred_congestion_level'].mean():.2f}" if not filtered.empty else "N/A",
)
k2.metric(
    "Avg. Urban Mood Index (UMI)",
    f"{filtered['UMI'].mean():+.2f}" if not filtered.empty else "N/A",
    delta="🙂" if not filtered.empty and filtered['UMI'].mean() > 0 else "😡" if not filtered.empty and filtered['UMI'].mean() < -0.2 else "😐"
)
k3.metric(
    "Avg. Sentiment Score",
    f"{filtered['avg_sentiment_score'].mean():+.2f}" if not filtered.empty else "N/A"
)
k4.metric(
    "Avg. Temp (°C)",
    f"{filtered['avg_temp'].mean():.1f}" if not filtered.empty else "N/A"
)

st.markdown("---")

st.markdown("### Trends Over Time")
from plotly.subplots import make_subplots

if selected_month == 0 and selected_hour == -1:
    groupdf = df.groupby("pickup_hour").agg(
        avg_pred_congestion=('pred_congestion_level', 'mean'),
        avg_umi=('UMI', 'mean'),
        avg_sentiment=('avg_sentiment_score', 'mean'),
        avg_temp=('avg_temp', 'mean')
    ).reset_index()
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Scatter(
        x=groupdf["pickup_hour"], y=groupdf["avg_pred_congestion"],
        mode="lines+markers", name="Congestion",
        line=dict(color="#19547b", width=3)), secondary_y=False)
    fig.add_trace(go.Scatter(
        x=groupdf["pickup_hour"], y=groupdf["avg_umi"],
        mode="lines+markers", name="UMI",
        line=dict(color="#28A3D1", width=3)), secondary_y=False)
    fig.add_trace(go.Scatter(
        x=groupdf["pickup_hour"], y=groupdf["avg_sentiment"],
        mode="lines+markers", name="Sentiment",
        line=dict(color="#88E0EF", width=3, dash="dash")), secondary_y=False)
    fig.add_trace(go.Scatter(
        x=groupdf["pickup_hour"], y=groupdf["avg_temp"],
        mode="lines+markers", name="Temperature (°C)",
        line=dict(color="#ffc300", width=2, dash="dot")), secondary_y=True)
    fig.update_layout(
        title_text="Aggregated Hourly Patterns: Congestion, UMI, Sentiment, Temperature",
        legend=dict(orientation="h", yanchor="bottom"),
        plot_bgcolor="rgba(0,0,0,0)"
    )
    fig.update_yaxes(title_text="Congestion / UMI / Sentiment", secondary_y=False, range=[-1,1])
    fig.update_yaxes(title_text="Temperature (°C)", secondary_y=True, showgrid=False)
    fig.update_xaxes(title_text="Hour of Day", dtick=1)
    st.plotly_chart(fig, use_container_width=True)
else:
    st.info("Showing single hour/month—no full time-series available.")

st.markdown("---")

# HEATMAP: MONTH x HOUR GRID

st.markdown("### Month–Hour Heatmap: Congestion Level")
all_months = np.arange(1, 13)
all_hours = np.arange(0, 24)
heatmap_grid = pd.DataFrame([(m, h) for m in all_months for h in all_hours], columns=["pickup_month", "pickup_hour"])
hm = pd.merge(heatmap_grid, df[["pickup_month", "pickup_hour", "pred_congestion_level"]], on=["pickup_month", "pickup_hour"], how="left")
hm_pivot = hm.pivot(index="pickup_hour", columns="pickup_month", values="pred_congestion_level")

fig_heat = px.imshow(
    hm_pivot,
    labels=dict(x="Month", y="Hour", color="Congestion"),
    x=[pd.Timestamp(f"2023-{m:02d}-01").strftime("%b") for m in all_months],
    y=all_hours,
    aspect="auto",
    color_continuous_scale="YlOrRd",
    zmin=0, zmax=1
)
fig_heat.update_traces(colorbar_title_side="right", hoverongaps=True)
fig_heat.update_layout(
    xaxis={'side': 'top'},
    margin=dict(l=40, r=10, b=50, t=40),
    font=dict(size=13),
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)"
)
st.plotly_chart(fig_heat, use_container_width=True)
st.markdown("---")

# UMI INSIGHTS

st.markdown("### Urban Mood Index (UMI): Best & Worst Periods")
top_umi = df.nlargest(5, "UMI")
bot_umi = df.nsmallest(5, "UMI")
c1, c2 = st.columns(2)
with c1:
    st.markdown("**Top 5 Urban Mood Hours**")
    st.dataframe(top_umi.style.background_gradient(subset=['UMI'], cmap="viridis", low=0.1, high=0.4), hide_index=True)
with c2:
    st.markdown("**Worst 5 Urban Mood Hours**")
    st.dataframe(bot_umi.style.background_gradient(subset=['UMI'], cmap="magma", low=0.1, high=0.4), hide_index=True)
st.markdown("---")


# RAW DATA TABLE

st.markdown("### Explore the Data")
st.dataframe(filtered, use_container_width=True)
st.download_button(
    "Download Filtered Data as CSV",
    data=filtered.to_csv(index=False),
    file_name="urban_sentiment_mobility_filtered.csv",
)

# FOOTER

st.markdown(
    "<hr><p style='text-align:center; font-size:1em;'>Developed by Tanmay & Saurabh — MET CS 777 — Group 5 </p>",
    unsafe_allow_html=True
)