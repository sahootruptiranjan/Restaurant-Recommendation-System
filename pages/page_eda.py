"""
Page 1: Overview & EDA
Key metrics, distribution plots, location and cuisine analysis.
"""

import streamlit as st
import pandas as pd
from utils.charts import (
    rating_distribution, cost_distribution, votes_distribution,
    top_locations_bar, top_cuisines_bar, rest_type_bar,
    avg_rating_by_location, cost_vs_rating_scatter,
    online_order_pie, book_table_pie, rating_band_donut,
    cost_tier_bar, correlation_heatmap, location_cuisine_heatmap,
)
from utils.data_loader import get_summary_stats


def render(df: pd.DataFrame):
    st.markdown("## 🔍 Exploratory Data Analysis")
    st.markdown("Deep-dive into the Zomato Bangalore dataset — 51K+ restaurants across 93 localities.")

    # ── KPI Row ───────────────────────────────────────────────────────────────
    stats = get_summary_stats(df)
    k1, k2, k3, k4, k5 = st.columns(5)
    _kpi(k1, "🍽️ Restaurants", f"{stats['total_restaurants']:,}")
    _kpi(k2, "📍 Locations", str(stats["locations"]))
    _kpi(k3, "🌍 Cuisines", str(stats["cuisines"]))
    _kpi(k4, "⭐ Avg Rating", f"{stats['avg_rating']}" if stats["avg_rating"] else "—")
    _kpi(k5, "💰 Avg Cost", f"₹{int(stats['avg_cost']):,}" if stats["avg_cost"] else "—")

    st.divider()

    # ── Distribution Row ──────────────────────────────────────────────────────
    st.markdown("### 📊 Core Distributions")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.plotly_chart(rating_distribution(df), use_container_width=True)
    with c2:
        st.plotly_chart(cost_distribution(df), use_container_width=True)
    with c3:
        st.plotly_chart(votes_distribution(df), use_container_width=True)

    # ── Rating + Cost bands ───────────────────────────────────────────────────
    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(rating_band_donut(df), use_container_width=True)
    with c2:
        st.plotly_chart(cost_tier_bar(df), use_container_width=True)

    # ── Availability ──────────────────────────────────────────────────────────
    st.markdown("### 📱 Service Availability")
    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(online_order_pie(df), use_container_width=True)
    with c2:
        st.plotly_chart(book_table_pie(df), use_container_width=True)

    st.divider()

    # ── Location & Cuisine ────────────────────────────────────────────────────
    st.markdown("### 📍 Locations & Cuisines")
    c1, c2 = st.columns(2)
    with c1:
        top_n = st.slider("Top N Locations", 5, 30, 15, key="loc_slider")
        st.plotly_chart(top_locations_bar(df, top_n), use_container_width=True)
    with c2:
        top_c = st.slider("Top N Cuisines", 5, 30, 20, key="cui_slider")
        st.plotly_chart(top_cuisines_bar(df, top_c), use_container_width=True)

    st.plotly_chart(avg_rating_by_location(df), use_container_width=True)

    # ── Restaurant Type ───────────────────────────────────────────────────────
    st.markdown("### 🏪 Restaurant Types")
    st.plotly_chart(rest_type_bar(df), use_container_width=True)

    st.divider()

    # ── Scatter ───────────────────────────────────────────────────────────────
    st.markdown("### 💲 Cost vs Rating")
    st.plotly_chart(cost_vs_rating_scatter(df), use_container_width=True)

    # ── Heatmaps ──────────────────────────────────────────────────────────────
    st.markdown("### 🗺️ Location × Cuisine Density")
    st.plotly_chart(location_cuisine_heatmap(df), use_container_width=True)

    st.markdown("### 🔗 Feature Correlation")
    st.plotly_chart(correlation_heatmap(df), use_container_width=True)

    # ── Raw Data Preview ──────────────────────────────────────────────────────
    with st.expander("📋 Raw Data Preview (first 200 rows)"):
        display_cols = [c for c in [
            "name", "location", "cuisines", "rate", "votes",
            "approx_cost", "online_order", "book_table",
            "rest_type", "rating_band", "cost_tier",
        ] if c in df.columns]
        st.dataframe(df[display_cols].head(200), use_container_width=True)


def _kpi(col, label: str, value: str):
    col.markdown(
        f"""
        <div style="
            background: rgba(226,55,68,0.12);
            border: 1px solid rgba(226,55,68,0.3);
            border-radius: 12px;
            padding: 16px;
            text-align: center;
        ">
            <div style="font-size:13px; color:#aaa; margin-bottom:4px;">{label}</div>
            <div style="font-size:22px; font-weight:700; color:#E23744;">{value}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
