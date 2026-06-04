"""
Page 4: Location & Cuisine Intelligence
Deep-dive into area-specific and cuisine-specific metrics.
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from utils.recommender import get_location_insights, get_cuisine_insights
from utils.data_loader import get_unique_sorted, get_cuisine_list
from utils.charts import PALETTE, LAYOUT_DEFAULTS, _apply_defaults


def render(df: pd.DataFrame):
    st.markdown("## 📍 Location & Cuisine Intelligence")

    tab1, tab2, tab3 = st.tabs([
        "🗺️ Location Analysis", "🍴 Cuisine Analysis", "🔎 Area Explorer"
    ])

    with tab1:
        _location_analysis(df)
    with tab2:
        _cuisine_analysis(df)
    with tab3:
        _area_explorer(df)


# ─── Location Analysis ────────────────────────────────────────────────────────

def _location_analysis(df: pd.DataFrame):
    st.markdown("### 🗺️ Location-Level Metrics")

    loc_df = get_location_insights(df)
    if loc_df.empty:
        st.warning("Location data not available.")
        return

    # Overview table
    with st.expander("📋 Full Location Table", expanded=False):
        st.dataframe(loc_df, use_container_width=True, hide_index=True)

    top_n = st.slider("Show top N locations", 5, 40, 20, key="loc_topn")
    top_loc = loc_df.head(top_n)

    # Restaurant count
    fig1 = go.Figure(go.Bar(
        x=top_loc["restaurant_count"],
        y=top_loc["location"],
        orientation="h",
        marker=dict(color=top_loc["restaurant_count"], colorscale="Reds", showscale=False),
    ))
    fig1.update_layout(
        title="Restaurant Density by Location",
        xaxis_title="Count",
        yaxis=dict(autorange="reversed"),
        **LAYOUT_DEFAULTS,
    )
    st.plotly_chart(_apply_defaults(fig1), use_container_width=True)

    c1, c2 = st.columns(2)

    # Avg rating
    with c1:
        sorted_rating = top_loc.sort_values("avg_rating", ascending=False)
        fig2 = go.Figure(go.Bar(
            x=sorted_rating["location"],
            y=sorted_rating["avg_rating"],
            marker=dict(
                color=sorted_rating["avg_rating"],
                colorscale="RdYlGn",
                cmin=3.0, cmax=4.5,
                showscale=True,
            ),
        ))
        fig2.update_layout(title="Avg Rating by Location", **LAYOUT_DEFAULTS)
        st.plotly_chart(_apply_defaults(fig2), use_container_width=True)

    # Avg cost
    with c2:
        sorted_cost = top_loc.sort_values("avg_cost", ascending=False)
        fig3 = go.Figure(go.Bar(
            x=sorted_cost["location"],
            y=sorted_cost["avg_cost"],
            marker=dict(
                color=sorted_cost["avg_cost"],
                colorscale="Blues",
                showscale=True,
                colorbar=dict(title="₹"),
            ),
        ))
        fig3.update_layout(
            title="Avg Cost for Two by Location",
            yaxis_title="₹",
            **LAYOUT_DEFAULTS,
        )
        st.plotly_chart(_apply_defaults(fig3), use_container_width=True)

    # Online order pct
    fig4 = go.Figure(go.Bar(
        x=top_loc.sort_values("online_order_pct", ascending=False)["location"],
        y=top_loc.sort_values("online_order_pct", ascending=False)["online_order_pct"],
        marker_color=PALETTE["success"],
        opacity=0.85,
    ))
    fig4.update_layout(
        title="Online Order Adoption % by Location",
        yaxis_title="%",
        **LAYOUT_DEFAULTS,
    )
    st.plotly_chart(_apply_defaults(fig4), use_container_width=True)


# ─── Cuisine Analysis ─────────────────────────────────────────────────────────

def _cuisine_analysis(df: pd.DataFrame):
    st.markdown("### 🍴 Cuisine-Level Metrics")

    cui_df = get_cuisine_insights(df)
    if cui_df.empty:
        st.warning("Cuisine data not available.")
        return

    top_n = st.slider("Show top N cuisines", 10, 50, 25, key="cui_topn")
    top_cui = cui_df.head(top_n)

    with st.expander("📋 Full Cuisine Table", expanded=False):
        st.dataframe(cui_df, use_container_width=True, hide_index=True)

    # Count
    fig1 = go.Figure(go.Bar(
        x=top_cui["count"],
        y=top_cui["cuisine"],
        orientation="h",
        marker=dict(color=top_cui["count"], colorscale="Reds", showscale=False),
    ))
    fig1.update_layout(
        title=f"Top {top_n} Cuisines by Restaurant Count",
        xaxis_title="Count",
        yaxis=dict(autorange="reversed"),
        **LAYOUT_DEFAULTS,
    )
    st.plotly_chart(_apply_defaults(fig1), use_container_width=True)

    c1, c2 = st.columns(2)

    with c1:
        top_rated = cui_df[cui_df["count"] >= 30].nlargest(15, "avg_rating")
        fig2 = go.Figure(go.Bar(
            x=top_rated["cuisine"],
            y=top_rated["avg_rating"],
            marker=dict(
                color=top_rated["avg_rating"],
                colorscale="RdYlGn",
                cmin=3.0, cmax=4.5,
                showscale=True,
            ),
        ))
        fig2.update_layout(
            title="Highest Rated Cuisines (min 30 restaurants)",
            yaxis_title="Avg Rating",
            **LAYOUT_DEFAULTS,
        )
        st.plotly_chart(_apply_defaults(fig2), use_container_width=True)

    with c2:
        priciest = cui_df[cui_df["count"] >= 20].nlargest(15, "avg_cost")
        fig3 = go.Figure(go.Bar(
            x=priciest["cuisine"],
            y=priciest["avg_cost"],
            marker=dict(
                color=priciest["avg_cost"],
                colorscale="Purples",
                showscale=True,
                colorbar=dict(title="₹"),
            ),
        ))
        fig3.update_layout(
            title="Most Expensive Cuisines (avg cost for two)",
            yaxis_title="₹",
            **LAYOUT_DEFAULTS,
        )
        st.plotly_chart(_apply_defaults(fig3), use_container_width=True)

    # Scatter: count vs rating
    fig4 = go.Figure(go.Scatter(
        x=cui_df["count"],
        y=cui_df["avg_rating"],
        mode="markers+text",
        text=cui_df["cuisine"],
        textposition="top center",
        textfont=dict(size=9, color=PALETTE["muted"]),
        marker=dict(
            size=cui_df["count"] / cui_df["count"].max() * 40 + 5,
            color=cui_df["avg_rating"],
            colorscale="RdYlGn",
            cmin=3.0, cmax=4.5,
            showscale=True,
        ),
        hovertemplate="<b>%{text}</b><br>Count: %{x}<br>Avg Rating: %{y:.2f}<extra></extra>",
    ))
    fig4.update_layout(
        title="Cuisine Popularity vs Quality Bubble Chart",
        xaxis_title="Restaurant Count (popularity)",
        yaxis_title="Avg Rating (quality)",
        **LAYOUT_DEFAULTS,
    )
    st.plotly_chart(_apply_defaults(fig4), use_container_width=True)


# ─── Area Explorer ────────────────────────────────────────────────────────────

def _area_explorer(df: pd.DataFrame):
    st.markdown("### 🔎 Explore a Specific Area")

    locations = get_unique_sorted(df, "location")
    selected_loc = st.selectbox("Select Location", locations, key="area_loc")

    area_df = df[df["location"].str.lower() == selected_loc.lower()]
    if area_df.empty:
        st.warning("No data for this location.")
        return

    # KPIs
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Restaurants", len(area_df))
    m2.metric("Avg Rating", f"{area_df['rate'].mean():.2f}" if "rate" in area_df.columns else "—")
    m3.metric("Avg Cost", f"₹{int(area_df['approx_cost'].mean()):,}" if "approx_cost" in area_df.columns else "—")
    if "online_order" in area_df.columns:
        m4.metric("Online Order %", f"{area_df['online_order'].mean()*100:.1f}%")

    st.divider()

    # Top restaurants in this area
    st.markdown(f"#### 🏆 Top Restaurants in {selected_loc}")
    if "composite_score" in area_df.columns:
        top_area = (
            area_df[area_df.get("votes", pd.Series(dtype=int)) >= 20]
            if "votes" in area_df.columns
            else area_df
        ).nlargest(10, "composite_score")[
            [c for c in ["name", "cuisines", "rate", "votes", "approx_cost", "online_order", "rating_band"] if c in area_df.columns]
        ]
        if "rate" in top_area.columns:
            top_area["rate"] = top_area["rate"].apply(lambda x: f"⭐ {x:.1f}" if pd.notna(x) else "—")
        if "approx_cost" in top_area.columns:
            top_area["approx_cost"] = top_area["approx_cost"].apply(
                lambda x: f"₹{int(x):,}" if pd.notna(x) else "—"
            )
        if "online_order" in top_area.columns:
            top_area["online_order"] = top_area["online_order"].map({True: "✅", False: "❌"})
        st.dataframe(top_area, use_container_width=True, hide_index=True)

    # Cuisine breakdown for this area
    st.markdown(f"#### 🍴 Cuisine Mix in {selected_loc}")
    exploded = area_df.copy()
    exploded["cuisine"] = exploded["cuisines"].str.split(",")
    exploded = exploded.explode("cuisine")
    exploded["cuisine"] = exploded["cuisine"].str.strip()
    counts = exploded["cuisine"].value_counts().head(15)

    fig = go.Figure(go.Bar(
        x=counts.values,
        y=counts.index,
        orientation="h",
        marker_color=PALETTE["primary"],
        opacity=0.85,
    ))
    fig.update_layout(
        title=f"Top Cuisines in {selected_loc}",
        xaxis_title="Count",
        yaxis=dict(autorange="reversed"),
        **LAYOUT_DEFAULTS,
    )
    st.plotly_chart(_apply_defaults(fig), use_container_width=True)
