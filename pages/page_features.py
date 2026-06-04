"""
Page 5: Feature Engineering & Advanced Insights
Composite scores, engineered features, and statistical deep dives.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from scipy import stats

from utils.charts import PALETTE, LAYOUT_DEFAULTS, _apply_defaults, correlation_heatmap


def render(df: pd.DataFrame):
    st.markdown("## ⚙️ Feature Engineering & Advanced Insights")
    st.markdown(
        "Engineered features derived from raw data — composite scores, "
        "popularity indices, cuisine diversity, and statistical relationships."
    )

    tab1, tab2, tab3 = st.tabs([
        "🏅 Composite Scoring", "📊 Statistical Analysis", "🔬 Feature Distributions"
    ])

    with tab1:
        _composite_scoring(df)
    with tab2:
        _statistical_analysis(df)
    with tab3:
        _feature_distributions(df)


# ─── Composite Scoring ────────────────────────────────────────────────────────

def _composite_scoring(df: pd.DataFrame):
    st.markdown("### 🏅 Composite Score = Rating × log(Votes + 1)")
    st.markdown(
        "This metric rewards both quality (rating) and trust (votes). "
        "A restaurant with rating 4.5 and 10 votes scores lower than one with 4.2 and 10,000 votes."
    )

    if "composite_score" not in df.columns:
        st.warning("Composite score not available.")
        return

    # Top by composite score
    top_n = st.slider("Show top N restaurants", 5, 30, 15, key="comp_n")
    min_votes = st.slider("Min votes", 0, 500, 100, key="comp_votes")

    filtered = df[df["votes"] >= min_votes] if "votes" in df.columns else df
    top = filtered.nlargest(top_n, "composite_score")

    fig = go.Figure(go.Bar(
        x=top["composite_score"].round(2),
        y=top["name"],
        orientation="h",
        marker=dict(
            color=top["composite_score"],
            colorscale="Reds",
            showscale=True,
            colorbar=dict(title="Score"),
        ),
        text=top["rate"].apply(lambda x: f"★{x:.1f}" if pd.notna(x) else ""),
        textposition="outside",
    ))
    fig.update_layout(
        title=f"Top {top_n} by Composite Score (min {min_votes} votes)",
        xaxis_title="Composite Score",
        yaxis=dict(autorange="reversed"),
        **LAYOUT_DEFAULTS,
    )
    st.plotly_chart(_apply_defaults(fig), use_container_width=True)

    # Composite vs raw rating comparison
    if "rate" in top.columns:
        fig2 = go.Figure()
        fig2.add_trace(go.Bar(
            name="Composite Score (normalised)",
            x=top["name"],
            y=(top["composite_score"] / top["composite_score"].max() * 5).round(2),
            marker_color=PALETTE["primary"],
            opacity=0.75,
        ))
        fig2.add_trace(go.Bar(
            name="Raw Rating",
            x=top["name"],
            y=top["rate"],
            marker_color=PALETTE["info"],
            opacity=0.75,
        ))
        fig2.update_layout(
            barmode="group",
            title="Composite Score vs Raw Rating (normalised to 5)",
            yaxis_title="Score",
            **LAYOUT_DEFAULTS,
        )
        st.plotly_chart(_apply_defaults(fig2), use_container_width=True)

    # Popularity score
    if "popularity_score" in df.columns:
        st.markdown("### 📈 Popularity Score (normalised votes 0–100)")
        top_pop = df.nlargest(top_n, "popularity_score")[
            ["name", "location", "votes", "rate", "popularity_score"]
        ]
        st.dataframe(top_pop.style.background_gradient(
            subset=["popularity_score"], cmap="Reds"
        ), use_container_width=True)


# ─── Statistical Analysis ─────────────────────────────────────────────────────

def _statistical_analysis(df: pd.DataFrame):
    st.markdown("### 📊 Statistical Deep Dive")

    # Online order vs rating
    if "online_order" in df.columns and "rate" in df.columns:
        st.markdown("#### Online Order vs Rating")
        oo_yes = df[df["online_order"] == True]["rate"].dropna()
        oo_no = df[df["online_order"] == False]["rate"].dropna()

        c1, c2 = st.columns(2)
        with c1:
            st.metric("Avg Rating (Online Order ✅)", f"{oo_yes.mean():.3f}")
            st.metric("Avg Rating (No Online Order ❌)", f"{oo_no.mean():.3f}")
        with c2:
            t_stat, p_val = stats.ttest_ind(oo_yes, oo_no)
            st.metric("t-statistic", f"{t_stat:.4f}")
            significance = "✅ Significant (p < 0.05)" if p_val < 0.05 else "❌ Not Significant"
            st.metric("p-value", f"{p_val:.4e}", delta=significance, delta_color="off")

        fig = go.Figure()
        for group, label, color in [(oo_yes, "Online Order", PALETTE["success"]),
                                     (oo_no, "No Online Order", PALETTE["primary"])]:
            fig.add_trace(go.Box(
                y=group, name=label, marker_color=color,
                boxmean="sd", opacity=0.8,
            ))
        fig.update_layout(title="Rating Distribution by Online Order", **LAYOUT_DEFAULTS)
        st.plotly_chart(_apply_defaults(fig), use_container_width=True)

    # Book table vs rating
    if "book_table" in df.columns and "rate" in df.columns:
        st.markdown("#### Table Booking vs Rating")
        bt_yes = df[df["book_table"] == True]["rate"].dropna()
        bt_no = df[df["book_table"] == False]["rate"].dropna()

        c1, c2 = st.columns(2)
        with c1:
            st.metric("Avg Rating (Booking ✅)", f"{bt_yes.mean():.3f}")
            st.metric("Avg Rating (No Booking ❌)", f"{bt_no.mean():.3f}")
        with c2:
            t_stat, p_val = stats.ttest_ind(bt_yes, bt_no)
            st.metric("t-statistic", f"{t_stat:.4f}")
            significance = "✅ Significant (p < 0.05)" if p_val < 0.05 else "❌ Not Significant"
            st.metric("p-value", f"{p_val:.4e}", delta=significance, delta_color="off")

        fig = go.Figure()
        for group, label, color in [(bt_yes, "Table Booking", PALETTE["info"]),
                                     (bt_no, "No Booking", PALETTE["accent"])]:
            fig.add_trace(go.Box(
                y=group, name=label, marker_color=color,
                boxmean="sd", opacity=0.8,
            ))
        fig.update_layout(title="Rating Distribution by Table Booking", **LAYOUT_DEFAULTS)
        st.plotly_chart(_apply_defaults(fig), use_container_width=True)

    # Cuisine count vs rating
    if "cuisine_count" in df.columns and "rate" in df.columns:
        st.markdown("#### Cuisine Diversity vs Rating")
        cc_df = df.dropna(subset=["cuisine_count", "rate"])
        cc_grouped = (
            cc_df.groupby("cuisine_count")["rate"]
            .agg(["mean", "count"])
            .query("count >= 10")
            .reset_index()
        )
        fig = go.Figure()
        fig.add_trace(go.Bar(
            x=cc_grouped["cuisine_count"].astype(str),
            y=cc_grouped["mean"].round(3),
            marker=dict(
                color=cc_grouped["mean"],
                colorscale="RdYlGn",
                cmin=3.0, cmax=4.5,
                showscale=True,
            ),
            text=cc_grouped["count"].apply(lambda x: f"n={x}"),
            textposition="outside",
        ))
        fig.update_layout(
            title="Avg Rating by Number of Cuisines Offered",
            xaxis_title="Cuisine Count",
            yaxis_title="Avg Rating",
            **LAYOUT_DEFAULTS,
        )
        st.plotly_chart(_apply_defaults(fig), use_container_width=True)

    # Correlation matrix
    st.markdown("#### 🔗 Feature Correlation Matrix")
    st.plotly_chart(correlation_heatmap(df), use_container_width=True)


# ─── Feature Distributions ────────────────────────────────────────────────────

def _feature_distributions(df: pd.DataFrame):
    st.markdown("### 🔬 Engineered Feature Distributions")

    eng_features = {
        "composite_score": "Composite Score (rating × log votes)",
        "popularity_score": "Popularity Score (normalised votes)",
        "cuisine_count": "Cuisine Count per Restaurant",
        "review_count": "Review Count per Restaurant",
    }

    available = {k: v for k, v in eng_features.items() if k in df.columns}
    if not available:
        st.warning("No engineered features found. Ensure data is loaded correctly.")
        return

    for col, label in available.items():
        data = df[col].dropna()
        if data.empty:
            continue

        fig = go.Figure()
        fig.add_trace(go.Histogram(
            x=data,
            nbinsx=40,
            marker_color=PALETTE["primary"],
            opacity=0.82,
            name=label,
        ))
        # Add mean line
        mean_val = data.mean()
        fig.add_vline(
            x=mean_val,
            line_dash="dash",
            line_color=PALETTE["accent"],
            annotation_text=f"Mean: {mean_val:.2f}",
            annotation_font_color=PALETTE["accent"],
        )
        fig.update_layout(
            title=f"Distribution: {label}",
            xaxis_title=label,
            yaxis_title="Count",
            **LAYOUT_DEFAULTS,
        )
        st.plotly_chart(_apply_defaults(fig), use_container_width=True)

        # Summary stats
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Mean", f"{data.mean():.3f}")
        c2.metric("Median", f"{data.median():.3f}")
        c3.metric("Std Dev", f"{data.std():.3f}")
        c4.metric("Max", f"{data.max():.3f}")
        st.divider()
