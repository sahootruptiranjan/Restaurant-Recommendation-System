"""
Page 3: Sentiment Analysis
- Review-level polarity and subjectivity
- Restaurant-level sentiment summary
- Keyword and wordcloud analysis
"""

import streamlit as st
import pandas as pd
import numpy as np
from collections import Counter

from utils.sentiment import (
    compute_restaurant_sentiment,
    get_restaurant_reviews_analysis,
    extract_review_texts,
    analyze_sentiment,
)
from utils.charts import (
    sentiment_gauge, sentiment_bar, polarity_histogram, PALETTE
)
import plotly.graph_objects as go
import plotly.express as px


LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(color="#EAEAEA", family="DM Sans, sans-serif"),
    margin=dict(l=40, r=40, t=50, b=40),
)


def render(df: pd.DataFrame):
    st.markdown("## 💬 Sentiment Analysis")
    st.markdown("Analyse customer reviews using NLP to understand restaurant perception.")

    tab1, tab2 = st.tabs(["🏪 Restaurant Deep Dive", "📈 Dataset-Wide Insights"])

    with tab1:
        _restaurant_sentiment(df)
    with tab2:
        _dataset_sentiment(df)


# ─── Per-Restaurant ───────────────────────────────────────────────────────────

def _restaurant_sentiment(df: pd.DataFrame):
    st.markdown("### 🏪 Analyse a Specific Restaurant")

    # Only restaurants with reviews
    has_reviews = df[df["review_count"] > 0] if "review_count" in df.columns else df
    all_names = sorted(has_reviews["name"].unique().tolist())

    if not all_names:
        st.warning("No restaurants with review data found.")
        return

    selected = st.selectbox("Select restaurant", all_names, key="sent_name")

    # Pick best entry (highest votes)
    candidates = df[df["name"] == selected]
    if "votes" in candidates.columns:
        row = candidates.loc[candidates["votes"].idxmax()]
    else:
        row = candidates.iloc[0]

    analysis = get_restaurant_reviews_analysis(row)

    if "error" in analysis:
        st.info(analysis["error"])
        return

    # ── Metrics row ───────────────────────────────────────────────────────────
    total = analysis["total_reviews"]
    counts = analysis["label_counts"]
    avg_pol = analysis["avg_polarity"]
    avg_sub = analysis["avg_subjectivity"]

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total Reviews", total)
    m2.metric("Positive", counts.get("Positive", 0))
    m3.metric("Neutral", counts.get("Neutral", 0))
    m4.metric("Negative", counts.get("Negative", 0))

    # ── Gauge + Bar ───────────────────────────────────────────────────────────
    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(sentiment_gauge(avg_pol), use_container_width=True)
    with c2:
        st.plotly_chart(sentiment_bar(counts), use_container_width=True)

    # ── Subjectivity ──────────────────────────────────────────────────────────
    st.markdown(f"**Average Subjectivity:** `{avg_sub:.3f}` *(0 = factual, 1 = highly opinionated)*")

    # ── Polarity histogram ────────────────────────────────────────────────────
    polarities = [s["polarity"] for s in analysis["sentiments"]]
    st.plotly_chart(polarity_histogram(polarities), use_container_width=True)

    # ── Keywords ──────────────────────────────────────────────────────────────
    st.markdown("#### 🔑 Top Keywords")
    kw = analysis["keywords"]
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("**Most Frequent Words**")
        _keyword_list(kw["top_words"][:10], PALETTE["info"])
    with c2:
        st.markdown("**Positive Signals**")
        _keyword_list(kw["positive"][:8], PALETTE["success"])
    with c3:
        st.markdown("**Negative Signals**")
        _keyword_list(kw["negative"][:8], PALETTE["primary"])

    # ── Individual reviews ────────────────────────────────────────────────────
    with st.expander("📝 View Individual Reviews"):
        for i, (text, sent) in enumerate(
            zip(analysis["texts"], analysis["sentiments"])
        ):
            color = (
                "#2ECC71" if sent["label"] == "Positive"
                else "#E23744" if sent["label"] == "Negative"
                else "#F39C12"
            )
            st.markdown(
                f"""<div style="
                    border-left: 3px solid {color};
                    padding: 8px 12px;
                    margin: 6px 0;
                    background: rgba(255,255,255,0.04);
                    border-radius: 4px;
                    font-size:13px;
                ">
                    <span style="color:{color}; font-weight:600;">{sent['label']}</span>
                    &nbsp;(polarity: {sent['polarity']:.3f})
                    <br/>{text[:300]}{'...' if len(text) > 300 else ''}
                </div>""",
                unsafe_allow_html=True,
            )
            if i >= 19:
                st.caption(f"Showing 20 of {len(analysis['texts'])} reviews")
                break


# ─── Dataset-Wide ─────────────────────────────────────────────────────────────

def _dataset_sentiment(df: pd.DataFrame):
    st.markdown("### 📈 Sentiment Across All Restaurants")
    st.info("Computing sentiment for restaurants with reviews. This may take a moment...")

    if st.button("▶ Run Dataset Sentiment Analysis", type="primary"):
        with st.spinner("Analysing reviews across dataset..."):
            sent_df = compute_restaurant_sentiment(df)
        st.session_state["sent_df"] = sent_df

    sent_df = st.session_state.get("sent_df", None)
    if sent_df is None:
        st.caption("Click the button above to run the analysis.")
        return

    has_sent = sent_df.dropna(subset=["avg_polarity"])
    if has_sent.empty:
        st.warning("No sentiment data available.")
        return

    # ── Label distribution ────────────────────────────────────────────────────
    label_counts = has_sent["sentiment_label"].value_counts()
    fig = go.Figure(go.Pie(
        labels=label_counts.index.tolist(),
        values=label_counts.values.tolist(),
        hole=0.5,
        marker_colors=[PALETTE["success"], PALETTE["warning"], PALETTE["primary"]],
    ))
    fig.update_layout(title="Sentiment Distribution (restaurant-level)", **LAYOUT)
    st.plotly_chart(fig, use_container_width=True)

    # ── Polarity vs Rating ────────────────────────────────────────────────────
    if "rate" in has_sent.columns:
        scatter_df = has_sent.dropna(subset=["rate", "avg_polarity"])
        fig2 = go.Figure(go.Scattergl(
            x=scatter_df["rate"],
            y=scatter_df["avg_polarity"],
            mode="markers",
            marker=dict(
                color=scatter_df["avg_polarity"],
                colorscale="RdYlGn",
                size=5,
                opacity=0.55,
                showscale=True,
                colorbar=dict(title="Polarity"),
            ),
            text=scatter_df["name"],
            hovertemplate="<b>%{text}</b><br>Rating: %{x}<br>Polarity: %{y:.3f}<extra></extra>",
        ))
        fig2.update_layout(
            title="Zomato Rating vs Review Sentiment Polarity",
            xaxis_title="Zomato Rating",
            yaxis_title="Avg Sentiment Polarity",
            **LAYOUT,
        )
        st.plotly_chart(fig2, use_container_width=True)

    # ── Top positive / negative restaurants ───────────────────────────────────
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### 😄 Happiest Restaurants (by review sentiment)")
        top_pos = (
            has_sent[has_sent["review_count"] >= 3]
            .nlargest(10, "avg_polarity")[["name", "location", "rate", "avg_polarity"]]
        )
        top_pos["avg_polarity"] = top_pos["avg_polarity"].round(3)
        st.dataframe(top_pos, use_container_width=True, hide_index=True)

    with c2:
        st.markdown("#### 😞 Most Criticised Restaurants")
        top_neg = (
            has_sent[has_sent["review_count"] >= 3]
            .nsmallest(10, "avg_polarity")[["name", "location", "rate", "avg_polarity"]]
        )
        top_neg["avg_polarity"] = top_neg["avg_polarity"].round(3)
        st.dataframe(top_neg, use_container_width=True, hide_index=True)


# ─── Helpers ──────────────────────────────────────────────────────────────────

def _keyword_list(items: list, color: str):
    if not items:
        st.caption("None found")
        return
    for word, count in items:
        st.markdown(
            f'<span style="color:{color}; font-weight:600;">{word}</span>'
            f' <span style="color:#888; font-size:11px;">({count})</span>',
            unsafe_allow_html=True,
        )
