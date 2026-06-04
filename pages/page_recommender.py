"""
Page 2: Restaurant Recommender
- Preference-based filtering
- Similar restaurant finder (content-based)
"""

import streamlit as st
import pandas as pd
import numpy as np
from utils.recommender import (
    build_similarity_matrix,
    find_similar_restaurants,
    recommend_by_preferences,
    get_top_restaurants,
)
from utils.charts import similarity_bar
from utils.data_loader import get_unique_sorted, get_cuisine_list


def render(df: pd.DataFrame):
    st.markdown("## 🤖 Restaurant Recommender")

    tab1, tab2, tab3 = st.tabs([
        "🎯 Preference-Based", "🔍 Similar Restaurant Finder", "🏆 Top Picks"
    ])

    with tab1:
        _preference_recommender(df)

    with tab2:
        _similar_finder(df)

    with tab3:
        _top_picks(df)


# ─── Preference-Based ─────────────────────────────────────────────────────────

def _preference_recommender(df: pd.DataFrame):
    st.markdown("### 🎯 Tell Us What You're Looking For")
    st.markdown("Filter restaurants by your preferences and get ranked results.")

    c1, c2 = st.columns(2)

    with c1:
        locations = ["All"] + get_unique_sorted(df, "location")
        location = st.selectbox("📍 Location", locations, key="pref_loc")

        cuisine_list = get_cuisine_list(df)
        cuisines = st.multiselect("🍴 Cuisines (pick multiple)", cuisine_list, key="pref_cui")

        max_cost = st.slider(
            "💰 Max Budget (₹ for two)",
            min_value=100, max_value=6000, value=1500, step=100, key="pref_cost"
        )

    with c2:
        min_rating = st.slider(
            "⭐ Minimum Rating", 1.0, 5.0, 3.5, step=0.1, key="pref_rat"
        )

        online_order = st.radio(
            "📱 Online Order", ["Any", "Yes", "No"], horizontal=True, key="pref_oo"
        )
        book_table = st.radio(
            "📅 Table Booking", ["Any", "Yes", "No"], horizontal=True, key="pref_bt"
        )

        sort_options = {
            "Composite Score": "composite_score",
            "Rating": "rate",
            "Votes": "votes",
            "Cost (Low→High)": "approx_cost",
        }
        sort_label = st.selectbox("Sort by", list(sort_options.keys()), key="pref_sort")

    top_n = st.slider("Number of results", 5, 30, 10, key="pref_topn")

    if st.button("🔍 Find Restaurants", type="primary", use_container_width=True):
        oo_val = None if online_order == "Any" else (online_order == "Yes")
        bt_val = None if book_table == "Any" else (book_table == "Yes")

        with st.spinner("Finding restaurants..."):
            results = recommend_by_preferences(
                df,
                cuisines=cuisines if cuisines else None,
                location=location,
                max_cost=max_cost,
                min_rating=min_rating,
                online_order=oo_val,
                book_table=bt_val,
                top_n=top_n,
                sort_by=sort_options[sort_label],
            )

        if results.empty:
            st.warning("No restaurants found matching these criteria. Try relaxing your filters.")
        else:
            st.success(f"Found **{len(results)}** restaurants")
            _render_results_table(results)


# ─── Similar Finder ───────────────────────────────────────────────────────────

def _similar_finder(df: pd.DataFrame):
    st.markdown("### 🔍 Find Restaurants Similar To...")

    all_names = sorted(df["name"].unique().tolist())
    selected = st.selectbox(
        "Select a restaurant", all_names, key="sim_name",
        help="Select a restaurant you like, and we'll find similar ones."
    )

    c1, c2 = st.columns(2)
    with c1:
        top_n = st.slider("Number of similar restaurants", 5, 20, 10, key="sim_topn")
    with c2:
        same_loc = st.checkbox("Same neighbourhood only", key="sim_loc")

    if st.button("Find Similar", type="primary", key="sim_btn", use_container_width=True):
        with st.spinner("Building similarity matrix (first run may take a moment)..."):
            sim_matrix = build_similarity_matrix(df)

        with st.spinner("Finding similar restaurants..."):
            results = find_similar_restaurants(
                df, sim_matrix, selected, top_n=top_n, same_location=same_loc
            )

        if results.empty:
            st.warning(f"Could not find similar restaurants for '{selected}'.")
        else:
            # Show the selected restaurant card
            st.markdown("#### Selected Restaurant")
            sel_row = df[df["name"].str.lower() == selected.lower()]
            if not sel_row.empty:
                _restaurant_card(sel_row.iloc[0])

            st.markdown(f"#### Top {len(results)} Similar Restaurants")
            st.plotly_chart(similarity_bar(results), use_container_width=True)
            _render_results_table(results)


# ─── Top Picks ────────────────────────────────────────────────────────────────

def _top_picks(df: pd.DataFrame):
    st.markdown("### 🏆 Top Restaurants")

    c1, c2, c3 = st.columns(3)
    with c1:
        locations = ["All"] + get_unique_sorted(df, "location")
        location = st.selectbox("📍 Location", locations, key="top_loc")
    with c2:
        cuisine_list = ["Any"] + get_cuisine_list(df)
        cuisine = st.selectbox("🍴 Cuisine", cuisine_list, key="top_cui")
    with c3:
        metric_map = {
            "Composite Score": "composite_score",
            "Rating": "rate",
            "Votes": "votes",
        }
        metric_label = st.selectbox("Rank by", list(metric_map.keys()), key="top_metric")

    min_votes = st.slider("Min votes threshold", 0, 500, 50, key="top_votes")
    top_n = st.slider("Show top N", 5, 30, 10, key="top_n")

    with st.spinner("Fetching top restaurants..."):
        results = get_top_restaurants(
            df,
            metric=metric_map[metric_label],
            location=location if location != "All" else None,
            cuisine=cuisine if cuisine != "Any" else None,
            top_n=top_n,
            min_votes=min_votes,
        )

    if results.empty:
        st.info("No restaurants match these criteria.")
    else:
        st.success(f"Showing top **{len(results)}** restaurants")
        _render_results_table(results)


# ─── Shared Renderers ─────────────────────────────────────────────────────────

def _render_results_table(results: pd.DataFrame):
    display_cols = [c for c in [
        "name", "location", "cuisines", "rate", "votes",
        "approx_cost", "online_order", "book_table",
        "similarity_score", "composite_score", "rating_band", "cost_tier",
    ] if c in results.columns]

    styled = results[display_cols].copy()
    if "rate" in styled.columns:
        styled["rate"] = styled["rate"].apply(lambda x: f"⭐ {x:.1f}" if pd.notna(x) else "—")
    if "approx_cost" in styled.columns:
        styled["approx_cost"] = styled["approx_cost"].apply(
            lambda x: f"₹{int(x):,}" if pd.notna(x) else "—"
        )
    if "online_order" in styled.columns:
        styled["online_order"] = styled["online_order"].map({True: "✅", False: "❌"})
    if "book_table" in styled.columns:
        styled["book_table"] = styled["book_table"].map({True: "✅", False: "❌"})

    st.dataframe(styled, use_container_width=True, hide_index=True)


def _restaurant_card(row):
    st.markdown(
        f"""
        <div style="
            background: rgba(226,55,68,0.1);
            border: 1px solid rgba(226,55,68,0.35);
            border-radius: 12px;
            padding: 16px 20px;
            margin-bottom: 16px;
        ">
            <h4 style="margin:0; color:#E23744;">{row.get('name', '—')}</h4>
            <p style="margin:4px 0; color:#aaa; font-size:13px;">
                📍 {row.get('location', '—')} &nbsp;|&nbsp;
                🍴 {row.get('cuisines', '—')[:60]}...
            </p>
            <p style="margin:4px 0; font-size:14px;">
                ⭐ <b>{row.get('rate', '—')}</b> &nbsp;|&nbsp;
                💰 ₹{int(row.get('approx_cost', 0)):,} for two &nbsp;|&nbsp;
                🗳️ {int(row.get('votes', 0)):,} votes
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
