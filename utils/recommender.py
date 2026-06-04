"""
Recommendation Engine
- Content-based filtering using TF-IDF + Cosine Similarity
- Similar restaurant finder
- Multi-filter preference-based recommendations
"""

import pandas as pd
import numpy as np
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import MinMaxScaler


# ─── Feature Matrix Builder ───────────────────────────────────────────────────

def _build_feature_text(df: pd.DataFrame) -> pd.Series:
    """
    Combine text features into a single weighted string per restaurant.
    Cuisines are repeated 3× for higher weight.
    """
    def row_to_text(row):
        parts = []

        # Cuisines (high weight)
        cuisines = str(row.get("cuisines", "")).strip()
        if cuisines and cuisines != "nan":
            parts.extend([cuisines] * 3)

        # Rest type
        rest_type = str(row.get("rest_type", "")).strip()
        if rest_type and rest_type != "nan":
            parts.append(rest_type.replace(",", " "))

        # Location
        location = str(row.get("location", "")).strip()
        if location and location != "nan":
            parts.append(location)

        # Listed type
        listed_type = str(row.get("listed_in_type", "")).strip()
        if listed_type and listed_type != "nan":
            parts.append(listed_type)

        return " ".join(parts).lower()

    return df.apply(row_to_text, axis=1)


@st.cache_data(show_spinner=False, hash_funcs={"pandas.core.frame.DataFrame": lambda df: df.shape})
def build_similarity_matrix(df: pd.DataFrame):
    """Build TF-IDF cosine similarity matrix (cached)."""
    feature_text = _build_feature_text(df)
    tfidf = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2),
        max_features=5000,
        min_df=2,
    )
    tfidf_matrix = tfidf.fit_transform(feature_text)
    sim_matrix = cosine_similarity(tfidf_matrix, tfidf_matrix)
    return sim_matrix


# ─── Similar Restaurant Finder ────────────────────────────────────────────────

def find_similar_restaurants(
    df: pd.DataFrame,
    sim_matrix: np.ndarray,
    restaurant_name: str,
    top_n: int = 10,
    same_location: bool = False,
) -> pd.DataFrame:
    """
    Given a restaurant name, return top_n most similar restaurants.
    If multiple entries share the name, use the one with the highest votes.
    """
    # Find the best matching index
    mask = df["name"].str.lower() == restaurant_name.lower()
    if not mask.any():
        # Fuzzy fallback: partial match
        mask = df["name"].str.lower().str.contains(restaurant_name.lower(), na=False)

    if not mask.any():
        return pd.DataFrame()

    # Pick highest-votes entry
    candidates = df[mask]
    if "votes" in candidates.columns:
        idx = candidates["votes"].idxmax()
    else:
        idx = candidates.index[0]

    # Get similarity scores
    positional_idx = df.index.get_loc(idx)
    scores = list(enumerate(sim_matrix[positional_idx]))
    scores = sorted(scores, key=lambda x: x[1], reverse=True)

    # Exclude the restaurant itself
    scores = [(i, s) for i, s in scores if i != positional_idx]

    # Optional: same location filter
    if same_location and "location" in df.columns:
        target_location = df.iloc[positional_idx]["location"]
        scores = [
            (i, s) for i, s in scores
            if df.iloc[i]["location"] == target_location
        ]

    top_indices = [i for i, _ in scores[:top_n]]
    top_scores = [s for _, s in scores[:top_n]]

    result = df.iloc[top_indices].copy()
    result["similarity_score"] = [round(s * 100, 1) for s in top_scores]
    return result.reset_index(drop=True)


# ─── Preference-Based Recommender ─────────────────────────────────────────────

def recommend_by_preferences(
    df: pd.DataFrame,
    cuisines: list = None,
    location: str = None,
    max_cost: float = None,
    min_rating: float = None,
    online_order: bool = None,
    book_table: bool = None,
    rest_type: str = None,
    top_n: int = 15,
    sort_by: str = "composite_score",
) -> pd.DataFrame:
    """
    Filter + rank restaurants by user preferences.
    Returns top_n results sorted by sort_by column.
    """
    result = df.copy()

    # Cuisine filter
    if cuisines:
        cuisine_pattern = "|".join([re.escape(c) for c in cuisines])
        result = result[
            result["cuisines"].str.contains(cuisine_pattern, case=False, na=False)
        ]

    # Location filter
    if location and location != "All":
        result = result[result["location"].str.lower() == location.lower()]

    # Cost filter
    if max_cost and "approx_cost" in result.columns:
        result = result[result["approx_cost"] <= max_cost]

    # Rating filter
    if min_rating and "rate" in result.columns:
        result = result[result["rate"] >= min_rating]

    # Online order filter
    if online_order is not None and "online_order" in result.columns:
        result = result[result["online_order"] == online_order]

    # Book table filter
    if book_table is not None and "book_table" in result.columns:
        result = result[result["book_table"] == book_table]

    # Restaurant type filter
    if rest_type and "rest_type" in result.columns:
        result = result[
            result["rest_type"].str.contains(rest_type, case=False, na=False)
        ]

    # Sort
    if sort_by in result.columns:
        result = result.sort_values(sort_by, ascending=False)

    return result.head(top_n).reset_index(drop=True)


# ─── Top Performers ───────────────────────────────────────────────────────────

def get_top_restaurants(
    df: pd.DataFrame,
    metric: str = "composite_score",
    location: str = None,
    cuisine: str = None,
    top_n: int = 10,
    min_votes: int = 50,
) -> pd.DataFrame:
    """Get top restaurants by a metric with optional filters."""
    result = df.copy()

    if "votes" in result.columns:
        result = result[result["votes"] >= min_votes]

    if location and location != "All" and "location" in result.columns:
        result = result[result["location"].str.lower() == location.lower()]

    if cuisine and "cuisines" in result.columns:
        result = result[
            result["cuisines"].str.contains(cuisine, case=False, na=False)
        ]

    if metric in result.columns:
        result = result.sort_values(metric, ascending=False)

    return result.head(top_n).reset_index(drop=True)


# ─── Location-based Insights ──────────────────────────────────────────────────

def get_location_insights(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate metrics by location."""
    if "location" not in df.columns:
        return pd.DataFrame()

    agg = (
        df.groupby("location")
        .agg(
            restaurant_count=("name", "count"),
            avg_rating=("rate", "mean"),
            avg_cost=("approx_cost", "mean"),
            total_votes=("votes", "sum"),
            online_order_pct=("online_order", lambda x: round(x.mean() * 100, 1)),
        )
        .reset_index()
    )
    agg["avg_rating"] = agg["avg_rating"].round(2)
    agg["avg_cost"] = agg["avg_cost"].round(0)
    agg = agg.sort_values("restaurant_count", ascending=False)
    return agg


def get_cuisine_insights(df: pd.DataFrame) -> pd.DataFrame:
    """Explode cuisines and aggregate."""
    if "cuisines" not in df.columns:
        return pd.DataFrame()

    exploded = df.copy()
    exploded["cuisine"] = exploded["cuisines"].str.split(",")
    exploded = exploded.explode("cuisine")
    exploded["cuisine"] = exploded["cuisine"].str.strip()

    agg = (
        exploded.groupby("cuisine")
        .agg(
            count=("name", "count"),
            avg_rating=("rate", "mean"),
            avg_cost=("approx_cost", "mean"),
        )
        .reset_index()
    )
    agg["avg_rating"] = agg["avg_rating"].round(2)
    agg["avg_cost"] = agg["avg_cost"].round(0)
    agg = agg[agg["count"] >= 10]
    agg = agg.sort_values("count", ascending=False)
    return agg


import re
