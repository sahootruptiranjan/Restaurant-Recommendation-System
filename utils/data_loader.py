"""
Data Loader & Cleaner for Zomato Bangalore Dataset
Handles all preprocessing, cleaning, and feature engineering.
"""

import pandas as pd
import numpy as np
import re
import ast
import streamlit as st


# ─── Constants ────────────────────────────────────────────────────────────────

DROP_COLS = ["url", "phone", "menu_item"]

COST_MAP = {
    "for one": 1,
    "for 2": 2,
    "for two": 2,
    "for 3": 3,
    "for 4": 4,
}

RATE_PATTERN = re.compile(r"(\d+\.?\d*)\s*/\s*5")
COST_PATTERN = re.compile(r"[\d,]+")


# ─── Core Loading ─────────────────────────────────────────────────────────────

@st.cache_data(show_spinner=False)
def load_data(path: str) -> pd.DataFrame:
    """Load CSV and run full cleaning pipeline."""
    df = pd.read_csv(path)
    df = clean_data(df)
    df = engineer_features(df)
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Run all cleaning steps in sequence."""
    df = df.copy()

    # Drop irrelevant columns
    df.drop(columns=[c for c in DROP_COLS if c in df.columns], inplace=True)

    # Deduplicate
    df.drop_duplicates(inplace=True)

    # Clean each column
    df = _clean_name(df)
    df = _clean_online_order(df)
    df = _clean_book_table(df)
    df = _clean_rate(df)
    df = _clean_votes(df)
    df = _clean_location(df)
    df = _clean_rest_type(df)
    df = _clean_cuisines(df)
    df = _clean_approx_cost(df)
    df = _clean_listed_in(df)
    df = _clean_reviews(df)

    # Drop rows where critical info is missing
    df.dropna(subset=["name", "location", "cuisines"], inplace=True)
    df.reset_index(drop=True, inplace=True)

    return df


# ─── Column Cleaners ──────────────────────────────────────────────────────────

def _clean_name(df):
    df["name"] = df["name"].astype(str).str.strip()
    return df


def _clean_online_order(df):
    if "online_order" in df.columns:
        df["online_order"] = df["online_order"].map({"Yes": True, "No": False})
    return df


def _clean_book_table(df):
    if "book_table" in df.columns:
        df["book_table"] = df["book_table"].map({"Yes": True, "No": False})
    return df


def _clean_rate(df):
    if "rate" not in df.columns:
        return df

    def parse_rate(val):
        if pd.isna(val) or str(val).strip() in ["NEW", "-", "nan", ""]:
            return np.nan
        m = RATE_PATTERN.search(str(val))
        return float(m.group(1)) if m else np.nan

    df["rate"] = df["rate"].apply(parse_rate)
    return df


def _clean_votes(df):
    if "votes" in df.columns:
        df["votes"] = pd.to_numeric(df["votes"], errors="coerce").fillna(0).astype(int)
    return df


def _clean_location(df):
    if "location" in df.columns:
        df["location"] = df["location"].astype(str).str.strip().str.title()
    return df


def _clean_rest_type(df):
    if "rest_type" in df.columns:
        df["rest_type"] = df["rest_type"].astype(str).str.strip()
        df["rest_type"] = df["rest_type"].replace("nan", np.nan)
    return df


def _clean_cuisines(df):
    if "cuisines" not in df.columns:
        return df
    df["cuisines"] = df["cuisines"].astype(str).str.strip()
    df["cuisines"] = df["cuisines"].replace("nan", np.nan)
    return df


def _clean_approx_cost(df):
    col = "approx_cost(for two people)"
    if col not in df.columns:
        return df

    def parse_cost(val):
        if pd.isna(val):
            return np.nan
        m = COST_PATTERN.search(str(val).replace(",", ""))
        return float(m.group()) if m else np.nan

    df["approx_cost"] = df[col].apply(parse_cost)
    df.drop(columns=[col], inplace=True)
    return df


def _clean_listed_in(df):
    for col in ["listed_in(type)", "listed_in(city)"]:
        if col in df.columns:
            clean_name = col.replace("(", "").replace(")", "").replace(" ", "_")
            df[clean_name] = df[col].astype(str).str.strip()
            if clean_name != col:
                df.drop(columns=[col], inplace=True)
    return df


def _clean_reviews(df):
    if "reviews_list" not in df.columns:
        return df

    def parse_reviews(val):
        if pd.isna(val) or str(val).strip() in ["nan", "", "[]"]:
            return []
        try:
            parsed = ast.literal_eval(str(val))
            if isinstance(parsed, list):
                return parsed
        except Exception:
            pass
        return []

    df["reviews_list"] = df["reviews_list"].apply(parse_reviews)
    df["review_count"] = df["reviews_list"].apply(len)
    return df


# ─── Feature Engineering ──────────────────────────────────────────────────────

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Rating bands
    if "rate" in df.columns:
        df["rating_band"] = pd.cut(
            df["rate"],
            bins=[0, 2.5, 3.5, 4.0, 4.5, 5.0],
            labels=["Poor", "Average", "Good", "Very Good", "Excellent"],
            right=True,
        )

    # Cost tier
    if "approx_cost" in df.columns:
        df["cost_tier"] = pd.cut(
            df["approx_cost"],
            bins=[0, 200, 500, 1000, 2000, 99999],
            labels=["Budget", "Affordable", "Moderate", "Premium", "Luxury"],
            right=True,
        )

    # Cuisine count
    if "cuisines" in df.columns:
        df["cuisine_count"] = df["cuisines"].apply(
            lambda x: len(str(x).split(",")) if pd.notna(x) else 0
        )

    # Multi type restaurant
    if "rest_type" in df.columns:
        df["is_multi_type"] = df["rest_type"].apply(
            lambda x: "," in str(x) if pd.notna(x) else False
        )

    # Popularity score (normalised)
    if "votes" in df.columns:
        max_votes = df["votes"].max()
        df["popularity_score"] = (df["votes"] / max_votes * 100).round(2) if max_votes > 0 else 0.0

    # Composite score (rating × log(votes+1))
    if "rate" in df.columns and "votes" in df.columns:
        df["composite_score"] = (
            df["rate"].fillna(0) * np.log1p(df["votes"])
        ).round(4)

    return df


# ─── Helpers ──────────────────────────────────────────────────────────────────

def get_unique_sorted(df: pd.DataFrame, col: str) -> list:
    """Return sorted unique non-null values for a column."""
    if col not in df.columns:
        return []
    return sorted(df[col].dropna().unique().tolist())


def get_cuisine_list(df: pd.DataFrame) -> list:
    """Explode cuisines and return unique sorted list."""
    if "cuisines" not in df.columns:
        return []
    all_cuisines = (
        df["cuisines"]
        .dropna()
        .str.split(",")
        .explode()
        .str.strip()
        .unique()
        .tolist()
    )
    return sorted(all_cuisines)


def get_summary_stats(df: pd.DataFrame) -> dict:
    return {
        "total_restaurants": len(df),
        "locations": df["location"].nunique() if "location" in df.columns else 0,
        "cuisines": get_cuisine_list(df).__len__(),
        "avg_rating": round(df["rate"].mean(), 2) if "rate" in df.columns else None,
        "avg_cost": round(df["approx_cost"].mean(), 0) if "approx_cost" in df.columns else None,
        "online_order_pct": round(
            df["online_order"].mean() * 100, 1
        ) if "online_order" in df.columns else None,
        "book_table_pct": round(
            df["book_table"].mean() * 100, 1
        ) if "book_table" in df.columns else None,
    }
