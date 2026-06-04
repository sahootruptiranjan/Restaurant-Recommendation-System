"""
Sentiment Analysis on reviews_list column.
Uses TextBlob for polarity scoring + rule-based keyword extraction.
"""

import re
import ast
import pandas as pd
import numpy as np
import streamlit as st
from textblob import TextBlob
from collections import Counter


# ─── Review Extraction ────────────────────────────────────────────────────────

def extract_review_texts(reviews_list) -> list[str]:
    """
    reviews_list is stored as a list of tuples: [('Rated N', 'review text'), ...]
    Extract just the text portion.
    """
    texts = []
    if not isinstance(reviews_list, list):
        return texts

    for item in reviews_list:
        if isinstance(item, (list, tuple)) and len(item) >= 2:
            text = str(item[1]).strip()
            # Remove "RATED\n" prefix if present
            text = re.sub(r"^RATED\s*\n?", "", text, flags=re.IGNORECASE).strip()
            if text and text.lower() not in ("nan", ""):
                texts.append(text)
        elif isinstance(item, str):
            text = item.strip()
            if text:
                texts.append(text)

    return texts


# ─── Single Text Analysis ─────────────────────────────────────────────────────

def analyze_sentiment(text: str) -> dict:
    """Analyse a single review text. Returns polarity, subjectivity, label."""
    if not text or len(text.strip()) < 3:
        return {"polarity": 0.0, "subjectivity": 0.0, "label": "Neutral"}

    blob = TextBlob(text)
    polarity = blob.sentiment.polarity        # -1 to 1
    subjectivity = blob.sentiment.subjectivity  # 0 to 1

    if polarity > 0.1:
        label = "Positive"
    elif polarity < -0.1:
        label = "Negative"
    else:
        label = "Neutral"

    return {
        "polarity": round(polarity, 4),
        "subjectivity": round(subjectivity, 4),
        "label": label,
    }


# ─── Restaurant-Level Sentiment ───────────────────────────────────────────────

@st.cache_data(show_spinner=False, hash_funcs={"pandas.core.frame.DataFrame": lambda df: df.shape})
def compute_restaurant_sentiment(df: pd.DataFrame) -> pd.DataFrame:
    """
    For each restaurant, compute average sentiment across its reviews.
    Returns df with sentiment columns appended.
    """
    if "reviews_list" not in df.columns:
        return df

    records = []
    for _, row in df.iterrows():
        texts = extract_review_texts(row["reviews_list"])
        if not texts:
            records.append({
                "avg_polarity": np.nan,
                "avg_subjectivity": np.nan,
                "sentiment_label": "No Reviews",
                "positive_reviews": 0,
                "negative_reviews": 0,
                "neutral_reviews": 0,
            })
            continue

        sentiments = [analyze_sentiment(t) for t in texts]
        polarities = [s["polarity"] for s in sentiments]
        subjectivities = [s["subjectivity"] for s in sentiments]
        labels = [s["label"] for s in sentiments]

        avg_pol = round(np.mean(polarities), 4)
        records.append({
            "avg_polarity": avg_pol,
            "avg_subjectivity": round(np.mean(subjectivities), 4),
            "sentiment_label": "Positive" if avg_pol > 0.1 else ("Negative" if avg_pol < -0.1 else "Neutral"),
            "positive_reviews": labels.count("Positive"),
            "negative_reviews": labels.count("Negative"),
            "neutral_reviews": labels.count("Neutral"),
        })

    sentiment_df = pd.DataFrame(records, index=df.index)
    return pd.concat([df, sentiment_df], axis=1)


# ─── Keyword Extraction ───────────────────────────────────────────────────────

STOP_WORDS = {
    "the", "a", "an", "is", "it", "was", "i", "we", "they", "and", "or",
    "but", "so", "for", "in", "on", "at", "to", "of", "with", "this",
    "that", "are", "be", "been", "have", "had", "not", "very", "my",
    "me", "you", "your", "our", "its", "from", "by", "as", "if", "no",
    "yes", "go", "get", "got", "also", "just", "like", "good", "great",
    "really", "place", "food", "restaurant", "nice", "pretty", "quite",
    "would", "did", "do", "does", "will", "much", "more", "too",
}

POSITIVE_KEYWORDS = {
    "delicious", "amazing", "excellent", "fantastic", "awesome", "loved",
    "fresh", "tasty", "yummy", "flavourful", "flavorful", "best", "superb",
    "wonderful", "perfect", "outstanding", "brilliant", "recommended",
    "must try", "must-try", "value", "worth", "friendly", "cozy", "hygiene",
    "clean", "quick", "fast", "prompt", "attentive", "authentic",
}

NEGATIVE_KEYWORDS = {
    "bad", "worst", "terrible", "horrible", "disgusting", "awful",
    "disappointing", "overpriced", "slow", "rude", "cold", "stale",
    "unhygienic", "dirty", "mediocre", "bland", "undercooked", "overcooked",
    "average", "waste", "never again", "pathetic", "poor",
}


def extract_keywords(texts: list[str], top_n: int = 30) -> dict:
    """
    Extract top positive and negative keywords from a list of review texts.
    Returns dict with 'positive' and 'negative' keyword counts.
    """
    all_words = []
    pos_words = []
    neg_words = []

    for text in texts:
        clean = re.sub(r"[^\w\s]", " ", text.lower())
        words = [w for w in clean.split() if len(w) > 3 and w not in STOP_WORDS]
        all_words.extend(words)

        # Check for sentiment keywords
        for w in POSITIVE_KEYWORDS:
            if w in text.lower():
                pos_words.append(w)
        for w in NEGATIVE_KEYWORDS:
            if w in text.lower():
                neg_words.append(w)

    return {
        "top_words": Counter(all_words).most_common(top_n),
        "positive": Counter(pos_words).most_common(15),
        "negative": Counter(neg_words).most_common(15),
    }


def get_restaurant_reviews_analysis(row) -> dict:
    """Full review analysis for a single restaurant row."""
    texts = extract_review_texts(row.get("reviews_list", []))
    if not texts:
        return {"error": "No reviews available for this restaurant."}

    sentiments = [analyze_sentiment(t) for t in texts]
    keywords = extract_keywords(texts)

    return {
        "total_reviews": len(texts),
        "sentiments": sentiments,
        "texts": texts,
        "keywords": keywords,
        "avg_polarity": round(np.mean([s["polarity"] for s in sentiments]), 4),
        "avg_subjectivity": round(np.mean([s["subjectivity"] for s in sentiments]), 4),
        "label_counts": Counter([s["label"] for s in sentiments]),
    }
