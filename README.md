# 🍽️ Zomato Bangalore Restaurant Intelligence

A production-grade data analysis & recommendation dashboard for the Zomato Bangalore dataset (51,717 restaurants across 93+ localities).

---

## 📦 Project Structure

```
zomato_project/
├── app.py                      # Main Streamlit entry point
├── requirements.txt
├── data/
│   └── zomato.csv              # Place your dataset here (or upload via UI)
├── utils/
│   ├── data_loader.py          # CSV loading, cleaning, feature engineering
│   ├── recommender.py          # TF-IDF content-based recommender + filters
│   ├── sentiment.py            # TextBlob NLP sentiment analysis
│   └── charts.py               # Plotly chart factory (dark theme)
└── pages/
    ├── page_eda.py             # EDA & Overview
    ├── page_recommender.py     # Recommendation Engine
    ├── page_sentiment.py       # Sentiment Analysis
    ├── page_location.py        # Location & Cuisine Intelligence
    └── page_features.py        # Feature Engineering & Advanced Stats
```

---

## 🚀 Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Get the dataset
Download from Kaggle: https://www.kaggle.com/datasets/himanshupoddar/zomato-bangalore-restaurants

Place `zomato.csv` in the `data/` folder, or upload it via the web UI.

### 3. Run the app
```bash
streamlit run app.py
```

---

## 🧹 Data Cleaning Applied

| Column | Issue | Fix |
|--------|-------|-----|
| `url`, `phone`, `menu_item` | Not analytically useful | Dropped |
| `rate` | Stored as "4.1/5" or "NEW" | Parsed to float, nulled invalid |
| `approx_cost(for two people)` | "1,200" string with commas | Parsed to float, renamed |
| `votes` | Mixed types | Coerced to int |
| `online_order`, `book_table` | Yes/No strings | Boolean |
| `reviews_list` | Stringified Python list | `ast.literal_eval` → actual list |
| `location`, `rest_type`, `cuisines` | Whitespace, casing | Stripped + title-cased |
| Duplicates | ~1,000 duplicate rows | Dropped |

---

## ⚙️ Engineered Features

| Feature | Formula | Description |
|---------|---------|-------------|
| `rating_band` | cut(rate) | Poor / Average / Good / Very Good / Excellent |
| `cost_tier` | cut(approx_cost) | Budget / Affordable / Moderate / Premium / Luxury |
| `cuisine_count` | len(cuisines.split(",")) | Number of cuisines offered |
| `is_multi_type` | "," in rest_type | Whether it's a hybrid restaurant |
| `popularity_score` | votes / max_votes × 100 | Normalised vote share |
| `composite_score` | rate × log(votes + 1) | Quality × trust index |
| `review_count` | len(reviews_list) | Number of stored reviews |

---

## 🤖 Recommendation System

### Content-Based Filtering
- **Features used:** cuisines (3× weight), rest_type, location, listed_in_type
- **Algorithm:** TF-IDF vectorisation → cosine similarity matrix
- **Output:** Top-N most similar restaurants with similarity % score

### Preference-Based Filtering
- Filter by: location, cuisines, max budget, min rating, online order, book table
- Sort by: composite score, rating, votes

---

## 💬 Sentiment Analysis

- **Library:** TextBlob (polarity: −1 to +1, subjectivity: 0 to 1)
- **Review parsing:** Extracts text from `[('Rated N', 'review text'), ...]` tuples
- **Outputs:** Per-restaurant avg polarity, label breakdown, keyword frequency
- **Keyword categories:** Positive signals, negative signals, top frequent words

---

## 📊 Dashboard Pages

| Page | Key Content |
|------|-------------|
| **EDA & Overview** | KPIs, rating/cost/votes distributions, rating bands, cost tiers, availability pies, location bars, cuisine bars, scatter, heatmaps, correlation matrix |
| **Recommender** | Preference filters → ranked table; Similar-restaurant finder with similarity bar chart; Top picks by location/cuisine/metric |
| **Sentiment Analysis** | Per-restaurant: gauge, bar, polarity histogram, review cards, keyword lists; Dataset-wide: label distribution, rating vs polarity scatter, happiest/most-criticised restaurants |
| **Location & Cuisine** | Location metrics table, density bars, rating/cost heatmaps, online order adoption; Cuisine bubble chart, popularity vs quality scatter; Area explorer |
| **Feature Engineering** | Composite score leaderboard, score vs rating comparison, statistical t-tests (online order / book table), cuisine count vs rating, feature distribution histograms |

---

## 🔬 Technical Notes

- All data processing is **cached** with `@st.cache_data` to avoid recomputation
- The similarity matrix is cached separately (it's an O(n²) operation)
- Sentiment computation on the full dataset is triggered manually (button) due to compute time
- All charts use a consistent dark theme via `LAYOUT_DEFAULTS` in `charts.py`
- The app is fully modular — each page is an independent `render(df)` function
=======
# Restaurant-Recommendation-System