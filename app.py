"""
Zomato Bangalore Restaurant Intelligence Dashboard
Main entry point — handles layout, navigation, data loading.
"""

import streamlit as st
import os
import sys

# ── Path setup ────────────────────────────────────────────────────────────────
sys.path.insert(0, os.path.dirname(__file__))

from utils.data_loader import load_data

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Zomato BLR · Restaurant Intelligence",
    page_icon="🍽️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Global CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@300;400;500;600;700&family=Syne:wght@700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

/* Background */
.stApp {
    background: linear-gradient(135deg, #0d0d1a 0%, #1a0a0f 50%, #0d1a1a 100%);
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: rgba(13, 13, 26, 0.95);
    border-right: 1px solid rgba(226, 55, 68, 0.2);
}

/* Header strip */
.zomato-header {
    background: linear-gradient(90deg, #E23744 0%, #c0392b 100%);
    padding: 18px 28px;
    border-radius: 12px;
    margin-bottom: 24px;
    display: flex;
    align-items: center;
    gap: 16px;
}
.zomato-header h1 {
    font-family: 'Syne', sans-serif;
    font-size: 28px;
    font-weight: 800;
    color: white;
    margin: 0;
    letter-spacing: -0.5px;
}
.zomato-header p {
    color: rgba(255,255,255,0.8);
    font-size: 13px;
    margin: 0;
}

/* Metric cards */
[data-testid="stMetric"] {
    background: rgba(226,55,68,0.08);
    border: 1px solid rgba(226,55,68,0.2);
    border-radius: 10px;
    padding: 12px 16px;
}
[data-testid="stMetricLabel"] { color: #aaa !important; font-size: 12px !important; }
[data-testid="stMetricValue"] { color: #E23744 !important; font-size: 22px !important; font-weight: 700 !important; }

/* Tab styling */
[data-testid="stTab"] {
    background: transparent;
    border-bottom: 2px solid transparent;
    color: #888;
    font-weight: 500;
}
[data-testid="stTab"][aria-selected="true"] {
    border-bottom: 2px solid #E23744;
    color: #E23744;
}

/* Buttons */
.stButton > button[kind="primary"] {
    background: linear-gradient(90deg, #E23744, #c0392b);
    color: white;
    border: none;
    border-radius: 8px;
    font-weight: 600;
    letter-spacing: 0.3px;
}
.stButton > button[kind="primary"]:hover {
    background: linear-gradient(90deg, #c0392b, #a93226);
    transform: translateY(-1px);
    box-shadow: 0 4px 12px rgba(226,55,68,0.4);
}

/* Slider */
[data-testid="stSlider"] .st-bk { background: #E23744; }

/* Divider */
hr { border-color: rgba(255,255,255,0.08) !important; }

/* DataFrame */
[data-testid="stDataFrame"] { border-radius: 8px; overflow: hidden; }

/* Selectbox */
[data-testid="stSelectbox"] > div > div {
    background: rgba(255,255,255,0.06);
    border: 1px solid rgba(255,255,255,0.1);
    border-radius: 8px;
}
</style>
""", unsafe_allow_html=True)


# ── Sidebar ───────────────────────────────────────────────────────────────────

def render_sidebar(df=None):
    with st.sidebar:
        st.markdown("""
        <div style="text-align:center; padding: 12px 0 20px;">
            <div style="font-family:'Syne',sans-serif; font-size:22px; font-weight:800; color:#E23744;">
                🍽️ Zomato BLR
            </div>
            <div style="color:#666; font-size:12px; margin-top:4px;">Restaurant Intelligence</div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("### Navigation")
        page = st.radio(
            "",
            options=[
                "🔍 EDA & Overview",
                "🤖 Recommender",
                "💬 Sentiment Analysis",
                "📍 Location & Cuisine",
                "⚙️ Feature Engineering",
            ],
            label_visibility="collapsed",
        )

        if df is not None:
            st.divider()
            st.markdown("### Dataset")
            st.markdown(f"**{len(df):,}** restaurants")
            st.markdown(f"**{df['location'].nunique()}** locations")
            if "rate" in df.columns:
                st.markdown(f"**{df['rate'].mean():.2f}** avg rating")
            if "approx_cost" in df.columns:
                st.markdown(f"**₹{int(df['approx_cost'].mean()):,}** avg cost")

        st.divider()
        st.markdown(
            "<div style='color:#555; font-size:11px; text-align:center;'>"
            "Built with Streamlit · Plotly · scikit-learn<br>TextBlob · Zomato Bangalore Dataset"
            "</div>",
            unsafe_allow_html=True,
        )

    return page


# ── Data Upload / Demo ────────────────────────────────────────────────────────

def get_data():
    """Load data from upload or a default path."""
    if "df" in st.session_state:
        return st.session_state["df"]

    # Check if default data file exists
    default_path = os.path.join(os.path.dirname(__file__), "data", "zomato.csv")
    if os.path.exists(default_path):
        with st.spinner("Loading and cleaning dataset..."):
            df = load_data(default_path)
        st.session_state["df"] = df
        return df

    return None


def render_upload():
    """Render the file upload screen."""
    st.markdown("""
    <div class="zomato-header">
        <div>
            <h1>🍽️ Zomato Bangalore Intelligence</h1>
            <p>51,000+ restaurants · Sentiment Analysis · Recommendations · EDA</p>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### 📂 Upload Your Dataset")
    st.markdown(
        "Upload the **Zomato Bangalore Restaurant Data** CSV to begin. "
        "You can download it from [Kaggle](https://www.kaggle.com/datasets/himanshupoddar/zomato-bangalore-restaurants)."
    )

    uploaded = st.file_uploader(
        "Drop your zomato.csv here",
        type=["csv"],
        help="Expects columns: name, online_order, book_table, rate, votes, location, "
             "rest_type, cuisines, approx_cost(for two people), reviews_list, listed_in(type), listed_in(city)"
    )

    if uploaded:
        save_path = os.path.join(os.path.dirname(__file__), "data", "zomato.csv")
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        with open(save_path, "wb") as f:
            f.write(uploaded.getbuffer())
        st.success("✅ File uploaded! Loading dataset...")
        st.rerun()

    # Instructions
    with st.expander("ℹ️ What does this app do?"):
        st.markdown("""
        **Zomato Bangalore Restaurant Intelligence** is a full analysis & recommendation system:

        | Page | Description |
        |------|-------------|
        | 🔍 EDA & Overview | Distribution charts, location heatmaps, correlation analysis |
        | 🤖 Recommender | Preference-based filtering + content-based similarity engine |
        | 💬 Sentiment Analysis | TextBlob NLP on customer reviews, polarity & keyword extraction |
        | 📍 Location & Cuisine | Area explorer, cuisine rankings, regional benchmarks |
        | ⚙️ Feature Engineering | Composite scores, statistical tests, engineered feature analysis |

        **Data cleaning performed:**
        - Dropped: url, phone, menu_item
        - Parsed: rate (4.1/5 → 4.1), cost (₹1,200 → 1200), reviews (string → list)
        - Engineered: rating_band, cost_tier, composite_score, popularity_score, cuisine_count
        """)


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    df = get_data()

    page = render_sidebar(df)

    if df is None:
        render_upload()
        return

    # Header
    st.markdown("""
    <div class="zomato-header">
        <div>
            <h1>🍽️ Zomato Bangalore Intelligence</h1>
            <p>51,000+ restaurants · Sentiment Analysis · Recommendations · EDA</p>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Route to pages
    from pages import page_eda, page_recommender, page_sentiment, page_location, page_features

    if page == "🔍 EDA & Overview":
        page_eda.render(df)
    elif page == "🤖 Recommender":
        page_recommender.render(df)
    elif page == "💬 Sentiment Analysis":
        page_sentiment.render(df)
    elif page == "📍 Location & Cuisine":
        page_location.render(df)
    elif page == "⚙️ Feature Engineering":
        page_features.render(df)


if __name__ == "__main__":
    main()
