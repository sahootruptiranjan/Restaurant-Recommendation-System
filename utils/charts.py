"""
Centralised Plotly chart factory for the Zomato dashboard.
All charts use a consistent dark theme palette.
"""

import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots


# ─── Theme ────────────────────────────────────────────────────────────────────

PALETTE = {
    "primary": "#E23744",      # Zomato red
    "secondary": "#FF6B6B",
    "accent": "#FFA07A",
    "success": "#2ECC71",
    "warning": "#F39C12",
    "info": "#3498DB",
    "bg": "#1a1a2e",
    "card": "#16213e",
    "text": "#EAEAEA",
    "muted": "#888",
}

SEQ_COLORS = px.colors.sequential.Reds_r
DIV_COLORS = px.colors.diverging.RdYlGn
QUAL_COLORS = [
    "#E23744", "#FF6B6B", "#FFA07A", "#3498DB",
    "#2ECC71", "#9B59B6", "#F39C12", "#1ABC9C",
    "#E74C3C", "#34495E",
]

LAYOUT_DEFAULTS = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(family="DM Sans, sans-serif", color=PALETTE["text"], size=13),
    margin=dict(l=40, r=40, t=50, b=40),
    legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(size=12)),
    coloraxis_colorbar=dict(tickfont=dict(color=PALETTE["text"])),
)


def _apply_defaults(fig) -> go.Figure:
    fig.update_layout(**LAYOUT_DEFAULTS)
    fig.update_xaxes(
        gridcolor="rgba(255,255,255,0.07)",
        zeroline=False,
        tickfont=dict(color=PALETTE["muted"]),
    )
    fig.update_yaxes(
        gridcolor="rgba(255,255,255,0.07)",
        zeroline=False,
        tickfont=dict(color=PALETTE["muted"]),
    )
    return fig


# ─── Distribution Charts ──────────────────────────────────────────────────────

def rating_distribution(df: pd.DataFrame) -> go.Figure:
    if "rate" not in df.columns:
        return go.Figure()
    data = df["rate"].dropna()
    fig = go.Figure()
    fig.add_trace(go.Histogram(
        x=data,
        nbinsx=30,
        marker_color=PALETTE["primary"],
        opacity=0.85,
        name="Rating",
    ))
    fig.add_vline(
        x=data.mean(), line_dash="dash",
        line_color=PALETTE["accent"],
        annotation_text=f"Mean: {data.mean():.2f}",
        annotation_font_color=PALETTE["accent"],
    )
    fig.update_layout(
        title="Rating Distribution",
        xaxis_title="Rating (out of 5)",
        yaxis_title="Count",
        **LAYOUT_DEFAULTS,
    )
    return _apply_defaults(fig)


def cost_distribution(df: pd.DataFrame) -> go.Figure:
    if "approx_cost" not in df.columns:
        return go.Figure()
    data = df["approx_cost"].dropna()
    data = data[data <= data.quantile(0.99)]   # clip extreme outliers
    fig = go.Figure()
    fig.add_trace(go.Histogram(
        x=data,
        nbinsx=40,
        marker_color=PALETTE["info"],
        opacity=0.85,
        name="Cost",
    ))
    fig.update_layout(
        title="Cost for Two (₹) Distribution",
        xaxis_title="Cost (₹)",
        yaxis_title="Count",
        **LAYOUT_DEFAULTS,
    )
    return _apply_defaults(fig)


def votes_distribution(df: pd.DataFrame) -> go.Figure:
    if "votes" not in df.columns:
        return go.Figure()
    data = np.log1p(df["votes"].dropna())
    fig = go.Figure()
    fig.add_trace(go.Histogram(
        x=data,
        nbinsx=40,
        marker_color=PALETTE["success"],
        opacity=0.85,
        name="log(Votes+1)",
    ))
    fig.update_layout(
        title="Vote Distribution (log scale)",
        xaxis_title="log(Votes + 1)",
        yaxis_title="Count",
        **LAYOUT_DEFAULTS,
    )
    return _apply_defaults(fig)


# ─── Bar Charts ───────────────────────────────────────────────────────────────

def top_locations_bar(df: pd.DataFrame, top_n: int = 15) -> go.Figure:
    if "location" not in df.columns:
        return go.Figure()
    counts = df["location"].value_counts().head(top_n)
    fig = go.Figure(go.Bar(
        x=counts.values,
        y=counts.index,
        orientation="h",
        marker=dict(
            color=counts.values,
            colorscale="Reds",
            showscale=False,
        ),
    ))
    fig.update_layout(
        title=f"Top {top_n} Locations by Restaurant Count",
        xaxis_title="Restaurant Count",
        yaxis=dict(autorange="reversed"),
        **LAYOUT_DEFAULTS,
    )
    return _apply_defaults(fig)


def top_cuisines_bar(df: pd.DataFrame, top_n: int = 20) -> go.Figure:
    if "cuisines" not in df.columns:
        return go.Figure()
    exploded = (
        df["cuisines"].dropna().str.split(",").explode().str.strip()
    )
    counts = exploded.value_counts().head(top_n)
    fig = go.Figure(go.Bar(
        x=counts.values,
        y=counts.index,
        orientation="h",
        marker=dict(color=PALETTE["primary"], opacity=0.85),
    ))
    fig.update_layout(
        title=f"Top {top_n} Cuisines",
        xaxis_title="Count",
        yaxis=dict(autorange="reversed"),
        **LAYOUT_DEFAULTS,
    )
    return _apply_defaults(fig)


def rest_type_bar(df: pd.DataFrame, top_n: int = 12) -> go.Figure:
    if "rest_type" not in df.columns:
        return go.Figure()
    exploded = (
        df["rest_type"].dropna().str.split(",").explode().str.strip()
    )
    counts = exploded.value_counts().head(top_n)
    colors = QUAL_COLORS[:len(counts)]
    fig = go.Figure(go.Bar(
        x=counts.index,
        y=counts.values,
        marker_color=colors,
        opacity=0.88,
    ))
    fig.update_layout(
        title=f"Top {top_n} Restaurant Types",
        xaxis_title="Type",
        yaxis_title="Count",
        **LAYOUT_DEFAULTS,
    )
    return _apply_defaults(fig)


def avg_rating_by_location(df: pd.DataFrame, top_n: int = 15) -> go.Figure:
    if "location" not in df.columns or "rate" not in df.columns:
        return go.Figure()
    loc_rating = (
        df.groupby("location")["rate"]
        .agg(["mean", "count"])
        .query("count >= 20")
        .sort_values("mean", ascending=False)
        .head(top_n)
        .reset_index()
    )
    fig = go.Figure(go.Bar(
        x=loc_rating["location"],
        y=loc_rating["mean"].round(2),
        marker=dict(
            color=loc_rating["mean"],
            colorscale="RdYlGn",
            cmin=3.0,
            cmax=4.5,
            showscale=True,
            colorbar=dict(title="Rating"),
        ),
    ))
    fig.update_layout(
        title=f"Average Rating by Location (min 20 restaurants)",
        xaxis_title="Location",
        yaxis_title="Avg Rating",
        **LAYOUT_DEFAULTS,
    )
    return _apply_defaults(fig)


def cost_vs_rating_scatter(df: pd.DataFrame) -> go.Figure:
    if "approx_cost" not in df.columns or "rate" not in df.columns:
        return go.Figure()
    plot_df = df.dropna(subset=["approx_cost", "rate"]).copy()
    plot_df = plot_df[plot_df["approx_cost"] <= plot_df["approx_cost"].quantile(0.98)]
    fig = go.Figure(go.Scattergl(
        x=plot_df["approx_cost"],
        y=plot_df["rate"],
        mode="markers",
        marker=dict(
            size=5,
            color=plot_df["votes"] if "votes" in plot_df.columns else PALETTE["primary"],
            colorscale="Reds",
            opacity=0.5,
            showscale=True,
            colorbar=dict(title="Votes"),
        ),
        text=plot_df["name"],
        hovertemplate="<b>%{text}</b><br>Cost: ₹%{x}<br>Rating: %{y}<extra></extra>",
    ))
    fig.update_layout(
        title="Cost vs Rating (bubble size = votes)",
        xaxis_title="Approx Cost for Two (₹)",
        yaxis_title="Rating",
        **LAYOUT_DEFAULTS,
    )
    return _apply_defaults(fig)


# ─── Pie / Donut Charts ───────────────────────────────────────────────────────

def online_order_pie(df: pd.DataFrame) -> go.Figure:
    if "online_order" not in df.columns:
        return go.Figure()
    counts = df["online_order"].value_counts()
    labels = ["Accepts Online Order" if v else "No Online Order" for v in counts.index]
    fig = go.Figure(go.Pie(
        labels=labels,
        values=counts.values,
        hole=0.5,
        marker_colors=[PALETTE["success"], PALETTE["primary"]],
    ))
    fig.update_layout(title="Online Order Availability", **LAYOUT_DEFAULTS)
    return _apply_defaults(fig)


def book_table_pie(df: pd.DataFrame) -> go.Figure:
    if "book_table" not in df.columns:
        return go.Figure()
    counts = df["book_table"].value_counts()
    labels = ["Table Booking" if v else "No Booking" for v in counts.index]
    fig = go.Figure(go.Pie(
        labels=labels,
        values=counts.values,
        hole=0.5,
        marker_colors=[PALETTE["info"], PALETTE["accent"]],
    ))
    fig.update_layout(title="Table Booking Availability", **LAYOUT_DEFAULTS)
    return _apply_defaults(fig)


def rating_band_donut(df: pd.DataFrame) -> go.Figure:
    if "rating_band" not in df.columns:
        return go.Figure()
    counts = df["rating_band"].value_counts()
    colors = ["#e74c3c", "#e67e22", "#f1c40f", "#2ecc71", "#27ae60"]
    fig = go.Figure(go.Pie(
        labels=counts.index.astype(str),
        values=counts.values,
        hole=0.55,
        marker_colors=colors,
    ))
    fig.update_layout(title="Rating Band Distribution", **LAYOUT_DEFAULTS)
    return _apply_defaults(fig)


def cost_tier_bar(df: pd.DataFrame) -> go.Figure:
    if "cost_tier" not in df.columns:
        return go.Figure()
    order = ["Budget", "Affordable", "Moderate", "Premium", "Luxury"]
    counts = df["cost_tier"].value_counts().reindex(order).dropna()
    colors = ["#3498DB", "#2ECC71", "#F39C12", "#E23744", "#9B59B6"]
    fig = go.Figure(go.Bar(
        x=counts.index.astype(str),
        y=counts.values,
        marker_color=colors[: len(counts)],
        opacity=0.85,
    ))
    fig.update_layout(
        title="Restaurant Count by Cost Tier",
        xaxis_title="Cost Tier",
        yaxis_title="Count",
        **LAYOUT_DEFAULTS,
    )
    return _apply_defaults(fig)


# ─── Heatmaps & Correlation ───────────────────────────────────────────────────

def correlation_heatmap(df: pd.DataFrame) -> go.Figure:
    num_cols = ["rate", "votes", "approx_cost", "review_count", "cuisine_count",
                "composite_score", "popularity_score"]
    num_cols = [c for c in num_cols if c in df.columns]
    if len(num_cols) < 2:
        return go.Figure()
    corr = df[num_cols].corr().round(3)
    fig = go.Figure(go.Heatmap(
        z=corr.values,
        x=corr.columns.tolist(),
        y=corr.index.tolist(),
        colorscale="RdBu",
        zmid=0,
        text=corr.values.round(2),
        texttemplate="%{text}",
        textfont=dict(size=11),
    ))
    fig.update_layout(title="Feature Correlation Matrix", **LAYOUT_DEFAULTS)
    return _apply_defaults(fig)


def location_cuisine_heatmap(df: pd.DataFrame, top_loc: int = 12, top_cui: int = 10) -> go.Figure:
    if "location" not in df.columns or "cuisines" not in df.columns:
        return go.Figure()
    top_locations = df["location"].value_counts().head(top_loc).index.tolist()
    exploded = df[df["location"].isin(top_locations)].copy()
    exploded["cuisine"] = exploded["cuisines"].str.split(",")
    exploded = exploded.explode("cuisine")
    exploded["cuisine"] = exploded["cuisine"].str.strip()
    top_cuisines = exploded["cuisine"].value_counts().head(top_cui).index.tolist()
    exploded = exploded[exploded["cuisine"].isin(top_cuisines)]
    pivot = exploded.pivot_table(
        index="cuisine", columns="location", values="name", aggfunc="count", fill_value=0
    )
    fig = go.Figure(go.Heatmap(
        z=pivot.values,
        x=pivot.columns.tolist(),
        y=pivot.index.tolist(),
        colorscale="Reds",
        text=pivot.values,
        texttemplate="%{text}",
    ))
    fig.update_layout(
        title="Cuisine × Location Density",
        xaxis_title="Location",
        yaxis_title="Cuisine",
        **LAYOUT_DEFAULTS,
    )
    return _apply_defaults(fig)


# ─── Sentiment Charts ─────────────────────────────────────────────────────────

def sentiment_gauge(polarity: float) -> go.Figure:
    color = (
        PALETTE["success"] if polarity > 0.1
        else PALETTE["primary"] if polarity < -0.1
        else PALETTE["warning"]
    )
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=round(polarity, 3),
        domain={"x": [0, 1], "y": [0, 1]},
        title={"text": "Sentiment Polarity", "font": {"color": PALETTE["text"]}},
        gauge={
            "axis": {"range": [-1, 1], "tickcolor": PALETTE["muted"]},
            "bar": {"color": color},
            "bgcolor": "rgba(255,255,255,0.05)",
            "steps": [
                {"range": [-1, -0.1], "color": "rgba(226,55,68,0.15)"},
                {"range": [-0.1, 0.1], "color": "rgba(243,156,18,0.15)"},
                {"range": [0.1, 1], "color": "rgba(46,204,113,0.15)"},
            ],
        },
        number={"font": {"color": color}},
    ))
    fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", font=dict(color=PALETTE["text"]))
    return fig


def sentiment_bar(label_counts: dict) -> go.Figure:
    labels = ["Positive", "Neutral", "Negative"]
    colors = [PALETTE["success"], PALETTE["warning"], PALETTE["primary"]]
    values = [label_counts.get(l, 0) for l in labels]
    fig = go.Figure(go.Bar(
        x=labels,
        y=values,
        marker_color=colors,
        opacity=0.87,
    ))
    fig.update_layout(
        title="Review Sentiment Breakdown",
        yaxis_title="Count",
        **LAYOUT_DEFAULTS,
    )
    return _apply_defaults(fig)


def polarity_histogram(polarities: list[float]) -> go.Figure:
    fig = go.Figure(go.Histogram(
        x=polarities,
        nbinsx=25,
        marker_color=PALETTE["info"],
        opacity=0.85,
    ))
    fig.add_vline(x=0, line_dash="dash", line_color=PALETTE["muted"])
    fig.update_layout(
        title="Polarity Distribution Across Reviews",
        xaxis_title="Polarity",
        yaxis_title="Count",
        **LAYOUT_DEFAULTS,
    )
    return _apply_defaults(fig)


# ─── Recommendation Display ───────────────────────────────────────────────────

def similarity_bar(rec_df: pd.DataFrame) -> go.Figure:
    if rec_df.empty or "similarity_score" not in rec_df.columns:
        return go.Figure()
    fig = go.Figure(go.Bar(
        x=rec_df["similarity_score"],
        y=rec_df["name"],
        orientation="h",
        marker=dict(
            color=rec_df["similarity_score"],
            colorscale="Reds",
            showscale=False,
        ),
    ))
    fig.update_layout(
        title="Similarity Score (%)",
        xaxis_title="Similarity %",
        yaxis=dict(autorange="reversed"),
        **LAYOUT_DEFAULTS,
    )
    return _apply_defaults(fig)
