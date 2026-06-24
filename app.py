"""
app.py — Streamlit Dashboard (Hybrid: News + Twitter/X)
=========================================================
Interactive dashboard for monitoring UNAIR alumni media presence
across Google News AND Twitter/X.

Sections
--------
  1. Key Metrics          — total items, unique alumni, dominant sentiment
  2. Data Source Split     — pie chart: News vs X/Twitter
  3. Alumni Leaderboard   — top-5 most mentioned alumni (bar chart)
  4. Sentiment Distribution — Plotly donut chart
  5. Raw Data Table       — full DataFrame with expandable rows

Run
---
  streamlit run app.py
"""

from __future__ import annotations

import logging
from collections import Counter
from itertools import chain

import pandas as pd
import plotly.express as px
import streamlit as st

# Local modules
from scraper import fetch_hybrid_data
from nlp_processor import process_dataframe

# ---------------------------------------------------------------------------
# Logger
# ---------------------------------------------------------------------------
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Page configuration — MUST be the first Streamlit call
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Monitor Keberdampakan Alumni UNAIR",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ===========================================================================
# Custom CSS — premium dark look with accent colours
# ===========================================================================
st.markdown(
    """
    <style>
    /* ---------- Global typography ---------- */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    /* ---------- Metric cards ---------- */
    div[data-testid="stMetric"] {
        background: linear-gradient(135deg, #1e293b 0%, #0f172a 100%);
        border: 1px solid rgba(99, 102, 241, .25);
        border-radius: 14px;
        padding: 20px 24px;
        box-shadow: 0 4px 24px rgba(0,0,0,.35);
        transition: transform .2s ease, box-shadow .2s ease;
    }
    div[data-testid="stMetric"]:hover {
        transform: translateY(-3px);
        box-shadow: 0 8px 32px rgba(99,102,241,.25);
    }
    div[data-testid="stMetric"] label {
        color: #94a3b8 !important;
        font-weight: 500;
        letter-spacing: .03em;
    }
    div[data-testid="stMetric"] [data-testid="stMetricValue"] {
        color: #e2e8f0 !important;
        font-weight: 700;
        font-size: 2rem !important;
    }

    /* ---------- Sidebar ---------- */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0f172a 0%, #1e1b4b 100%);
    }
    section[data-testid="stSidebar"] .stMarkdown h1,
    section[data-testid="stSidebar"] .stMarkdown h2,
    section[data-testid="stSidebar"] .stMarkdown h3 {
        color: #c7d2fe;
    }
    section[data-testid="stSidebar"] .stMarkdown p,
    section[data-testid="stSidebar"] .stMarkdown li {
        color: #a5b4fc;
    }

    /* ---------- Buttons ---------- */
    .stButton > button {
        background: linear-gradient(135deg, #6366f1 0%, #8b5cf6 100%);
        color: white;
        border: none;
        border-radius: 10px;
        padding: 0.6rem 1.6rem;
        font-weight: 600;
        letter-spacing: .02em;
        transition: all .2s ease;
    }
    .stButton > button:hover {
        background: linear-gradient(135deg, #818cf8 0%, #a78bfa 100%);
        box-shadow: 0 4px 20px rgba(139,92,246,.4);
        transform: translateY(-1px);
    }

    /* ---------- Section headers ---------- */
    .section-header {
        background: linear-gradient(90deg, #6366f1 0%, #8b5cf6 50%, #ec4899 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 700;
        margin-bottom: .25rem;
    }

    /* ---------- Divider glow ---------- */
    hr {
        border: none;
        height: 1px;
        background: linear-gradient(90deg, transparent, #6366f1, transparent);
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ===========================================================================
# Sidebar
# ===========================================================================
with st.sidebar:
    st.markdown("# 🎓 Alumni Monitor")
    st.markdown(
        "**Sistem Monitoring Keberdampakan Alumni**\n\n"
        "Track UNAIR alumni presence across **News** and **Twitter/X**, "
        "powered by NLP-driven sentiment analysis and named entity recognition."
    )
    st.markdown("---")

    # Controls
    period = st.selectbox(
        "📅 Time Range",
        options=["7d", "14d", "30d"],
        index=0,
        help="How far back to search for news articles.",
    )

    fetch_btn = st.button("🔍  Fetch Latest Data", use_container_width=True)

    st.markdown("---")
    st.markdown(
        "**Tech Stack**\n"
        "- GoogleNews scraper\n"
        "- Twitter/X via Apify\n"
        "- spaCy / HuggingFace NER\n"
        "- IndoRoBERTa Sentiment\n"
        "- Plotly visualisations"
    )
    st.caption("MVP v2.0 (Hybrid) · Universitas Airlangga")


# ===========================================================================
# Main content area
# ===========================================================================
st.markdown(
    '<h1 class="section-header">📊 Hybrid Media Monitoring & Sentiment Analysis</h1>',
    unsafe_allow_html=True,
)
st.caption("Real-time tracking of UNAIR alumni coverage across News & Twitter/X")
st.markdown("---")


# ===========================================================================
# Session state — persist data across reruns
# ===========================================================================
if "news_df" not in st.session_state:
    st.session_state["news_df"] = pd.DataFrame()


# ===========================================================================
# Fetch & process pipeline
# ===========================================================================
if fetch_btn:
    with st.status("⏳ Hybrid pipeline running …", expanded=True) as status:

        # ----- Phase 1: Scraping (News + Twitter) ---------------------------
        st.write("🌐 Scraping Google News …")
        st.write("🐦 Scraping Twitter / X (if configured) …")
        df = fetch_hybrid_data(period=period)

        if df.empty:
            status.update(label="⚠️ No data found.", state="error")
            st.warning(
                "Both scrapers returned zero results. "
                "Try a longer time range or check your internet connection."
            )
            st.stop()

        # Show source breakdown in the status
        source_counts = df["source"].value_counts().to_dict()
        for src, count in source_counts.items():
            st.write(f"✅ {count} items from **{src}**")

        # ----- Phase 2: NLP ------------------------------------------------
        st.write("🧠 Running NLP pipeline (NER + Sentiment) …")
        df = process_dataframe(df)
        st.write("✅ NLP processing complete.")

        status.update(label="✅ Hybrid pipeline complete!", state="complete")

    # Store in session state
    st.session_state["news_df"] = df

# Retrieve from session state for rendering
df: pd.DataFrame = st.session_state["news_df"]


# ===========================================================================
# Guard: nothing to show yet
# ===========================================================================
if df.empty:
    st.info(
        "👈 Click **Fetch Latest Data** in the sidebar to start monitoring.",
        icon="ℹ️",
    )
    st.stop()


# ===========================================================================
# Section 1 — Key Metrics
# ===========================================================================
st.markdown(
    '<h2 class="section-header">🔑 Key Metrics</h2>',
    unsafe_allow_html=True,
)

# Flatten all mentioned alumni across all rows
all_alumni: list[str] = list(chain.from_iterable(df["mentioned_alumni"]))
alumni_counter = Counter(all_alumni)

total_items = len(df)
total_alumni = len(alumni_counter)
sentiment_counts = df["sentiment"].value_counts()
dominant_sentiment = sentiment_counts.idxmax() if not sentiment_counts.empty else "N/A"

# Source counts for metric cards
news_count = len(df[df["source"] == "News"])
twitter_count = len(df[df["source"] == "X/Twitter"])

# Emoji helper for sentiment
_SENT_EMOJI = {"Positive": "😊", "Neutral": "😐", "Negative": "😟"}
dominant_emoji = _SENT_EMOJI.get(dominant_sentiment, "❓")

col1, col2, col3, col4 = st.columns(4)
col1.metric(label="📰 Total Items", value=total_items)
col2.metric(label="👤 Unique Alumni", value=total_alumni)
col3.metric(
    label="💬 Dominant Sentiment",
    value=f"{dominant_emoji} {dominant_sentiment}",
)
col4.metric(
    label="📡 Sources",
    value=f"📰 {news_count}  |  🐦 {twitter_count}",
)

st.markdown("---")


# ===========================================================================
# Section 2 — Data Source Distribution
# ===========================================================================
st.markdown(
    '<h2 class="section-header">📡 Data Source Distribution</h2>',
    unsafe_allow_html=True,
)

col_src_chart, col_src_detail = st.columns([2, 1])

with col_src_chart:
    source_df = df["source"].value_counts().reset_index()
    source_df.columns = ["Source", "Count"]

    _SOURCE_COLORS = {
        "News": "#3b82f6",
        "X/Twitter": "#1d9bf0",
    }

    fig_source = px.pie(
        source_df,
        names="Source",
        values="Count",
        color="Source",
        color_discrete_map=_SOURCE_COLORS,
        hole=0.5,
    )
    fig_source.update_layout(
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter", color="#e2e8f0"),
        legend=dict(orientation="h", yanchor="bottom", y=-0.15, xanchor="center", x=0.5),
        margin=dict(l=0, r=0, t=10, b=10),
        height=300,
    )
    fig_source.update_traces(
        textinfo="percent+label+value",
        textfont_size=13,
        marker=dict(line=dict(color="#0f172a", width=2)),
    )
    st.plotly_chart(fig_source, use_container_width=True)

with col_src_detail:
    st.markdown("#### Breakdown")
    for _, row in source_df.iterrows():
        pct = row["Count"] / total_items * 100
        emoji = "📰" if row["Source"] == "News" else "🐦"
        st.markdown(
            f"**{emoji} {row['Source']}**: {row['Count']} items ({pct:.1f}%)"
        )
    if twitter_count == 0:
        st.caption(
            "💡 Twitter/X data not available. "
            "Set `APIFY_API_TOKEN` in `.env` to enable."
        )

st.markdown("---")


# ===========================================================================
# Section 3 — Alumni Leaderboard (top 5)
# ===========================================================================
st.markdown(
    '<h2 class="section-header">🏆 Alumni Leaderboard</h2>',
    unsafe_allow_html=True,
)

if alumni_counter:
    top5 = alumni_counter.most_common(5)
    top5_df = pd.DataFrame(top5, columns=["Alumni Name", "Mentions"])

    fig_bar = px.bar(
        top5_df,
        x="Mentions",
        y="Alumni Name",
        orientation="h",
        color="Mentions",
        color_continuous_scale=["#6366f1", "#a78bfa", "#ec4899"],
        text="Mentions",
    )
    fig_bar.update_layout(
        yaxis=dict(autorange="reversed"),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter", color="#e2e8f0"),
        coloraxis_showscale=False,
        margin=dict(l=0, r=20, t=10, b=10),
        height=320,
    )
    fig_bar.update_traces(
        textposition="outside",
        marker_line_width=0,
    )
    st.plotly_chart(fig_bar, use_container_width=True)
else:
    st.info("No alumni names were detected in the current batch of data.")

st.markdown("---")


# ===========================================================================
# Section 4 — Sentiment Distribution (pie chart)
# ===========================================================================
st.markdown(
    '<h2 class="section-header">📈 Sentiment Distribution</h2>',
    unsafe_allow_html=True,
)

# Build a small DataFrame for Plotly
sent_df = sentiment_counts.reset_index()
sent_df.columns = ["Sentiment", "Count"]

# Colour scheme
_SENT_COLORS = {
    "Positive": "#22c55e",
    "Neutral": "#6366f1",
    "Negative": "#ef4444",
    "Unknown": "#64748b",
}

fig_pie = px.pie(
    sent_df,
    names="Sentiment",
    values="Count",
    color="Sentiment",
    color_discrete_map=_SENT_COLORS,
    hole=0.45,
)
fig_pie.update_layout(
    plot_bgcolor="rgba(0,0,0,0)",
    paper_bgcolor="rgba(0,0,0,0)",
    font=dict(family="Inter", color="#e2e8f0"),
    legend=dict(orientation="h", yanchor="bottom", y=-0.15, xanchor="center", x=0.5),
    margin=dict(l=0, r=0, t=10, b=10),
    height=380,
)
fig_pie.update_traces(
    textinfo="percent+label",
    textfont_size=13,
    marker=dict(line=dict(color="#0f172a", width=2)),
)
st.plotly_chart(fig_pie, use_container_width=True)

st.markdown("---")


# ===========================================================================
# Section 5 — Raw Data Table
# ===========================================================================
st.markdown(
    '<h2 class="section-header">📋 Raw Data</h2>',
    unsafe_allow_html=True,
)

# Make the alumni list column display-friendly
display_df = df.copy()
display_df["mentioned_alumni"] = display_df["mentioned_alumni"].apply(
    lambda lst: ", ".join(lst) if lst else "—"
)

st.dataframe(
    display_df,
    use_container_width=True,
    height=460,
    column_config={
        "title_or_text": st.column_config.TextColumn("📝 Content", width="large"),
        "date": st.column_config.TextColumn("📅 Date", width="small"),
        "source": st.column_config.TextColumn("📡 Source", width="small"),
        "link": st.column_config.LinkColumn("🔗 Link", width="medium"),
        "mentioned_alumni": st.column_config.TextColumn("👤 Alumni", width="medium"),
        "sentiment": st.column_config.TextColumn("💬 Sentiment", width="small"),
    },
)

# ---------------------------------------------------------------------------
# Footer
# ---------------------------------------------------------------------------
st.markdown("---")
st.caption(
    "🎓 Sistem Monitoring Keberdampakan Alumni UNAIR · "
    "Built with Streamlit, GoogleNews, Apify, HuggingFace Transformers & Plotly · "
    "MVP v2.0 (Hybrid)"
)
