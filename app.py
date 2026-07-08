"""
app.py — Streamlit Dashboard (Hybrid: News + Twitter/X)
=========================================================
Dashboard interaktif untuk monitoring kehadiran alumni UNAIR
di media berita Indonesia dan Twitter/X.

Run
---
 source venv/bin/activate && streamlit run app.py
"""

from __future__ import annotations

import logging
from collections import Counter
from datetime import datetime
from itertools import chain

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# Local modules
from scraper import fetch_hybrid_data
from nlp_processor import process_dataframe

# ---------------------------------------------------------------------------
# Logger
# ---------------------------------------------------------------------------
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Page configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Monitor Keberdampakan Alumni UNAIR",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------------
if "news_df" not in st.session_state:
    st.session_state["news_df"] = pd.DataFrame()
if "last_fetch" not in st.session_state:
    st.session_state["last_fetch"] = None

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
_SENT_LABEL = {"Positive": "Positif", "Neutral": "Netral", "Negative": "Negatif"}
_SENT_EMOJI = {"Positive": "", "Neutral": "", "Negative": ""}
_SENT_REVERSE = {"Positif": "Positive", "Netral": "Neutral", "Negatif": "Negative"}

# Plotly defaults
_PLOTLY = dict(
    plot_bgcolor="rgba(0,0,0,0)",
    paper_bgcolor="rgba(0,0,0,0)",
    font=dict(family="Inter, sans-serif", color="#e2e8f0"),
)


# ===========================================================================
# CSS — All styles in ONE block. Font via @import inside <style>.
# ===========================================================================
st.markdown(
    """<style>
/* === Global === */
html, body, [class*="css"] {
  font-family: -apple-system, BlinkMacSystemFont, 'SF Pro Text', 'SF Pro Display', 'Segoe UI', Roboto, sans-serif !important;
}
.main .block-container {
  padding-top: 2rem !important;
}
h1, h2, h3, h4, h5, h6 {
  font-family: -apple-system, BlinkMacSystemFont, 'SF Pro Display', 'Segoe UI', Roboto, sans-serif !important;
  color: #111827 !important;
  letter-spacing: -0.02em !important;
}

/* === Animations === */
@keyframes fadeInUp {
  from { opacity: 0; transform: translateY(18px); }
  to  { opacity: 1; transform: translateY(0); }
}
@keyframes gradientBorder {
  0%  { background-position: 0% 50%; }
  50% { background-position: 100% 50%; }
  100% { background-position: 0% 50%; }
}
@keyframes float {
  0%,100% { transform: translateY(0px); }
  50%   { transform: translateY(-8px); }
}

/* === Sidebar === */
section[data-testid="stSidebar"] {
  background: #FFFFFF !important;
  border-right: 1px solid #E5E7EB !important;
}

/* === Buttons === */
.stButton > button {
  background: #4F46E5 !important;
  color: white !important;
  border: none !important;
  border-radius: 8px !important;
  padding: 0.7rem 1.8rem !important;
  font-weight: 600 !important;
  transition: all .2s ease !important;
  box-shadow: 0 2px 4px rgba(79, 70, 229, 0.2) !important;
}
.stButton > button:hover {
  background: #4338CA !important;
  box-shadow: 0 4px 8px rgba(79, 70, 229, 0.3) !important;
  transform: translateY(-2px) !important;
}

/* === Download Button === */
.stDownloadButton > button {
  background: #10B981 !important;
  color: white !important;
  border: none !important;
  border-radius: 8px !important;
  font-weight: 600 !important;
  box-shadow: 0 2px 4px rgba(16, 185, 129, 0.2) !important;
}
.stDownloadButton > button:hover {
  background: #059669 !important;
  box-shadow: 0 4px 8px rgba(16, 185, 129, 0.3) !important;
  transform: translateY(-2px) !important;
}

/* === Metric cards === */
div[data-testid="stMetric"] {
  background: #FFFFFF !important;
  border: 1px solid #E5E7EB !important;
  border-radius: 12px !important;
  padding: 20px 24px !important;
  box-shadow: 0 1px 3px rgba(0, 0, 0, 0.05) !important;
  transition: all .2s ease !important;
  animation: fadeInUp .4s ease-out both;
}
div[data-testid="stMetric"]:hover {
  transform: translateY(-4px) !important;
  box-shadow: 0 4px 12px rgba(0, 0, 0, 0.08) !important;
  border-color: #D1D5DB !important;
}
div[data-testid="stMetric"] label {
  color: #6B7280 !important;
  font-weight: 600 !important;
  font-size: 0.78rem !important;
  letter-spacing: .05em !important;
  text-transform: uppercase !important;
}
div[data-testid="stMetric"] [data-testid="stMetricValue"] {
  color: #111827 !important;
  font-weight: 700 !important;
  font-size: 1.8rem !important;
  font-family: -apple-system, BlinkMacSystemFont, 'SF Pro Display', 'Segoe UI', Roboto, sans-serif !important;
  letter-spacing: -0.02em !important;
}

/* === Container with border === */
[data-testid="stVerticalBlockBorderWrapper"] {
  background: #FFFFFF !important;
  border: 1px solid #E5E7EB !important;
  border-radius: 16px !important;
  box-shadow: 0 1px 3px rgba(0, 0, 0, 0.05) !important;
  transition: all .2s ease !important;
}
[data-testid="stVerticalBlockBorderWrapper"]:hover {
  border-color: #D1D5DB !important;
  box-shadow: 0 4px 12px rgba(0, 0, 0, 0.08) !important;
}

/* === Dividers === */
hr {
  border: none !important;
  height: 1px !important;
  background: #E5E7EB !important;
  margin: 1.5rem 0 !important;
}

/* === Selectbox / Text Input === */
.stSelectbox > div > div,
.stTextInput > div > div > input {
  border-radius: 8px !important;
  border: 1px solid #D1D5DB !important;
  background-color: #F9FAFB !important;
  color: #111827 !important;
}
.stSelectbox > div > div:focus-within,
.stTextInput > div > div > input:focus {
  border-color: #4F46E5 !important;
  box-shadow: 0 0 0 1px #4F46E5 !important;
}

/* === Dataframe === */
[data-testid="stDataFrame"] {
  border-radius: 12px !important;
  overflow: hidden !important;
  border: 1px solid #E5E7EB !important;
}

/* === Tabs === */
.stTabs [data-baseweb="tab-list"] {
  gap: 0px;
  background: #F3F4F6;
  border-radius: 10px;
  padding: 4px;
}
.stTabs [data-baseweb="tab"] {
  border-radius: 8px;
  padding: 8px 16px;
  color: #4B5563 !important;
}
.stTabs [aria-selected="true"] {
  background: #FFFFFF !important;
  color: #4F46E5 !important;
  box-shadow: 0 1px 3px rgba(0,0,0,0.1) !important;
}

/* === Scrollbar === */
::-webkit-scrollbar { width: 6px; height: 6px; }
::-webkit-scrollbar-track { background: #F3F4F6; }
::-webkit-scrollbar-thumb { background: #D1D5DB; border-radius: 3px; }
::-webkit-scrollbar-thumb:hover { background: #9CA3AF; }
</style>""",
    unsafe_allow_html=True,
)


# ===========================================================================
# Sidebar
# ===========================================================================
with st.sidebar:
    st.markdown("# Alumni Monitor")
    st.caption("UNIVERSITAS AIRLANGGA")

    st.markdown("---")

    period = st.selectbox(
        " Rentang Waktu",
        options=["7d", "14d", "30d"],
        index=0,
        format_func=lambda x: {
            "7d": "7 Hari Terakhir",
            "14d": "14 Hari Terakhir",
            "30d": "30 Hari Terakhir",
        }[x],
        help="Seberapa jauh ke belakang pencarian artikel berita.",
    )

    st.markdown("")
    fetch_btn = st.button(" Ambil Data Terbaru", use_container_width=True)

    st.markdown("---")

    # Quick stats
    _sdf = st.session_state["news_df"]
    if not _sdf.empty:
        st.markdown("##### Ringkasan Cepat")

        _qs_alumni = len(set(chain.from_iterable(_sdf["mentioned_alumni"])))
        _qs_news = len(_sdf[_sdf["source"] == "News"])
        _qs_tw = len(_sdf[_sdf["source"] == "X/Twitter"])

        st.metric("Total Item", len(_sdf))
        st.metric("Alumni Terdeteksi", _qs_alumni)
        st.metric("Berita | Tweet", f" {_qs_news} |  {_qs_tw}")

        if st.session_state["last_fetch"]:
            st.caption(f" Terakhir: {st.session_state['last_fetch']}")

        st.markdown("---")

    st.caption(" 2026 Universitas Airlangga")


# ===========================================================================
# HERO HEADER — using st.columns + native markdown
# ===========================================================================
st.markdown("")

with st.container(border=True):
    st.markdown("")
    st.markdown(
        "<h1 style='text-align:center; font-size:2.2rem; font-weight:800; "
        "background:linear-gradient(135deg,#4F46E5,#8B5CF6,#EC4899); "
        "-webkit-background-clip:text; -webkit-text-fill-color:transparent; "
        "margin-bottom:0;'>"
        " Sistem Monitoring Keberdampakan Alumni UNAIR</h1>",
        unsafe_allow_html=True,
    )
    st.markdown(
        "<p style='text-align:center; color:#6B7280; font-size:1rem; "
        "line-height:1.6; margin-top:8px; margin-bottom:24px;'>"
        "Pelacakan kehadiran alumni secara <em>real-time</em> di media berita "
        "&amp; sosial media — didukung oleh analisis sentimen berbasis AI"
        "</p>",
        unsafe_allow_html=True,
    )

    # Feature badges removed

st.markdown("")


# ===========================================================================
# Fetch & process pipeline
# ===========================================================================
if fetch_btn:
    with st.status(" Pipeline hybrid sedang berjalan …", expanded=True) as status:
        st.write(" Mengambil data dari Google News …")
        st.write(" Mengambil data dari Twitter / X (jika dikonfigurasi) …")
        df = fetch_hybrid_data(period=period)

        if df.empty:
            status.update(label=" Tidak ada data ditemukan.", state="error")
            st.warning(
                "Kedua scraper tidak mengembalikan hasil. "
                "Coba rentang waktu yang lebih lama atau periksa koneksi internet."
            )
            st.stop()

        source_counts = df["source"].value_counts().to_dict()
        for src, cnt in source_counts.items():
            st.write(f" {cnt} item dari **{src}**")

        st.write(" Menjalankan pipeline NLP (NER + Sentimen) …")
        df = process_dataframe(df)
        st.write(" Pemrosesan NLP selesai.")

        status.update(label=" Pipeline hybrid selesai!", state="complete")

    st.session_state["news_df"] = df
    st.session_state["last_fetch"] = datetime.now().strftime("%H:%M, %d %b %Y")

df: pd.DataFrame = st.session_state["news_df"]


# ===========================================================================
# EMPTY STATE — Welcome Screen (native components)
# ===========================================================================
if df.empty:
    st.markdown("")
    st.markdown("")

    st.markdown("<br>", unsafe_allow_html=True)

    # Step cards
    s1, s2, s3 = st.columns(3)
    with s1:
        with st.container(border=True):
            st.markdown(
                "<div style='text-align:center;'>"
                "<span style='display:inline-block; background:linear-gradient(135deg,#6366f1,#8b5cf6); "
                "color:white; width:36px; height:36px; line-height:36px; border-radius:50%; "
                "font-weight:700; font-size:.9rem;'>1</span>"
                "</div>",
                unsafe_allow_html=True,
            )
            st.markdown("##### Scraping Data")
            st.caption(
                "Mengambil berita & tweet terkait alumni UNAIR dari Google News dan Twitter/X"
            )

    with s2:
        with st.container(border=True):
            st.markdown(
                "<div style='text-align:center;'>"
                "<span style='display:inline-block; background:linear-gradient(135deg,#10b981,#059669); "
                "color:white; width:36px; height:36px; line-height:36px; border-radius:50%; "
                "font-weight:700; font-size:.9rem;'>2</span>"
                "</div>",
                unsafe_allow_html=True,
            )
            st.markdown("##### Analisis NLP")
            st.caption(
                "NER dan analisis sentimen menggunakan model AI (XLM-RoBERTa & IndoRoBERTa)"
            )

    with s3:
        with st.container(border=True):
            st.markdown(
                "<div style='text-align:center;'>"
                "<span style='display:inline-block; background:linear-gradient(135deg,#ec4899,#db2777); "
                "color:white; width:36px; height:36px; line-height:36px; border-radius:50%; "
                "font-weight:700; font-size:.9rem;'>3</span>"
                "</div>",
                unsafe_allow_html=True,
            )
            st.markdown("##### Visualisasi")
            st.caption(
                "Dashboard interaktif dengan chart, leaderboard, dan insight mendalam"
            )

    st.markdown("")
    st.markdown(
        "<p style='text-align:center; color:#64748b; font-size:.88rem;'>"
        " Klik <b style='color:#4F46E5;'>Ambil Data Terbaru</b> di sidebar untuk mulai monitoring"
        "</p>",
        unsafe_allow_html=True,
    )
    st.stop()


# ===========================================================================
# ANALYTICS
# ===========================================================================
all_alumni: list[str] = list(chain.from_iterable(df["mentioned_alumni"]))
alumni_counter = Counter(all_alumni)
total_items = len(df)
total_alumni = len(alumni_counter)
sentiment_counts = df["sentiment"].value_counts()
dominant_sentiment = sentiment_counts.idxmax() if not sentiment_counts.empty else "N/A"
dominant_emoji = _SENT_EMOJI.get(dominant_sentiment, "")
dominant_label = _SENT_LABEL.get(dominant_sentiment, dominant_sentiment)
news_count = len(df[df["source"] == "News"])
twitter_count = len(df[df["source"] == "X/Twitter"])


# ===========================================================================
# Section 1 — Metrik Utama
# ===========================================================================
st.markdown(
    "<h2 style='background:linear-gradient(135deg,#4F46E5,#8B5CF6,#EC4899); "
    "-webkit-background-clip:text; -webkit-text-fill-color:transparent; "
    "font-weight:700;'> Metrik Utama</h2>",
    unsafe_allow_html=True,
)
st.caption("Ringkasan data yang telah dikumpulkan dan dianalisis")

m1, m2, m3, m4 = st.columns(4)
m1.metric(label=" Total Item", value=total_items)
m2.metric(label=" Alumni Unik", value=total_alumni)
m3.metric(label=" Sentimen Dominan", value=f"{dominant_emoji} {dominant_label}")
m4.metric(label=" Sumber Data", value=f"{news_count} | {twitter_count}")

st.markdown("---")


# ===========================================================================
# Section 2 — Charts Side-by-Side
# ===========================================================================
st.markdown(
    "<h2 style='background:linear-gradient(135deg,#4F46E5,#8B5CF6,#EC4899); "
    "-webkit-background-clip:text; -webkit-text-fill-color:transparent; "
    "font-weight:700;'> Distribusi Data</h2>",
    unsafe_allow_html=True,
)
st.caption("Perbandingan sumber data dan distribusi sentimen")

ch1, ch2 = st.columns(2)

with ch1:
    with st.container(border=True):
        st.markdown("#### Distribusi Sumber")

        src_df = df["source"].value_counts().reset_index()
        src_df.columns = ["Sumber", "Jumlah"]

        fig_src = px.pie(
            src_df,
            names="Sumber",
            values="Jumlah",
            color="Sumber",
            color_discrete_map={"News": "#3b82f6", "X/Twitter": "#06b6d4"},
            hole=0.55,
        )
        fig_src.update_layout(
            **_PLOTLY,
            legend=dict(
                orientation="h", yanchor="bottom", y=-0.2, xanchor="center", x=0.5
            ),
            margin=dict(l=10, r=10, t=10, b=10),
            height=320,
        )
        fig_src.update_traces(
            textinfo="percent+label+value",
            textfont_size=12,
            marker=dict(line=dict(color="#FFFFFF", width=2)),
            hovertemplate="<b>%{label}</b><br>Jumlah: %{value}<br>%{percent}<extra></extra>",
        )
        st.plotly_chart(fig_src, use_container_width=True)

        for _, r in src_df.iterrows():
            pct = r["Jumlah"] / total_items * 100
            ico = "" if r["Sumber"] == "News" else ""
            st.caption(f"{ico} **{r['Sumber']}**: {r['Jumlah']} item ({pct:.1f}%)")

        if twitter_count == 0:
            st.caption(
                " Atur `TWITTER_AUTH_TOKEN` di `.env` untuk pelacakan sosial media."
            )

with ch2:
    with st.container(border=True):
        st.markdown("#### Distribusi Sentimen")

        sent_df = sentiment_counts.reset_index()
        sent_df.columns = ["Sentimen", "Jumlah"]
        sent_df["Sentimen"] = sent_df["Sentimen"].map(lambda x: _SENT_LABEL.get(x, x))

        fig_sent = px.pie(
            sent_df,
            names="Sentimen",
            values="Jumlah",
            color="Sentimen",
            color_discrete_map={
                "Positif": "#10b981",
                "Netral": "#f59e0b",
                "Negatif": "#f43f5e",
                "Unknown": "#64748b",
            },
            hole=0.55,
        )
        fig_sent.update_layout(
            **_PLOTLY,
            legend=dict(
                orientation="h", yanchor="bottom", y=-0.2, xanchor="center", x=0.5
            ),
            margin=dict(l=10, r=10, t=10, b=10),
            height=320,
        )
        fig_sent.update_traces(
            textinfo="percent+label",
            textfont_size=12,
            marker=dict(line=dict(color="#FFFFFF", width=2)),
            hovertemplate="<b>%{label}</b><br>Jumlah: %{value}<br>%{percent}<extra></extra>",
        )
        st.plotly_chart(fig_sent, use_container_width=True)

        for _, r in sent_df.iterrows():
            pct = r["Jumlah"] / total_items * 100
            ico = {"Positif": "", "Netral": "", "Negatif": ""}.get(r["Sentimen"], "")
            st.caption(f"{ico} **{r['Sentimen']}**: {r['Jumlah']} item ({pct:.1f}%)")

st.markdown("---")


# ===========================================================================
# Section 3 — Papan Peringkat Alumni
# ===========================================================================
st.markdown(
    "<h2 style='background:linear-gradient(135deg,#4F46E5,#8B5CF6,#EC4899); "
    "-webkit-background-clip:text; -webkit-text-fill-color:transparent; "
    "font-weight:700;'> Papan Peringkat Alumni</h2>",
    unsafe_allow_html=True,
)
st.caption("Top 5 alumni paling sering disebutkan di media")

if alumni_counter:
    top5 = alumni_counter.most_common(5)
    top5_df = pd.DataFrame(top5, columns=["Nama Alumni", "Sebutan"])

    _MEDALS = ["", "", "", "4.", "5."]
    top5_df["Label"] = [
        (
            f"{_MEDALS[i]} {row['Nama Alumni']}"
            if i < len(_MEDALS)
            else f"{i+1}. {row['Nama Alumni']}"
        )
        for i, (_, row) in enumerate(top5_df.iterrows())
    ]

    with st.container(border=True):
        fig_bar = px.bar(
            top5_df,
            x="Sebutan",
            y="Label",
            orientation="h",
            color="Sebutan",
            color_continuous_scale=["#6366f1", "#a78bfa", "#ec4899"],
            text="Sebutan",
        )
        fig_bar.update_layout(
            **_PLOTLY,
            yaxis=dict(autorange="reversed"),
            coloraxis_showscale=False,
            height=340,
            margin=dict(l=10, r=40, t=10, b=10),
        )
        fig_bar.update_traces(
            textposition="outside",
            marker_line_width=0,
            hovertemplate="<b>%{y}</b><br>Disebutkan: %{x} kali<extra></extra>",
        )
        st.plotly_chart(fig_bar, use_container_width=True)
else:
    st.info(" Tidak ada nama alumni yang terdeteksi dalam batch data saat ini.")

st.markdown("---")


# ===========================================================================
# Section 4 — Sentimen per Sumber (Grouped Bar)
# ===========================================================================
st.markdown(
    "<h2 style='background:linear-gradient(135deg,#4F46E5,#8B5CF6,#EC4899); "
    "-webkit-background-clip:text; -webkit-text-fill-color:transparent; "
    "font-weight:700;'> Sentimen per Sumber</h2>",
    unsafe_allow_html=True,
)
st.caption("Perbandingan distribusi sentimen antara media berita dan sosial media")

df_ct = df.copy()
df_ct["sentimen_label"] = df_ct["sentiment"].map(lambda x: _SENT_LABEL.get(x, x))
cross = pd.crosstab(df_ct["source"], df_ct["sentimen_label"])
for c in ["Positif", "Netral", "Negatif"]:
    if c not in cross.columns:
        cross[c] = 0

_SBS = {"Positif": "#10b981", "Netral": "#f59e0b", "Negatif": "#f43f5e"}

with st.container(border=True):
    fig_grp = go.Figure()
    for s in ["Positif", "Netral", "Negatif"]:
        if s in cross.columns:
            fig_grp.add_trace(
                go.Bar(
                    name=s,
                    x=cross.index,
                    y=cross[s],
                    marker_color=_SBS.get(s, "#64748b"),
                    text=cross[s],
                    textposition="outside",
                    hovertemplate=f"<b>%{{x}}</b><br>{s}: %{{y}}<extra></extra>",
                )
            )

    fig_grp.update_layout(
        **_PLOTLY,
        barmode="group",
        height=370,
        legend=dict(
            orientation="h", yanchor="bottom", y=-0.22, xanchor="center", x=0.5
        ),
        margin=dict(l=10, r=10, t=10, b=10),
        xaxis_title=None,
        yaxis_title="Jumlah",
    )
    st.plotly_chart(fig_grp, use_container_width=True)

st.markdown("---")


# ===========================================================================
# Section 5 — Data Explorer
# ===========================================================================
st.markdown(
    "<h2 style='background:linear-gradient(135deg,#4F46E5,#8B5CF6,#EC4899); "
    "-webkit-background-clip:text; -webkit-text-fill-color:transparent; "
    "font-weight:700;'> Data Explorer</h2>",
    unsafe_allow_html=True,
)
st.caption("Jelajahi, filter, dan ekspor data yang telah dikumpulkan")

# Filter bar
fc1, fc2, fc3 = st.columns([3, 1, 1])
with fc1:
    search_q = st.text_input(
        " Cari",
        placeholder="Ketik untuk mencari dalam konten …",
        label_visibility="collapsed",
    )
with fc2:
    sent_filter = st.selectbox(" Sentimen", ["Semua", "Positif", "Netral", "Negatif"])
with fc3:
    src_filter = st.selectbox(
        " Sumber", ["Semua"] + sorted(df["source"].unique().tolist())
    )

# Apply filters
disp = df.copy()
if search_q:
    disp = disp[disp["title_or_text"].str.contains(search_q, case=False, na=False)]
if sent_filter != "Semua":
    disp = disp[disp["sentiment"] == _SENT_REVERSE.get(sent_filter, sent_filter)]
if src_filter != "Semua":
    disp = disp[disp["source"] == src_filter]

disp = disp.copy()
disp["mentioned_alumni"] = disp["mentioned_alumni"].apply(
    lambda lst: ", ".join(lst) if lst else "—"
)
disp["sentiment"] = disp["sentiment"].map(lambda x: _SENT_LABEL.get(x, x))

st.caption(f" Menampilkan **{len(disp)}** dari **{len(df)}** item")

st.dataframe(
    disp,
    use_container_width=True,
    height=460,
    column_config={
        "title_or_text": st.column_config.TextColumn(" Konten", width="large"),
        "date": st.column_config.TextColumn(" Tanggal", width="small"),
        "source": st.column_config.TextColumn(" Sumber", width="small"),
        "link": st.column_config.LinkColumn(" Tautan", width="medium"),
        "mentioned_alumni": st.column_config.TextColumn(" Alumni", width="medium"),
        "sentiment": st.column_config.TextColumn(" Sentimen", width="small"),
    },
)

# Export
csv_bytes = disp.to_csv(index=False).encode("utf-8")
st.download_button(
    label=" Unduh CSV",
    data=csv_bytes,
    file_name=f"alumni_monitoring_{datetime.now().strftime('%Y%m%d_%H%M')}.csv",
    mime="text/csv",
)


# ===========================================================================
# FOOTER
# ===========================================================================
st.markdown("---")
st.markdown("")

f1, f2, f3 = st.columns([1, 3, 1])
with f2:
    with st.container(border=True):
        st.markdown(
            "<div style='text-align:center;'>"
            "<div style='font-weight:700; font-size:.95rem; margin-bottom:4px;'>"
            " Sistem Monitoring Keberdampakan Alumni UNAIR</div>"
            "<div style='color:#64748b; font-size:.78rem; line-height:1.5;'>"
            "Dibangun dengan Streamlit · Plotly · HuggingFace Transformers<br>"
            " 2026 Universitas Airlangga</div>"
            "</div>",
            unsafe_allow_html=True,
        )
