"""
AML Triage Dashboard - Streamlit
================================
Run from the project root:
    streamlit run dashboard.py

Reads outputs/scored_test.parquet (produced by saml.py).
"""

import re
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"

NAVY = "#0B1E3F"; AMBER = "#FFB000"; RED = "#C8102E"; GREEN = "#2E933C"; GREY = "#5A6473"

st.set_page_config(page_title="AML Triage", layout="wide",
                   initial_sidebar_state="expanded")
st.markdown(
    f"""
    <style>
      .stApp {{ background-color: {NAVY}; color: #FFFFFF; }}
      h1, h2, h3 {{ color: {AMBER}; }}

      /* --- KPI metric cards --- */
      .stMetric {{
          background: #142a55;
          border-radius: 8px;
          padding: 12px 14px;
      }}
      [data-testid="stMetricLabel"] {{
          color: {AMBER} !important;
          font-size: 13px !important;
          font-weight: 600;
      }}
      [data-testid="stMetricValue"] {{
          color: #FFFFFF !important;
          font-size: 30px !important;
          font-weight: 700;
      }}
      [data-testid="stMetricValue"] > div {{
          color: #FFFFFF !important;
      }}

      /* --- Plain-English query input --- */
      .stTextInput input {{
          background-color: #0D1B2A !important;
          color: #FFFFFF !important;
          border: 1px solid #2A3A55 !important;
          font-size: 14px !important;
      }}
      .stTextInput input::placeholder {{
          color: #8899AA !important;
          opacity: 1 !important;
      }}
      /* Input LABEL ("e.g. 'Show me ...'") — sits above the input. */
      .stTextInput label,
      .stTextInput label p,
      [data-testid="stWidgetLabel"],
      [data-testid="stWidgetLabel"] p {{
          color: #E6E6E6 !important;
          font-size: 13px !important;
          opacity: 1 !important;
      }}
    </style>
    """,
    unsafe_allow_html=True,
)

@st.cache_data
def load():
    df = pd.read_parquet(OUT / "scored_test.parquet")
    df["risk_score_100"] = (df["score_ens"] * 100).clip(0, 100)
    df["Date"] = pd.to_datetime(df["Date"])
    return df

df = load()

st.sidebar.header("Filters")
dmin, dmax = df["Date"].min(), df["Date"].max()
drange = st.sidebar.date_input("Date range", (dmin, dmax),
                                min_value=dmin, max_value=dmax)
pt = st.sidebar.multiselect("Payment_type", sorted(df.Payment_type.unique()))
sloc = st.sidebar.multiselect("Sender_bank_location",
                              sorted(df.Sender_bank_location.unique()))
rloc = st.sidebar.multiselect("Receiver_bank_location",
                              sorted(df.Receiver_bank_location.unique()))
score_lo, score_hi = st.sidebar.slider("Risk score range", 0, 100, (0, 100))

f = df.copy()
if isinstance(drange, tuple) and len(drange) == 2:
    f = f[(f.Date >= pd.Timestamp(drange[0])) & (f.Date <= pd.Timestamp(drange[1]))]
if pt: f = f[f.Payment_type.isin(pt)]
if sloc: f = f[f.Sender_bank_location.isin(sloc)]
if rloc: f = f[f.Receiver_bank_location.isin(rloc)]
f = f[(f.risk_score_100 >= score_lo) & (f.risk_score_100 <= score_hi)]

st.title("AML Detection Triage Dashboard")
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Reviewed", f"{len(f):,}")
c2.metric("Flagged alerts", f"{int(f.pred_at_thr.sum()):,}")
c3.metric("Confirmed laundering", f"{int(f.Is_laundering.sum()):,}")
try:
    from sklearn.metrics import average_precision_score
    pr_auc = average_precision_score(f.Is_laundering, f.score_ens) if f.Is_laundering.sum() else 0
    c4.metric("PR-AUC (filtered)", f"{pr_auc:.3f}")
except Exception:
    c4.metric("PR-AUC", "n/a")
fp_rate = ((f.pred_at_thr == 1) & (f.Is_laundering == 0)).sum() / max((f.Is_laundering == 0).sum(), 1)
c5.metric("False positive rate", f"{fp_rate:.4f}")

st.subheader("1. Risk score distribution (log y)")
fig = px.histogram(f, x="risk_score_100", nbins=50,
                    color_discrete_sequence=[AMBER], log_y=True)
fig.update_layout(plot_bgcolor=NAVY, paper_bgcolor=NAVY, font_color="white")
st.plotly_chart(fig, use_container_width=True)

st.subheader("2. Geographic flow (top corridors)")
flow = (f.groupby(["Sender_bank_location", "Receiver_bank_location"])
          .agg(count=("Amount", "size"),
               flagged=("pred_at_thr", "sum"))
          .reset_index().sort_values("flagged", ascending=False).head(30))
labels = sorted(set(flow.Sender_bank_location) | set(flow.Receiver_bank_location))
idx = {l: i for i, l in enumerate(labels)}
sankey = go.Figure(data=[go.Sankey(
    node=dict(label=labels, color=AMBER),
    link=dict(source=flow.Sender_bank_location.map(idx),
              target=flow.Receiver_bank_location.map(idx),
              value=flow["count"], color=RED),
)])
sankey.update_layout(plot_bgcolor=NAVY, paper_bgcolor=NAVY, font_color="white",
                     height=500)
st.plotly_chart(sankey, use_container_width=True)

st.subheader("3. Alert volume over time")
daily = (f.groupby("Date")
           .agg(flagged=("pred_at_thr", "sum"),
                confirmed=("Is_laundering", "sum")).reset_index())
fig = go.Figure()
fig.add_bar(x=daily.Date, y=daily.flagged, name="Flagged", marker_color=AMBER)
fig.add_bar(x=daily.Date, y=daily.confirmed, name="Confirmed", marker_color=RED)
fig.update_layout(barmode="overlay", plot_bgcolor=NAVY, paper_bgcolor=NAVY,
                  font_color="white")
st.plotly_chart(fig, use_container_width=True)

st.subheader("4. Top features (SHAP bar - static export)")
shap_bar = OUT / "shap_bar.png"
if shap_bar.exists():
    st.image(str(shap_bar))

st.subheader("5. Per-typology recall heatmap")
typ_path = OUT / "typology_recall.csv"
if typ_path.exists():
    typ_df = pd.read_csv(typ_path)
    fig = px.imshow(typ_df.set_index("typology")[["recall_at_thr"]].T,
                    color_continuous_scale="RdYlGn", aspect="auto")
    fig.update_layout(plot_bgcolor=NAVY, paper_bgcolor=NAVY, font_color="white")
    st.plotly_chart(fig, use_container_width=True)

st.subheader("6. Triage table - top alerts")
top = f.sort_values("risk_score_100", ascending=False).head(200)[
    ["Date", "Sender_account", "Receiver_account", "Amount",
     "Payment_type", "Sender_bank_location", "Receiver_bank_location",
     "risk_score_100", "pred_at_thr", "Is_laundering", "Laundering_type"]
]
st.dataframe(top, use_container_width=True, height=400)

st.subheader("Plain-English query")
q = st.text_input("e.g. 'Show me all smurfing alerts from Mexico this week over $8000'")

def nl_to_query(text, df):
    out = df.copy()
    t = text.lower()
    m = re.search(r"(?:over|above|>)\s*\$?\s*([\d,]+)", t)
    if m:
        out = out[out.Amount > int(m.group(1).replace(",", ""))]
    m = re.search(r"(?:under|below|<)\s*\$?\s*([\d,]+)", t)
    if m:
        out = out[out.Amount < int(m.group(1).replace(",", ""))]
    for loc in df.Sender_bank_location.unique():
        if loc.lower() in t:
            out = out[(out.Sender_bank_location == loc) |
                      (out.Receiver_bank_location == loc)]
    for typ in df.Laundering_type.unique():
        bare = typ.lower().replace("normal_", "").replace("_", " ")
        if bare in t:
            out = out[out.Laundering_type.str.contains(typ, case=False, na=False)]
    if "last hour" in t or "past hour" in t:
        out = out[out.Date >= df.Date.max() - pd.Timedelta(hours=1)]
    elif "today" in t:
        out = out[out.Date == df.Date.max()]
    elif "this week" in t or "last week" in t:
        out = out[out.Date >= df.Date.max() - pd.Timedelta(days=7)]
    m = re.search(r"more than (\d+) transactions", t)
    if m and "sender" in t:
        n = int(m.group(1))
        counts = df.groupby("Sender_account").size()
        out = out[out.Sender_account.isin(counts[counts > n].index)]
    return out

if q:
    res = nl_to_query(q, f)
    st.write(f"Matched **{len(res):,}** transactions.")
    st.dataframe(res.head(200), use_container_width=True, height=300)
