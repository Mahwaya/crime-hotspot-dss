import streamlit as st
import pandas as pd
import plotly.express as px
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils import (
    apply_dark_theme, load_beat_summary, section_header,
    tier_badge, TIER_COLORS, TIER_LABELS, TIER_ICONS
)

st.set_page_config(page_title="Resource Allocation | Crime Hotspot DSS", page_icon="📋", layout="wide")
apply_dark_theme()

st.markdown("<h2 style='color:#f0f6fc;margin-bottom:4px'>📋 Resource Allocation Panel</h2>", unsafe_allow_html=True)
st.markdown("<p style='color:#8b949e;margin-bottom:20px'>Three-tier operational model — beat-level patrol assignments and downloadable commander report.</p>", unsafe_allow_html=True)

df = load_beat_summary()

# ── Sidebar filters ────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### Filters")
    tier_filter = st.multiselect(
        "Show tiers",
        options=[1, 2, 3],
        default=[1, 2, 3],
        format_func=lambda t: f"{TIER_ICONS[t]} Tier {t} — {TIER_LABELS[t]}",
    )
    sort_by = st.selectbox("Sort by", ["rf_risk", "total_crimes", "stability", "beat_num"],
                           format_func=lambda x: {
                               "rf_risk": "RF Risk Score", "total_crimes": "Total Crimes",
                               "stability": "Stability", "beat_num": "Beat Number"
                           }[x])
    st.markdown("---")
    st.markdown("<div style='color:#8b949e;font-size:0.78rem'>All recommendations are decision-support only. Final allocation decisions rest with the commanding officer.</div>",
                unsafe_allow_html=True)

df_view = df[df["tier"].isin(tier_filter)].sort_values(sort_by, ascending=False).copy()

# ── Summary cards ──────────────────────────────────────────────────────────────
section_header("Operational Summary", "Based on 2019–2023 crime data and Random Forest hotspot predictions")
c1, c2, c3, c4 = st.columns(4)
with c1:
    n = df_view[df_view["tier"]==1].shape[0] if 1 in tier_filter else 0
    st.markdown(f"""<div style="background:#3b0000;border:1px solid #dc2626;border-radius:8px;padding:14px 18px">
        <div style="color:#dc2626;font-size:1.6rem;font-weight:800">{n}</div>
        <div style="color:#fca5a5;font-size:0.8rem">Tier 1 — Persistent Hotspot</div>
        <div style="color:#8b949e;font-size:0.72rem">High-density patrol required</div></div>""", unsafe_allow_html=True)
with c2:
    n = df_view[df_view["tier"]==2].shape[0] if 2 in tier_filter else 0
    st.markdown(f"""<div style="background:#3b1a00;border:1px solid #f59e0b;border-radius:8px;padding:14px 18px">
        <div style="color:#f59e0b;font-size:1.6rem;font-weight:800">{n}</div>
        <div style="color:#fcd34d;font-size:0.8rem">Tier 2 — Transitional</div>
        <div style="color:#8b949e;font-size:0.72rem">Elevated patrol required</div></div>""", unsafe_allow_html=True)
with c3:
    n = df_view[df_view["tier"]==3].shape[0] if 3 in tier_filter else 0
    st.markdown(f"""<div style="background:#002b0f;border:1px solid #16a34a;border-radius:8px;padding:14px 18px">
        <div style="color:#16a34a;font-size:1.6rem;font-weight:800">{n}</div>
        <div style="color:#86efac;font-size:0.8rem">Tier 3 — Non-Hotspot</div>
        <div style="color:#8b949e;font-size:0.72rem">Standard patrol</div></div>""", unsafe_allow_html=True)
with c4:
    total_crimes = df_view["total_crimes"].sum()
    st.markdown(f"""<div style="background:#161b22;border:1px solid #30363d;border-radius:8px;padding:14px 18px">
        <div style="color:#58a6ff;font-size:1.6rem;font-weight:800">{total_crimes:,}</div>
        <div style="color:#c9d1d9;font-size:0.8rem">Total Crimes (filtered)</div>
        <div style="color:#8b949e;font-size:0.72rem">2019–2023 cumulative</div></div>""", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ── Risk distribution chart ────────────────────────────────────────────────────
section_header("RF Risk Score Distribution by Tier")
fig = px.box(
    df_view, x="tier_label", y="rf_risk", color="tier_label",
    color_discrete_map={
        "Persistent Hotspot": "#dc2626",
        "Transitional":       "#f59e0b",
        "Non-Hotspot":        "#16a34a",
    },
    labels={"tier_label": "Tier", "rf_risk": "Random Forest Risk Score"},
    points="all",
)
fig.update_layout(
    paper_bgcolor="#0d1117", plot_bgcolor="#0d1117",
    font_color="#c9d1d9", showlegend=False,
    xaxis=dict(gridcolor="#21262d"), yaxis=dict(gridcolor="#21262d"),
    margin=dict(t=20, b=20, l=20, r=20), height=320,
)
st.plotly_chart(fig, use_container_width=True)

# ── Beat assignment table ──────────────────────────────────────────────────────
section_header("Beat Assignment Table", f"Showing {len(df_view)} of 275 beats — sorted by {sort_by}")

display_df = df_view[["beat_num", "tier", "tier_label", "stability", "total_crimes",
                        "rf_risk", "patrol_rec"]].copy()
display_df.columns = ["Beat", "Tier", "Tier Label", "Stability", "Total Crimes",
                       "RF Risk Score", "Patrol Recommendation"]
display_df["Stability"] = display_df["Stability"].map("{:.2f}".format)
display_df["RF Risk Score"] = display_df["RF Risk Score"].map("{:.4f}".format)
display_df["Total Crimes"] = display_df["Total Crimes"].map("{:,.0f}".format)

st.dataframe(
    display_df,
    use_container_width=True,
    hide_index=True,
    height=420,
    column_config={
        "Tier": st.column_config.NumberColumn(width="small"),
        "Beat": st.column_config.NumberColumn(width="small"),
    }
)

# ── Download ───────────────────────────────────────────────────────────────────
csv_export = df_view[["beat_num", "tier", "tier_label", "stability",
                        "total_crimes", "rf_risk", "knn_risk", "svm_risk",
                        "lr_risk", "patrol_rec", "lat", "lon"]].to_csv(index=False).encode("utf-8")
st.download_button(
    label="⬇️  Download Commander Report (CSV)",
    data=csv_export,
    file_name="chicago_beat_patrol_assignments.csv",
    mime="text/csv",
    use_container_width=True,
)
