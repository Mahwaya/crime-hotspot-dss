import streamlit as st
import pandas as pd
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils import apply_dark_theme, load_beat_summary, section_header, TIER_COLORS, ASSETS_DIR
import plotly.express as px
import plotly.graph_objects as go

st.set_page_config(page_title="Explainability | Crime Hotspot DSS", page_icon="🔍", layout="wide")
apply_dark_theme()

st.markdown("<h2 style='color:#f0f6fc;margin-bottom:4px'>🔍 Explainability & Stability Analysis</h2>", unsafe_allow_html=True)
st.markdown("<p style='color:#8b949e;margin-bottom:20px'>Feature importance, model calibration, and temporal hotspot stability — thesis Sections 4.6 and 4.7.</p>", unsafe_allow_html=True)

df = load_beat_summary()

# ── Feature importance ─────────────────────────────────────────────────────────
section_header("Feature Importance — Random Forest", "Gini (impurity-based) vs Permutation importance (thesis Section 4.7)")
fi_path = os.path.join(ASSETS_DIR, "feature_importance.png")
if os.path.exists(fi_path):
    st.image(fi_path, use_container_width=True)

# Key finding callout
st.markdown("""
<div style="background:#0d2137;border:1px solid #1f6feb;border-left:4px solid #58a6ff;
            border-radius:6px;padding:14px 18px;margin:12px 0">
    <span style="color:#58a6ff;font-weight:700;font-size:0.85rem">📌 Key Finding</span><br>
    <span style="color:#c9d1d9;font-size:0.85rem">
        Three spatial features dominate: <strong>Latitude (45.19%)</strong>, <strong>Longitude (30.33%)</strong>,
        and <strong>District (23.84%)</strong> — together accounting for 99.36% of Gini importance.
        This confirms that <em>where</em> a crime occurs is overwhelmingly more predictive than <em>when</em> or <em>what type</em>.
        The ethical implication: the model learns geography, not individual behaviour.
    </span>
</div>
""", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ── Calibration curves ─────────────────────────────────────────────────────────
section_header("Calibration Curves", "Are predicted risk probabilities trustworthy? (thesis Section 4.5)")
cal_path = os.path.join(ASSETS_DIR, "calibration_curves.png")
if os.path.exists(cal_path):
    st.image(cal_path, use_container_width=True)

st.markdown("""
<div style="background:#0d2137;border:1px solid #1f6feb;border-left:4px solid #58a6ff;
            border-radius:6px;padding:14px 18px;margin:12px 0">
    <span style="color:#58a6ff;font-weight:700;font-size:0.85rem">📌 Why This Matters for Commanders</span><br>
    <span style="color:#c9d1d9;font-size:0.85rem">
        A well-calibrated model means the risk scores on the beat map are interpretable as probabilities —
        a beat with risk score 0.80 should be a hotspot approximately 80% of the time.
        Poorly calibrated models rank areas correctly but whose probability values cannot be trusted.
    </span>
</div>
""", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ── Hotspot stability chart (image) ───────────────────────────────────────────
section_header("Hotspot Stability Analysis", "Temporal consistency of beat classifications 2019–2023 (thesis Section 4.6)")
hs_path = os.path.join(ASSETS_DIR, "hotspot_stability.png")
if os.path.exists(hs_path):
    st.image(hs_path, use_container_width=True)

# ── Interactive stability breakdown ───────────────────────────────────────────
section_header("Interactive Stability Breakdown", "Drill into the data behind the stability chart")

col1, col2 = st.columns(2)

with col1:
    stability_counts = df.groupby("stability").size().reset_index(name="beats")
    stability_counts["stability_label"] = stability_counts["stability"].map({
        0.0: "0.0 — Never hotspot",
        0.2: "0.2 — 1 of 5 years",
        0.4: "0.4 — 2 of 5 years",
        0.6: "0.6 — 3 of 5 years",
        0.8: "0.8 — 4 of 5 years",
        1.0: "1.0 — Always hotspot",
    }).fillna(stability_counts["stability"].astype(str))

    def bar_color(s):
        if s == 1.0:   return "#dc2626"
        elif s >= 0.6: return "#f59e0b"
        elif s >= 0.2: return "#fbbf24"
        else:          return "#16a34a"

    stability_counts["color"] = stability_counts["stability"].apply(bar_color)
    fig_stab = go.Figure()
    fig_stab.add_trace(go.Bar(
        x=stability_counts["stability_label"],
        y=stability_counts["beats"],
        marker_color=stability_counts["color"],
        text=stability_counts["beats"],
        textposition="outside",
        textfont=dict(color="#c9d1d9"),
    ))
    fig_stab.update_layout(
        paper_bgcolor="#0d1117", plot_bgcolor="#0d1117", font_color="#c9d1d9",
        xaxis=dict(tickangle=-30, gridcolor="#21262d"),
        yaxis=dict(gridcolor="#21262d", title="Number of beats"),
        margin=dict(t=20, b=60), height=340, showlegend=False,
    )
    st.plotly_chart(fig_stab, use_container_width=True)

with col2:
    tier_crime = df.groupby("tier_label")["total_crimes"].agg(["sum", "mean", "count"]).reset_index()
    tier_crime.columns = ["Tier", "Total Crimes", "Avg per Beat", "Beat Count"]
    tier_crime["Avg per Beat"] = tier_crime["Avg per Beat"].round(0).astype(int)
    tier_crime["Total Crimes"] = tier_crime["Total Crimes"].astype(int)
    colors = {"Persistent Hotspot": "#dc2626", "Transitional": "#f59e0b", "Non-Hotspot": "#16a34a"}
    fig_pie = px.pie(
        tier_crime, names="Tier", values="Total Crimes",
        color="Tier", color_discrete_map=colors,
        title="Share of Total Crimes by Tier (2019–2023)",
    )
    fig_pie.update_layout(
        paper_bgcolor="#0d1117", font_color="#c9d1d9",
        legend=dict(bgcolor="#161b22", bordercolor="#30363d"),
        margin=dict(t=40, b=10), height=340,
    )
    fig_pie.update_traces(textinfo="percent+label", hole=0.4)
    st.plotly_chart(fig_pie, use_container_width=True)

# ── Cross-validation results ───────────────────────────────────────────────────
section_header("5-Fold Cross-Validation — Random Forest", "Stability of generalisation performance (thesis Section 3.7)")
cv_data = {
    "Metric":       ["F1",     "AUC-ROC", "Precision", "Recall"],
    "CV Mean":      [0.9074,   0.9696,    0.9691,      0.8531],
    "CV Std (±)":   [0.0008,   0.0008,    0.0011,      0.0015],
    "Train Mean":   [0.9080,   0.9703,    0.9698,      0.8537],
    "Gap":          [0.0006,   0.0007,    0.0007,      0.0006],
    "Status":       ["✅ Stable", "✅ Stable", "✅ Stable", "✅ Stable"],
}
cv_df = pd.DataFrame(cv_data)
st.dataframe(cv_df, use_container_width=True, hide_index=True)

st.markdown("""
<div style="background:#002b0f;border:1px solid #16a34a;border-left:4px solid #3fb950;
            border-radius:6px;padding:14px 18px;margin:12px 0">
    <span style="color:#3fb950;font-weight:700;font-size:0.85rem">✅ Generalisation Confirmed</span><br>
    <span style="color:#c9d1d9;font-size:0.85rem">
        The train-test gap across all metrics is less than 0.001 — indicating no overfitting.
        The model generalises reliably to unseen data and is not memorising the training set.
    </span>
</div>
""", unsafe_allow_html=True)
