import streamlit as st
import os
from utils import (
    apply_dark_theme, load_beat_summary, load_model_comparison,
    kpi_card, section_header, TIER_COLORS, TIER_LABELS, TIER_ICONS, ASSETS_DIR
)

st.set_page_config(
    page_title="Crime Hotspot DSS | Chicago",
    page_icon="🚔",
    layout="wide",
    initial_sidebar_state="expanded",
)
apply_dark_theme()

# ── Header ─────────────────────────────────────────────────────────────────────
st.markdown("""
<div style="padding:24px 0 8px 0">
    <div style="color:#58a6ff;font-size:0.8rem;letter-spacing:0.15em;text-transform:uppercase;margin-bottom:6px">
        Akademia WSB · MSc Data Science · Percival Mahwaya (41701)
    </div>
    <h1 style="color:#f0f6fc;font-size:2rem;font-weight:800;margin:0;line-height:1.2">
        🚔 Crime Hotspot Prediction
    </h1>
    <div style="color:#8b949e;font-size:1rem;margin-top:6px">
        Command Decision Support System — Chicago Police Beats 2019–2023
    </div>
</div>
<hr style="border:none;border-top:1px solid #30363d;margin:16px 0">
""", unsafe_allow_html=True)

# ── Ethical disclaimer ─────────────────────────────────────────────────────────
st.markdown("""
<div style="background:#0d2137;border:1px solid #1f6feb;border-left:4px solid #58a6ff;
            border-radius:6px;padding:14px 18px;margin-bottom:24px">
    <span style="color:#58a6ff;font-weight:700;font-size:0.85rem">⚖️ ETHICAL FRAMEWORK</span><br>
    <span style="color:#c9d1d9;font-size:0.85rem">
        This system predicts <strong>where and when</strong> crime is likely to occur —
        it does <strong>not</strong> predict or profile individuals.
        All recommendations support human decision-making and must be reviewed by a commanding officer before action.
    </span>
</div>
""", unsafe_allow_html=True)

# ── Load data ──────────────────────────────────────────────────────────────────
df = load_beat_summary()
mc = load_model_comparison()

# ── KPI cards ─────────────────────────────────────────────────────────────────
section_header("System Overview", "Key figures from the Chicago crime hotspot study (2019–2023)")
c1, c2, c3, c4, c5 = st.columns(5)
with c1: kpi_card("Police Beats Monitored", "275", "City of Chicago", "#58a6ff")
with c2: kpi_card("Crime Records Analysed", "1,165,354", "Jan 2019 – Dec 2023", "#3fb950")
with c3: kpi_card("Best Model AUC-ROC", "0.9663", "Random Forest", "#f78166")
with c4: kpi_card("Persistent Hotspot Beats", f"{(df.tier==1).sum()}", "Tier 1 — high priority", "#dc2626")
with c5: kpi_card("Study Period", "5 Years", "2019 · 2020 · 2021 · 2022 · 2023", "#8b949e")

st.markdown("<br>", unsafe_allow_html=True)

# ── Three-tier summary ─────────────────────────────────────────────────────────
section_header("Three-Tier Operational Model", "Resource allocation framework based on hotspot stability (thesis Table 6)")

col1, col2, col3 = st.columns(3)
tier_data = [
    (1, df[df.tier==1].shape[0], "34.2%", "Hotspot in all 5 years (stability = 1.0)",
     "High-density patrol", "Daily briefing required",
     "Priority resource allocation. These beats consistently generate the highest crime volumes."),
    (2, df[df.tier==2].shape[0], "30.2%", "Hotspot in 1–4 of 5 years (stability 0.2–0.8)",
     "Elevated patrol", "Weekly commander review",
     "Volatile beats. Includes COVID-19 displacement patterns. Requires regular reassessment."),
    (3, df[df.tier==3].shape[0], "35.6%", "Never a hotspot (stability = 0.0)",
     "Standard patrol", "Monthly review sufficient",
     "Consistently low-crime areas. Routine presence maintained. Resources freed for Tiers 1–2."),
]
for col, (tier, count, pct, stability_note, patrol, review, desc) in zip([col1, col2, col3], tier_data):
    color = TIER_COLORS[tier]
    with col:
        st.markdown(f"""
        <div style="background:#161b22;border:1px solid #30363d;border-top:4px solid {color};
                    border-radius:8px;padding:20px;height:100%">
            <div style="color:{color};font-size:1.8rem;font-weight:800">{TIER_ICONS[tier]} Tier {tier}</div>
            <div style="color:#f0f6fc;font-size:1.1rem;font-weight:700;margin:4px 0">{TIER_LABELS[tier]}</div>
            <div style="color:{color};font-size:2.2rem;font-weight:800;margin:8px 0">{count} <span style="font-size:1rem;color:#8b949e">beats ({pct})</span></div>
            <div style="color:#8b949e;font-size:0.78rem;margin-bottom:12px">{stability_note}</div>
            <hr style="border:none;border-top:1px solid #30363d;margin:10px 0">
            <div style="color:#f0f6fc;font-size:0.82rem;font-weight:600">{patrol}</div>
            <div style="color:#8b949e;font-size:0.78rem;margin-bottom:8px">{review}</div>
            <div style="color:#c9d1d9;font-size:0.8rem">{desc}</div>
        </div>
        """, unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ── Model comparison summary ───────────────────────────────────────────────────
section_header("Model Performance at a Glance", "Four classifiers evaluated on 233,071 held-out records")

cols = st.columns(4)
model_colors = ["#dc2626", "#f59e0b", "#3fb950", "#8b949e"]
for col, (model, row), color in zip(cols, mc.iterrows(), model_colors):
    with col:
        st.markdown(f"""
        <div style="background:#161b22;border:1px solid #30363d;border-left:3px solid {color};
                    border-radius:8px;padding:14px 16px">
            <div style="color:#8b949e;font-size:0.72rem;text-transform:uppercase;letter-spacing:0.05em">{model}</div>
            <div style="color:#f0f6fc;font-size:1.5rem;font-weight:700;margin:4px 0">
                {row['AUC-ROC']:.4f}
            </div>
            <div style="color:#8b949e;font-size:0.75rem">AUC-ROC</div>
            <div style="color:#c9d1d9;font-size:0.78rem;margin-top:6px">
                Acc {row['Accuracy']:.3f} · F1 {row['F1']:.3f}
            </div>
        </div>
        """, unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ── Context visual ─────────────────────────────────────────────────────────────
ctx_path = os.path.join(ASSETS_DIR, "context_visuals.png")
if os.path.exists(ctx_path):
    section_header("Dataset Context", "Annual crime volume, beat distribution, and top crime types (2019–2023)")
    st.image(ctx_path, use_container_width=True)

# ── Footer ─────────────────────────────────────────────────────────────────────
st.markdown("""
<hr style="border:none;border-top:1px solid #30363d;margin:32px 0 16px 0">
<div style="color:#8b949e;font-size:0.75rem;text-align:center">
    Applying Machine Learning to Crime Hotspot Prediction: A Decision Support Model for Public Safety Resource Allocation<br>
    Percival Mahwaya · 41701 · Akademia WSB · MSc Computer Science (Data Science) · Supervisor: dr Anna Wójcicka
</div>
""", unsafe_allow_html=True)
