import streamlit as st
import plotly.graph_objects as go
import pandas as pd
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils import apply_dark_theme, load_model_comparison, section_header, ASSETS_DIR

st.set_page_config(page_title="Model Performance | Crime Hotspot DSS", page_icon="📊", layout="wide")
apply_dark_theme()

st.markdown("<h2 style='color:#f0f6fc;margin-bottom:4px'>📊 Model Performance</h2>", unsafe_allow_html=True)
st.markdown("<p style='color:#8b949e;margin-bottom:20px'>Comparative evaluation of four classifiers on 233,071 held-out test records.</p>", unsafe_allow_html=True)

mc = load_model_comparison()
MODEL_COLORS = {
    "Random Forest":       "#dc2626",
    "KNN":                 "#f59e0b",
    "SVM":                 "#3fb950",
    "Logistic Regression": "#8b949e",
}

# ── Interactive comparison table ───────────────────────────────────────────────
section_header("Full Metrics Comparison", "10 evaluation metrics across all 4 models (thesis Section 4.5)")

metric_cols = [c for c in mc.columns if c != "Train Time (s)"]
fig_table = go.Figure(data=[go.Table(
    header=dict(
        values=["Model"] + metric_cols,
        fill_color="#161b22",
        font=dict(color="#f0f6fc", size=11),
        line_color="#30363d",
        align="left",
    ),
    cells=dict(
        values=[mc.index.tolist()] + [mc[c].round(4).tolist() for c in metric_cols],
        fill_color=[
            ["#1f2937" if i % 2 == 0 else "#161b22" for i in range(len(mc))]
        ] * (len(metric_cols) + 1),
        font=dict(color="#c9d1d9", size=11),
        line_color="#30363d",
        align="left",
    ),
)])
fig_table.update_layout(
    paper_bgcolor="#0d1117", margin=dict(t=10, b=10, l=0, r=0), height=200
)
st.plotly_chart(fig_table, use_container_width=True)

# ── AUC-ROC bar chart ──────────────────────────────────────────────────────────
section_header("AUC-ROC Comparison")
col_bar, col_radar = st.columns(2)

with col_bar:
    fig_bar = go.Figure()
    for model in mc.index:
        fig_bar.add_trace(go.Bar(
            x=[model], y=[mc.loc[model, "AUC-ROC"]],
            marker_color=MODEL_COLORS.get(model, "#8b949e"),
            text=[f"{mc.loc[model, 'AUC-ROC']:.4f}"],
            textposition="outside",
            textfont=dict(color="#c9d1d9"),
            name=model,
        ))
    fig_bar.add_hline(y=0.5, line_dash="dash", line_color="#8b949e",
                      annotation_text="Random baseline (0.50)", annotation_font_color="#8b949e")
    fig_bar.update_layout(
        paper_bgcolor="#0d1117", plot_bgcolor="#0d1117", font_color="#c9d1d9",
        showlegend=False, yaxis=dict(range=[0, 1.05], gridcolor="#21262d"),
        xaxis=dict(gridcolor="#21262d"), margin=dict(t=20, b=10), height=320,
    )
    st.plotly_chart(fig_bar, use_container_width=True)

with col_radar:
    metrics_radar = ["Accuracy", "Precision", "Recall", "F1", "AUC-ROC"]
    fig_radar = go.Figure()
    for model in mc.index:
        vals = [mc.loc[model, m] for m in metrics_radar]
        vals += [vals[0]]
        fig_radar.add_trace(go.Scatterpolar(
            r=vals, theta=metrics_radar + [metrics_radar[0]],
            fill="toself", name=model,
            line_color=MODEL_COLORS.get(model, "#8b949e"),
            fillcolor=MODEL_COLORS.get(model, "#8b949e"),
            opacity=0.25,
        ))
    fig_radar.update_layout(
        polar=dict(
            bgcolor="#161b22",
            radialaxis=dict(visible=True, range=[0, 1], color="#8b949e", gridcolor="#30363d"),
            angularaxis=dict(color="#c9d1d9"),
        ),
        paper_bgcolor="#0d1117", font_color="#c9d1d9",
        legend=dict(bgcolor="#161b22", bordercolor="#30363d"),
        margin=dict(t=20, b=10), height=320,
    )
    st.plotly_chart(fig_radar, use_container_width=True)

# ── ROC + PR curves ────────────────────────────────────────────────────────────
section_header("ROC and Precision-Recall Curves", "Evaluated on the original (non-SMOTE) test set distribution")
roc_path = os.path.join(ASSETS_DIR, "roc_pr_curves.png")
if os.path.exists(roc_path):
    st.image(roc_path, use_container_width=True)

# ── Confusion matrices ─────────────────────────────────────────────────────────
section_header("Confusion Matrices", "All 4 models on 233,071 held-out records")
cm_path = os.path.join(ASSETS_DIR, "confusion_matrices.png")
if os.path.exists(cm_path):
    st.image(cm_path, use_container_width=True)

# ── Per-class F1 ───────────────────────────────────────────────────────────────
section_header("Per-Class F1 Scores")
f1_path = os.path.join(ASSETS_DIR, "per_class_f1.png")
if os.path.exists(f1_path):
    st.image(f1_path, use_container_width=True)

# ── Training time callout ──────────────────────────────────────────────────────
if "Train Time (s)" in mc.columns:
    st.markdown("<br>", unsafe_allow_html=True)
    section_header("Computational Cost", "Training time — relevant for operational deployment feasibility")
    tc = st.columns(4)
    for col, (model, row) in zip(tc, mc.iterrows()):
        secs = row["Train Time (s)"]
        mins = secs / 60
        color = MODEL_COLORS.get(model, "#8b949e")
        with col:
            st.markdown(f"""
            <div style="background:#161b22;border:1px solid #30363d;border-left:3px solid {color};
                        border-radius:6px;padding:12px 14px">
                <div style="color:#8b949e;font-size:0.72rem;text-transform:uppercase">{model}</div>
                <div style="color:#f0f6fc;font-size:1.3rem;font-weight:700">{secs:.1f}s</div>
                <div style="color:#8b949e;font-size:0.75rem">{mins:.1f} minutes</div>
            </div>
            """, unsafe_allow_html=True)
