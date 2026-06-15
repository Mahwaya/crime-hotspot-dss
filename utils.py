import os
import pandas as pd
import geopandas as gpd
import streamlit as st

BASE       = os.path.dirname(os.path.abspath(__file__))
DATA_DIR   = os.path.join(BASE, "data")
ASSETS_DIR = os.path.join(BASE, "assets")

TIER_COLORS = {1: "#dc2626", 2: "#f59e0b", 3: "#16a34a"}
TIER_BG     = {1: "#3b0000", 2: "#3b1a00", 3: "#002b0f"}
TIER_LABELS = {1: "Persistent Hotspot", 2: "Transitional", 3: "Non-Hotspot"}
TIER_ICONS  = {1: "🔴", 2: "🟡", 3: "🟢"}

MODEL_COLS = {
    "Random Forest":       "rf_risk",
    "KNN":                 "knn_risk",
    "SVM":                 "svm_risk",
    "Logistic Regression": "lr_risk",
}
MODEL_AUC = {
    "Random Forest":       0.9663,
    "KNN":                 0.8666,
    "SVM":                 0.7724,
    "Logistic Regression": 0.6538,
}

@st.cache_data
def load_beat_summary():
    return pd.read_csv(os.path.join(DATA_DIR, "beat_summary.csv"), encoding="utf-8")

@st.cache_data
def load_geodata():
    return gpd.read_file(os.path.join(DATA_DIR, "beats_voronoi.geojson"))

@st.cache_data
def load_model_comparison():
    return pd.read_csv(os.path.join(DATA_DIR, "model_comparison.csv"), index_col=0)

def apply_dark_theme():
    st.markdown("""
    <style>
    /* Base */
    html, body, [data-testid="stAppViewContainer"] {
        background-color: #0d1117;
        color: #e6edf3;
    }
    [data-testid="stSidebar"] {
        background-color: #161b22;
        border-right: 1px solid #30363d;
    }
    [data-testid="stSidebar"] * { color: #e6edf3 !important; }
    h1, h2, h3, h4 { color: #f0f6fc !important; }
    [data-testid="stMetricLabel"]  { color: #8b949e !important; font-size: 0.78rem !important; }
    [data-testid="stMetricValue"]  { color: #f0f6fc !important; font-size: 1.6rem !important; font-weight: 700 !important; }
    [data-testid="stMetricDelta"]  { color: #3fb950 !important; }
    div[data-testid="stHorizontalBlock"] > div { gap: 0.5rem; }
    [data-testid="stDataFrame"] { background: #161b22; }
    /* Tabs */
    button[data-baseweb="tab"] { color: #8b949e !important; background: transparent !important; }
    button[data-baseweb="tab"][aria-selected="true"] { color: #58a6ff !important; border-bottom-color: #58a6ff !important; }
    /* Selectbox / radio */
    div[data-baseweb="select"] * { background-color: #161b22 !important; color: #e6edf3 !important; }
    /* Scrollbar */
    ::-webkit-scrollbar { width: 6px; }
    ::-webkit-scrollbar-track { background: #0d1117; }
    ::-webkit-scrollbar-thumb { background: #30363d; border-radius: 3px; }
    </style>
    """, unsafe_allow_html=True)

def kpi_card(label, value, sub="", color="#58a6ff"):
    st.markdown(f"""
    <div style="background:#161b22;border:1px solid #30363d;border-top:3px solid {color};
                border-radius:8px;padding:16px 20px;margin-bottom:4px;">
        <div style="color:#8b949e;font-size:0.75rem;letter-spacing:0.05em;text-transform:uppercase">{label}</div>
        <div style="color:#f0f6fc;font-size:1.7rem;font-weight:700;margin:4px 0">{value}</div>
        <div style="color:#8b949e;font-size:0.78rem">{sub}</div>
    </div>
    """, unsafe_allow_html=True)

def tier_badge(tier):
    color = TIER_COLORS[tier]
    label = TIER_LABELS[tier]
    return f'<span style="background:{color}22;color:{color};border:1px solid {color};border-radius:4px;padding:2px 8px;font-size:0.78rem;font-weight:600">{label}</span>'

def section_header(title, subtitle=""):
    st.markdown(f"""
    <div style="border-left:3px solid #58a6ff;padding-left:12px;margin:24px 0 16px 0">
        <div style="color:#f0f6fc;font-size:1.1rem;font-weight:700">{title}</div>
        {"<div style='color:#8b949e;font-size:0.82rem;margin-top:2px'>" + subtitle + "</div>" if subtitle else ""}
    </div>
    """, unsafe_allow_html=True)
