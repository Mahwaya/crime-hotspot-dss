import streamlit as st
import folium
from streamlit_folium import st_folium
import pandas as pd
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils import (
    apply_dark_theme, load_beat_summary, load_geodata,
    section_header, tier_badge, TIER_COLORS, TIER_LABELS, TIER_ICONS, MODEL_COLS, MODEL_AUC
)

st.set_page_config(page_title="Beat Map | Crime Hotspot DSS", page_icon="🗺️", layout="wide")
apply_dark_theme()

st.markdown("<h2 style='color:#f0f6fc;margin-bottom:4px'>🗺️ Interactive Beat Risk Map</h2>", unsafe_allow_html=True)
st.markdown("<p style='color:#8b949e;margin-bottom:20px'>Click any beat to view its risk profile and patrol recommendation.</p>", unsafe_allow_html=True)

df  = load_beat_summary()
gdf = load_geodata()

# ── Sidebar controls ──────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### Map Controls")
    display_mode = st.radio("Colour beats by", ["Risk Score", "Tier Assignment"], index=0)
    selected_model = st.selectbox(
        "Model (risk score mode)",
        list(MODEL_COLS.keys()),
        index=0,
        disabled=(display_mode == "Tier Assignment"),
    )
    st.markdown(f"**AUC-ROC:** `{MODEL_AUC[selected_model]:.4f}`" if display_mode == "Risk Score" else "")
    st.markdown("---")
    tier_filter = st.multiselect(
        "Filter by tier",
        options=[1, 2, 3],
        default=[1, 2, 3],
        format_func=lambda t: f"{TIER_ICONS[t]} Tier {t} — {TIER_LABELS[t]}",
    )
    st.markdown("---")
    st.markdown("<div style='color:#8b949e;font-size:0.78rem'>⚖️ This map predicts WHERE / WHEN — not WHO.</div>", unsafe_allow_html=True)

# ── Filter ─────────────────────────────────────────────────────────────────────
df_filtered  = df[df["tier"].isin(tier_filter)]
gdf_filtered = gdf[gdf["beat_num"].isin(df_filtered["beat_num"])]

# ── Build Folium map ───────────────────────────────────────────────────────────
risk_col = MODEL_COLS[selected_model]
m = folium.Map(location=[41.878, -87.63], zoom_start=11, tiles="CartoDB dark_matter")

if display_mode == "Risk Score":
    folium.Choropleth(
        geo_data=gdf_filtered.__geo_interface__,
        data=df_filtered,
        columns=["beat_num", risk_col],
        key_on="feature.properties.beat_num",
        fill_color="YlOrRd",
        fill_opacity=0.75,
        line_opacity=0.25,
        line_color="#ffffff",
        nan_fill_color="#2d333b",
        legend_name=f"{selected_model} — Predicted Hotspot Risk Score",
    ).add_to(m)
else:
    tier_color_map = {1: "#dc2626", 2: "#f59e0b", 3: "#16a34a"}
    def style_tier(feature):
        tier = feature["properties"].get("tier", 3)
        return {
            "fillColor": tier_color_map.get(tier, "#8b949e"),
            "color": "#ffffff",
            "weight": 0.4,
            "fillOpacity": 0.72,
        }
    folium.GeoJson(
        gdf_filtered.__geo_interface__,
        style_function=style_tier,
    ).add_to(m)

# Tooltip overlay — gdf_filtered already carries all columns from the GeoJSON
tooltip_gdf = gdf_filtered.copy()
folium.GeoJson(
    tooltip_gdf.__geo_interface__,
    style_function=lambda x: {"fillOpacity": 0, "color": "transparent", "weight": 0},
    tooltip=folium.GeoJsonTooltip(
        fields=["beat_num", "tier_label", risk_col, "stability", "total_crimes", "patrol_rec"],
        aliases=["Beat", "Tier", f"{selected_model} Risk", "Stability", "Total Crimes (2019–23)", "Patrol Rec"],
        localize=True,
        sticky=True,
        style="background-color:#161b22;color:#e6edf3;font-size:12px;border:1px solid #30363d;border-radius:4px;padding:6px",
    ),
    highlight_function=lambda x: {"fillOpacity": 0.3, "fillColor": "#58a6ff", "color": "#58a6ff", "weight": 2},
).add_to(m)

# ── Render map + capture click ─────────────────────────────────────────────────
col_map, col_detail = st.columns([2, 1])

with col_map:
    map_data = st_folium(m, width=None, height=600, returned_objects=["last_object_clicked_tooltip"])

with col_detail:
    section_header("Beat Detail Panel", "Click a beat on the map")

    clicked = map_data.get("last_object_clicked_tooltip") if map_data else None

    if clicked and "Beat" in str(clicked):
        try:
            beat_num = int(clicked.get("Beat", 0))
            row = df[df["beat_num"] == beat_num]
            if not row.empty:
                r = row.iloc[0]
                tier = int(r["tier"])
                color = TIER_COLORS[tier]
                st.markdown(f"""
                <div style="background:#161b22;border:1px solid #30363d;border-top:4px solid {color};
                            border-radius:8px;padding:18px">
                    <div style="color:{color};font-size:1.5rem;font-weight:800">Beat {beat_num}</div>
                    <div style="margin:8px 0">{tier_badge(tier)}</div>
                    <hr style="border:none;border-top:1px solid #30363d;margin:12px 0">
                    <table style="width:100%;color:#c9d1d9;font-size:0.82rem;border-collapse:collapse">
                        <tr><td style="padding:4px 0;color:#8b949e">Stability</td>
                            <td style="padding:4px 0;text-align:right;font-weight:600">{r['stability']:.2f}</td></tr>
                        <tr><td style="padding:4px 0;color:#8b949e">Total Crimes</td>
                            <td style="padding:4px 0;text-align:right;font-weight:600">{int(r['total_crimes']):,}</td></tr>
                        <tr><td style="padding:4px 0;color:#8b949e">RF Risk</td>
                            <td style="padding:4px 0;text-align:right;font-weight:600">{r['rf_risk']:.4f}</td></tr>
                        <tr><td style="padding:4px 0;color:#8b949e">KNN Risk</td>
                            <td style="padding:4px 0;text-align:right;font-weight:600">{r['knn_risk']:.4f}</td></tr>
                        <tr><td style="padding:4px 0;color:#8b949e">SVM Risk</td>
                            <td style="padding:4px 0;text-align:right;font-weight:600">{r['svm_risk']:.4f}</td></tr>
                        <tr><td style="padding:4px 0;color:#8b949e">LR Risk</td>
                            <td style="padding:4px 0;text-align:right;font-weight:600">{r['lr_risk']:.4f}</td></tr>
                        <tr><td style="padding:4px 0;color:#8b949e">Latitude</td>
                            <td style="padding:4px 0;text-align:right">{r['lat']:.5f}</td></tr>
                        <tr><td style="padding:4px 0;color:#8b949e">Longitude</td>
                            <td style="padding:4px 0;text-align:right">{r['lon']:.5f}</td></tr>
                    </table>
                    <hr style="border:none;border-top:1px solid #30363d;margin:12px 0">
                    <div style="color:#8b949e;font-size:0.72rem;text-transform:uppercase;letter-spacing:0.05em">Patrol Recommendation</div>
                    <div style="color:{color};font-size:0.85rem;font-weight:600;margin-top:4px">{r['patrol_rec']}</div>
                </div>
                """, unsafe_allow_html=True)
        except Exception:
            pass
    else:
        st.markdown("""
        <div style="background:#161b22;border:1px solid #30363d;border-radius:8px;
                    padding:40px 20px;text-align:center;color:#8b949e">
            <div style="font-size:2rem">🖱️</div>
            <div style="margin-top:8px;font-size:0.85rem">Click any beat on the map<br>to see its full risk profile</div>
        </div>
        """, unsafe_allow_html=True)

# ── Legend (tier mode) ─────────────────────────────────────────────────────────
if display_mode == "Tier Assignment":
    st.markdown("<br>", unsafe_allow_html=True)
    section_header("Tier Legend")
    lc1, lc2, lc3 = st.columns(3)
    for col, tier in zip([lc1, lc2, lc3], [1, 2, 3]):
        count = df_filtered[df_filtered["tier"] == tier].shape[0]
        color = TIER_COLORS[tier]
        with col:
            st.markdown(f"""
            <div style="background:{color}22;border:1px solid {color};border-radius:6px;
                        padding:10px 14px;display:flex;align-items:center;gap:10px">
                <span style="font-size:1.2rem">{TIER_ICONS[tier]}</span>
                <div>
                    <div style="color:{color};font-weight:700;font-size:0.85rem">Tier {tier} — {TIER_LABELS[tier]}</div>
                    <div style="color:#8b949e;font-size:0.75rem">{count} beats shown</div>
                </div>
            </div>
            """, unsafe_allow_html=True)
