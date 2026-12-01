"""
app.py — Streamlit Dashboard (v2 · "Glass-3D" UI)
Adaptive Escalation Framework for Intent-Aware AI-Native Network Slicing in 6G Healthcare Networks

What changed vs v1
  • Professional dark "glass" UI with 3D-tilt KPI cards and an animated CSS-3D slice stack (no external assets)
  • New "3D Insight Lab" tab: escalation decision surface, telemetry point-cloud, strategy Pareto (Plotly 3D)
  • Live tab runs in an st.fragment (no more full-script rerun + sleep every second)
  • Strategy comparison is simulated offline with a fixed seed — v1 called the real Groq API
    up to 50x on *every* rerun (run_escalation -> invoke_llm)
  • Anomaly score now reacts to the traffic slider; slider default τ comes from optimal_threshold.json
  • Failure-injection buttons no longer crash the app when the MQTT broker is down
"""

import html
import json
import re
import time
import zlib

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ── Page config (must be first Streamlit call) ─────────────────────────────
st.set_page_config(
    page_title="Adaptive Escalation 6G",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)

from config import (  # noqa: E402
    LSTM_MODEL_PATH, ISO_FOREST_PATH, SCALER_PATH, THRESHOLD_PATH,
    DEFAULT_THRESHOLD, DEFAULT_DEVICE, DEFAULT_TRAFFIC,
    DEFAULT_PRED_WIN, DEFAULT_EMERGENCY, QOS_PROFILES, SEQ_LEN, GROQ_MODEL,
    GROQ_API_KEY, W_ERROR, W_ANOMALY, W_QOS, NETWORK_CAPACITY_MBPS, CONGESTION_RATIO,
)
from modules.predictor          import load_lstm, predict_horizon          # noqa: E402
from modules.anomaly_detector   import (                                   # noqa: E402
    load_isolation_forest, get_anomaly_score, batch_scores, batch_labels,
)
from modules.confidence         import normalise_error, confidence_score, escalation_score  # noqa: E402
from modules.intent             import get_qos_profile, compute_qos_risk   # noqa: E402
from modules.qos                import compute_qos, default_slice          # noqa: E402
from modules.resource_allocator import allocate_resources                  # noqa: E402
from modules.optimizer          import compare_strategies, compute_cost, energy_model  # noqa: E402
from modules.preprocessing      import (                                   # noqa: E402
    generate_dataset, clean_data, engineer_features, scale_features, FEATURE_COLS,
)
from modules.sim_state          import sim_state                           # noqa: E402
from modules.mqtt_subscriber    import start as start_subscriber           # noqa: E402


# ══════════════════════════════════════════════════════════════════════════════
# DESIGN SYSTEM  (CSS + small HTML helpers)
# ══════════════════════════════════════════════════════════════════════════════

FONT = "Inter, 'Segoe UI', system-ui, -apple-system, sans-serif"

C = {
    "cyan":   "#22d3ee",
    "blue":   "#38bdf8",
    "violet": "#a78bfa",
    "pink":   "#f472b6",
    "green":  "#34d399",
    "amber":  "#fbbf24",
    "orange": "#fb923c",
    "red":    "#f87171",
    "slate":  "#94a3b8",
}

PRIORITY_COLOR = {"Critical": C["red"], "High": C["orange"], "Medium": C["amber"], "Low": C["green"]}

DEVICE_COLORS = {
    "Remote Surgery":      "#f472b6",
    "ICU Monitoring":      "#38bdf8",
    "Emergency Ambulance": "#fb923c",
    "Wearable Devices":    "#34d399",
}

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@500;600;700;800&family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400;500&display=swap');

:root{
  --bg:#060a14; --panel:rgba(15,23,42,.62); --panel-2:rgba(30,41,59,.55);
  --line:rgba(148,163,184,.16); --txt:#e2e8f0; --muted:#94a3b8;
  --cyan:#22d3ee; --violet:#a78bfa; --pink:#f472b6;
}

/* Typography: Plus Jakarta Sans = display/numbers · Inter = UI text · JetBrains Mono = data */
html, body, .stApp, .stApp p, .stApp li, .stApp label, .stApp input, .stApp textarea, .stApp button,
.stApp [data-baseweb], .stApp div[data-testid="stMarkdownContainer"], .stApp span:not([data-testid="stIconMaterial"]){
  font-family:'Inter','Segoe UI',system-ui,-apple-system,sans-serif;
  font-feature-settings:'cv11','ss01'; -webkit-font-smoothing:antialiased; text-rendering:optimizeLegibility;
}
.stApp{ font-size:15px; line-height:1.55; color:var(--txt); }
.stApp h1,.stApp h2,.stApp h3,.stApp h4,.hero h1,.kpi-val,.sec span,.brand-name,.banner .b-title,
.slice-card .n,.step .t,.eyebrow,.side-h,.kpi-label{ font-family:'Plus Jakarta Sans','Inter',system-ui,sans-serif !important; }
.kpi-val,.mini .v,.step .d,.slice-card .u{ font-variant-numeric:tabular-nums; }
section[data-testid="stSidebar"] label p{ font-size:13px; font-weight:600; color:#cbd5e1; letter-spacing:.01em; }
.stCaption, [data-testid="stCaptionContainer"]{ color:var(--muted); font-size:12.5px; }
div[data-testid="stVerticalBlock"]{ gap:1.1rem; }
.stApp{
  background:
    radial-gradient(1100px 600px at 8% -10%, rgba(34,211,238,.14), transparent 60%),
    radial-gradient(900px 600px at 100% 0%, rgba(167,139,250,.14), transparent 55%),
    radial-gradient(800px 500px at 50% 110%, rgba(244,114,182,.08), transparent 60%),
    var(--bg);
  background-attachment: fixed;
}
.stApp::before{
  content:""; position:fixed; inset:0; pointer-events:none; z-index:0; opacity:.5;
  background-image:
    linear-gradient(rgba(148,163,184,.045) 1px, transparent 1px),
    linear-gradient(90deg, rgba(148,163,184,.045) 1px, transparent 1px);
  background-size:44px 44px;
  mask-image:radial-gradient(ellipse at 50% 20%, #000 30%, transparent 75%);
  -webkit-mask-image:radial-gradient(ellipse at 50% 20%, #000 30%, transparent 75%);
}
#MainMenu, footer { visibility:hidden; }
header[data-testid="stHeader"]{ background:transparent; }
.block-container{ padding-top:1.4rem; padding-bottom:3rem; max-width:1500px; }

/* ── Sidebar ───────────────────────────────────────────────────────────── */
section[data-testid="stSidebar"]{
  background:linear-gradient(180deg, rgba(10,16,32,.96), rgba(8,12,24,.98));
  border-right:1px solid var(--line);
}
.brand{ display:flex; gap:12px; align-items:center; padding:6px 0 14px; }
.brand-logo{
  width:44px; height:44px; border-radius:14px; display:grid; place-items:center; font-size:22px;
  background:linear-gradient(135deg,#22d3ee,#a78bfa);
  box-shadow:0 10px 24px rgba(34,211,238,.28), inset 0 1px 0 rgba(255,255,255,.35);
  transform:perspective(300px) rotateY(-14deg) rotateX(8deg);
}
.brand-name{ font-weight:800; letter-spacing:.2px; color:#f1f5f9; line-height:1.1; }
.brand-sub{ font-size:11px; color:var(--muted); letter-spacing:.14em; text-transform:uppercase; }
.side-h{ font-size:11px; letter-spacing:.14em; text-transform:uppercase; color:var(--muted); margin:14px 0 8px; font-weight:600; }
.mini-grid{ display:grid; grid-template-columns:1fr 1fr; gap:8px; }
.mini{
  padding:10px 12px; border-radius:12px; background:var(--panel-2); border:1px solid var(--line);
  box-shadow:0 6px 16px rgba(0,0,0,.25), inset 0 1px 0 rgba(255,255,255,.04);
}
.mini .k{ font-size:10px; color:var(--muted); letter-spacing:.1em; text-transform:uppercase; }
.mini .v{ font-size:15px; font-weight:700; color:#f1f5f9; margin-top:2px; font-family:'JetBrains Mono',monospace; }

/* ── Hero ──────────────────────────────────────────────────────────────── */
.hero{
  display:flex; justify-content:space-between; align-items:center; gap:24px; overflow:hidden;
  padding:28px 34px; border-radius:24px; margin-bottom:18px; position:relative;
  background:linear-gradient(135deg, rgba(15,23,42,.85), rgba(30,27,75,.55));
  border:1px solid var(--line);
  box-shadow:0 30px 60px rgba(0,0,0,.45), inset 0 1px 0 rgba(255,255,255,.07);
}
.hero::after{
  content:""; position:absolute; width:520px; height:520px; right:-120px; top:-220px; border-radius:50%;
  background:radial-gradient(circle, rgba(167,139,250,.28), transparent 65%); pointer-events:none;
}
.eyebrow{ font-size:11px; letter-spacing:.22em; text-transform:uppercase; color:var(--cyan); font-weight:700; }
.hero h1{
  margin:8px 0 10px; font-size:2.5rem; line-height:1.08; font-weight:800; letter-spacing:-.035em; padding:0;
  background:linear-gradient(90deg,#f8fafc 0%, #67e8f9 45%, #c4b5fd 100%);
  -webkit-background-clip:text; background-clip:text; color:transparent;
}
.hero p{ color:#b6c2d4; max-width:640px; margin:0 0 16px; font-size:.98rem; line-height:1.55; }
.chips{ display:flex; flex-wrap:wrap; gap:8px; }
.chip{
  display:inline-flex; align-items:center; gap:7px; padding:5px 12px; border-radius:999px; font-size:12px; font-weight:600;
  background:rgba(148,163,184,.10); border:1px solid var(--line); color:#dbe4f0;
}
.chip i{ width:7px; height:7px; border-radius:50%; display:inline-block; background:var(--c,#94a3b8); box-shadow:0 0 10px var(--c,#94a3b8); }

.scene{ width:300px; height:230px; perspective:900px; flex:0 0 auto; position:relative; z-index:1; }
.stack{
  position:relative; width:100%; height:100%; transform-style:preserve-3d;
  transform:rotateX(62deg) rotateZ(-35deg); animation:spin 18s linear infinite;
}
@keyframes spin{ from{ transform:rotateX(62deg) rotateZ(0deg);} to{ transform:rotateX(62deg) rotateZ(360deg);} }
.layer{
  position:absolute; inset:34px 46px; border-radius:14px; border:1px solid var(--lc);
  background:linear-gradient(135deg, color-mix(in srgb, var(--lc) 26%, transparent), transparent);
  box-shadow:0 0 34px color-mix(in srgb, var(--lc) 45%, transparent), inset 0 0 22px color-mix(in srgb, var(--lc) 18%, transparent);
  transform:translateZ(var(--z));
}
.layer::before{
  content:""; position:absolute; width:7px; height:7px; border-radius:50%; background:#fff; left:22%; top:28%;
  box-shadow:0 0 10px #fff, 62px 26px 0 #fff, 118px 8px 0 #fff, 34px 66px 0 #fff, 96px 70px 0 #fff;
}
.l1{ --lc:#34d399; --z:0px; } .l2{ --lc:#38bdf8; --z:46px; } .l3{ --lc:#f472b6; --z:92px; }
.legend3d{ position:absolute; right:6px; bottom:0; display:flex; flex-direction:column; gap:4px; font-size:11px; color:#cbd5e1; z-index:2; }
.legend3d b{ display:inline-block; width:8px; height:8px; border-radius:2px; margin-right:6px; }

/* ── KPI cards (3D tilt) ───────────────────────────────────────────────── */
.kpi-grid{ display:grid; grid-template-columns:repeat(auto-fit, minmax(190px,1fr)); gap:14px; margin:4px 0 14px; }
.kpi{
  --accent:#38bdf8; position:relative; overflow:hidden; padding:16px 18px 14px; border-radius:18px;
  background:linear-gradient(150deg, rgba(30,41,59,.78), rgba(15,23,42,.78));
  border:1px solid var(--line);
  box-shadow:0 12px 28px rgba(0,0,0,.38), inset 0 1px 0 rgba(255,255,255,.06);
  transform:perspective(900px) rotateX(0deg) rotateY(0deg);
  transition:transform .35s cubic-bezier(.2,.8,.2,1), box-shadow .35s, border-color .35s;
}
.kpi::before{ content:""; position:absolute; left:0; top:0; right:0; height:3px; background:linear-gradient(90deg, var(--accent), transparent); }
.kpi::after{
  content:""; position:absolute; inset:0; pointer-events:none; opacity:0; transition:opacity .35s;
  background:linear-gradient(115deg, transparent 30%, rgba(255,255,255,.10) 48%, transparent 66%);
}
.kpi:hover{
  transform:perspective(900px) rotateX(7deg) rotateY(-9deg) translateY(-5px) translateZ(12px);
  border-color:color-mix(in srgb, var(--accent) 60%, transparent);
  box-shadow:0 26px 44px rgba(0,0,0,.5), 0 0 28px color-mix(in srgb, var(--accent) 28%, transparent);
}
.kpi:hover::after{ opacity:1; }
.kpi-top{ display:flex; align-items:center; gap:8px; }
.kpi-ico{ font-size:15px; }
.kpi-label{ font-size:10.5px; letter-spacing:.14em; text-transform:uppercase; color:var(--muted); font-weight:600; }
.kpi-val{ font-size:1.7rem; font-weight:700; color:#f8fafc; margin:8px 0 2px; letter-spacing:-.03em; font-variant-numeric:tabular-nums; }
.kpi-val small{ font-size:.8rem; color:var(--muted); font-weight:600; margin-left:4px; }
.kpi-sub{ font-size:12px; color:var(--accent); font-weight:600; min-height:16px; }

/* ── Section titles, panels ────────────────────────────────────────────── */
.sec{ display:flex; align-items:center; gap:10px; margin:6px 0 10px; }
.sec b{ width:4px; height:20px; border-radius:4px; background:linear-gradient(180deg,var(--cyan),var(--violet)); box-shadow:0 0 12px rgba(34,211,238,.55); }
.sec span{ font-size:1.02rem; font-weight:700; color:#f1f5f9; letter-spacing:-.01em; }
.sec em{ font-style:normal; font-size:12px; color:var(--muted); margin-left:6px; }

div[data-testid="stVerticalBlockBorderWrapper"]{
  border-radius:20px !important; border:1px solid var(--line) !important;
  background:linear-gradient(160deg, rgba(20,30,50,.62), rgba(10,16,30,.62)) !important;
  box-shadow:0 14px 34px rgba(0,0,0,.35), inset 0 1px 0 rgba(255,255,255,.05);
  backdrop-filter:blur(10px); -webkit-backdrop-filter:blur(10px);
  transition:transform .3s ease, box-shadow .3s ease, border-color .3s ease;
}
div[data-testid="stVerticalBlockBorderWrapper"]:hover{ border-color:rgba(103,232,249,.28) !important; }

/* ── Pipeline stepper ──────────────────────────────────────────────────── */
.pipe{ display:flex; align-items:stretch; gap:0; overflow-x:auto; padding:6px 2px 10px; }
.step{
  flex:1 0 128px; min-width:128px; padding:12px 12px; border-radius:14px; text-align:center; position:relative;
  background:var(--panel-2); border:1px solid var(--line); color:#cbd5e1;
  transform:perspective(600px) rotateX(10deg); transform-origin:50% 100%;
  box-shadow:0 10px 18px rgba(0,0,0,.3);
}
.step .ic{ font-size:20px; } .step .t{ font-size:12.5px; font-weight:700; margin-top:4px; color:#f1f5f9; }
.step .d{ font-size:11px; color:var(--muted); margin-top:2px; font-family:'JetBrains Mono',monospace; }
.step.on{ border-color:var(--sc); box-shadow:0 0 26px color-mix(in srgb, var(--sc) 40%, transparent), 0 10px 18px rgba(0,0,0,.3); }
.step.off{ opacity:.35; filter:saturate(.4); }
.arrow{ flex:0 0 26px; display:grid; place-items:center; color:var(--muted); font-size:18px; }
.branch{ flex:1 0 150px; display:flex; flex-direction:column; gap:8px; }
.branch .step{ transform:none; flex:1; }

/* ── Banners / pills / bars ────────────────────────────────────────────── */
.banner{ border-radius:14px; padding:12px 16px; margin:2px 0 10px; border:1px solid var(--bc); background:color-mix(in srgb, var(--bc) 12%, transparent); }
.banner .b-title{ font-weight:700; color:#f1f5f9; font-size:.95rem; letter-spacing:.02em; }
.banner .b-body{ color:#cbd5e1; font-size:.85rem; margin-top:3px; word-break:break-word; }
.banner.ok{ --bc:#34d399; } .banner.warn{ --bc:#fbbf24; } .banner.err{ --bc:#f87171; } .banner.info{ --bc:#38bdf8; }
.pill{ display:inline-block; padding:2px 10px; border-radius:999px; font-size:11px; font-weight:700; color:#0b1220; background:var(--pc,#94a3b8); }
.bar{ height:9px; border-radius:99px; background:rgba(148,163,184,.16); overflow:hidden; box-shadow:inset 0 1px 3px rgba(0,0,0,.5); }
.bar > i{ display:block; height:100%; border-radius:99px; background:linear-gradient(90deg,var(--bc1,#22d3ee),var(--bc2,#a78bfa)); box-shadow:0 0 12px var(--bc1,#22d3ee); }
.slice-card{ padding:14px 16px; border-radius:16px; background:var(--panel-2); border:1px solid var(--line); box-shadow:0 10px 22px rgba(0,0,0,.3); }
.slice-card .n{ font-weight:700; color:#f1f5f9; } .slice-card .u{ font-size:12px; color:var(--muted); margin:4px 0 8px; font-family:'JetBrains Mono',monospace; }
.timeline{
  max-height:260px; overflow:auto; padding:10px 14px; border-radius:14px; background:rgba(2,6,15,.6); border:1px solid var(--line);
  font-family:'JetBrains Mono',monospace; font-size:12px; color:#b6c2d4; line-height:1.7;
}

/* ── Streamlit widget polish ───────────────────────────────────────────── */
button[data-baseweb="tab"]{ font-weight:600; letter-spacing:.01em; padding:10px 18px; border-radius:12px 12px 0 0; }
div[data-baseweb="tab-list"]{ gap:6px; border-bottom:1px solid var(--line); }
button[data-baseweb="tab"][aria-selected="true"]{ background:linear-gradient(180deg, rgba(34,211,238,.14), transparent); }
div[data-baseweb="tab-highlight"]{ background:linear-gradient(90deg,var(--cyan),var(--violet)) !important; height:3px !important; }
.stButton > button{
  border-radius:12px; font-weight:700; border:1px solid var(--line); transition:transform .15s, box-shadow .2s;
  box-shadow:0 6px 14px rgba(0,0,0,.3);
}
.stButton > button:hover{ transform:translateY(-2px); box-shadow:0 12px 22px rgba(0,0,0,.4); border-color:rgba(103,232,249,.5); }
.stButton > button:active{ transform:translateY(1px); box-shadow:0 2px 6px rgba(0,0,0,.4); }
.stButton > button[kind="primary"]{
  background:linear-gradient(135deg,#06b6d4,#8b5cf6); border:none; color:#fff;
  box-shadow:0 12px 26px rgba(139,92,246,.35), inset 0 1px 0 rgba(255,255,255,.3);
}

/* ── Nested (sub-section) tabs → pill switcher ─────────────────────────── */
div[data-testid="stTabs"] div[data-testid="stTabs"] div[data-baseweb="tab-list"]{
  gap:4px; padding:5px; width:fit-content; max-width:100%; border-radius:14px; margin-bottom:6px;
  background:rgba(15,23,42,.7); border:1px solid var(--line); box-shadow:inset 0 2px 8px rgba(0,0,0,.35);
}
div[data-testid="stTabs"] div[data-testid="stTabs"] button[data-baseweb="tab"]{
  border-radius:10px; padding:7px 18px; font-size:13px; font-weight:600; color:var(--muted); transition:all .2s;
}
div[data-testid="stTabs"] div[data-testid="stTabs"] button[data-baseweb="tab"][aria-selected="true"]{
  color:#f8fafc; background:linear-gradient(135deg, rgba(34,211,238,.28), rgba(167,139,250,.28));
  box-shadow:0 4px 14px rgba(34,211,238,.18), inset 0 1px 0 rgba(255,255,255,.12);
}
div[data-testid="stTabs"] div[data-testid="stTabs"] div[data-baseweb="tab-highlight"],
div[data-testid="stTabs"] div[data-testid="stTabs"] div[data-baseweb="tab-border"]{ display:none; }
div[data-testid="stDataFrame"]{ border-radius:14px; overflow:hidden; border:1px solid var(--line); }
div[data-testid="stPlotlyChart"]{ border-radius:14px; }
.foot{ text-align:center; color:var(--muted); font-size:12px; margin-top:18px; letter-spacing:.04em; }

@media (max-width:900px){ .hero{ flex-direction:column; align-items:flex-start; } .scene{ align-self:center; } }
@media (prefers-reduced-motion:reduce){ .stack{ animation:none; } .kpi,.step{ transition:none; } }
</style>
"""


def _h(s: str) -> str:
    """Collapse whitespace so Markdown never treats indented HTML as a code block."""
    return re.sub(r"\s*\n\s*", " ", s).strip()


def kpi(label, value, sub="", accent=C["blue"], icon="", unit=""):
    u = f"<small>{unit}</small>" if unit else ""
    return _h(
        f'<div class="kpi" style="--accent:{accent}"><div class="kpi-top"><span class="kpi-ico">{icon}</span>'
        f'<span class="kpi-label">{label}</span></div><div class="kpi-val">{value}{u}</div>'
        f'<div class="kpi-sub">{sub}</div></div>'
    )


def kpi_row(items):
    st.markdown(f'<div class="kpi-grid">{"".join(items)}</div>', unsafe_allow_html=True)


def sec(title, sub=""):
    s = f"<em>{sub}</em>" if sub else ""
    st.markdown(f'<div class="sec"><b></b><span>{title}</span>{s}</div>', unsafe_allow_html=True)


def banner(kind, title, body=""):
    st.markdown(
        f'<div class="banner {kind}"><div class="b-title">{title}</div>'
        f'<div class="b-body">{html.escape(str(body))}</div></div>',
        unsafe_allow_html=True,
    )


def bar(pct, c1="#22d3ee", c2="#a78bfa"):
    pct = float(np.clip(pct, 0, 1)) * 100
    return f'<div class="bar" style="--bc1:{c1};--bc2:{c2}"><i style="width:{pct:.1f}%"></i></div>'


def mini(k, v):
    return f'<div class="mini"><div class="k">{k}</div><div class="v">{v}</div></div>'


def style(fig, height=None):
    """Apply the glass theme to Plotly figures."""
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=FONT, color="#cbd5e1", size=12.5),
        margin=dict(l=8, r=8, t=24, b=8),
        legend=dict(
            bgcolor="rgba(0,0,0,0)",
            orientation="h",
            y=1.08,
            x=0,
            font=dict(size=12),
        ),
        hoverlabel=dict(
            bgcolor="#0f172a",
            font_color="#e2e8f0",
            bordercolor="#334155",
            font_family="Inter, sans-serif",
        ),
        title=dict(
            text="",
            font=dict(
                size=14,
                color="#e2e8f0",
                family="Plus Jakarta Sans, Inter, sans-serif",
            ),
        ),
    )
    fig.update_xaxes(gridcolor="rgba(148,163,184,.12)", zeroline=False)
    fig.update_yaxes(gridcolor="rgba(148,163,184,.12)", zeroline=False)
    if height:
        fig.update_layout(height=height)
    return fig


def scene_style(fig, titles, height=540, aspect="auto"):
    ax = dict(
        showbackground=True, backgroundcolor="rgba(15,23,42,.35)",
        gridcolor="rgba(148,163,184,.18)", zerolinecolor="rgba(148,163,184,.25)",
    )
    fig.update_layout(
        template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", height=height,
        font=dict(family=FONT, color="#cbd5e1", size=12),
        margin=dict(l=0, r=0, t=10, b=0),
        legend=dict(bgcolor="rgba(0,0,0,0)", orientation="h", y=1.02, x=0),
        scene=dict(
            xaxis=dict(title=titles[0], **ax), yaxis=dict(title=titles[1], **ax), zaxis=dict(title=titles[2], **ax),
            camera=dict(eye=dict(x=1.7, y=1.7, z=0.95)), aspectmode=aspect, bgcolor="rgba(0,0,0,0)",
        ),
    )
    return fig


def add_rotation(fig, frames=48, radius=2.35, z=1.0):
    """Adds a ▶ Rotate / ❚❚ Pause control that orbits the 3-D camera."""
    angles = np.linspace(0, 2 * np.pi, frames, endpoint=False)
    fig.frames = [
        go.Frame(layout=dict(scene_camera=dict(eye=dict(x=radius * np.cos(a), y=radius * np.sin(a), z=z))))
        for a in angles
    ]
    fig.update_layout(updatemenus=[dict(
        type="buttons", showactive=False, x=0.01, y=0.02, xanchor="left", yanchor="bottom",
        bgcolor="rgba(30,41,59,.9)", bordercolor="rgba(148,163,184,.3)", font=dict(color="#e2e8f0"),
        buttons=[
            dict(label="▶ Rotate", method="animate",
                 args=[None, dict(frame=dict(duration=60, redraw=True), transition=dict(duration=0),
                                  fromcurrent=True, mode="immediate")]),
            dict(label="❚❚ Pause", method="animate",
                 args=[[None], dict(frame=dict(duration=0, redraw=False), mode="immediate",
                                    transition=dict(duration=0))]),
        ],
    )])
    return fig


# ══════════════════════════════════════════════════════════════════════════════
# CHART FACTORIES  (purpose-built for this dashboard — fewer marks, clearer story)
# ══════════════════════════════════════════════════════════════════════════════

def fig_forecast(hist, pred, now_val, horizon):
    n = min(80, len(hist))
    xh = np.arange(-n, 0)
    fig = go.Figure()
    fig.add_vrect(x0=0, x1=horizon, fillcolor="rgba(251,146,60,.07)", line_width=0, layer="below")
    fig.add_trace(go.Scatter(
        x=xh, y=hist[-n:], name="History", mode="lines",
        line=dict(color=C["blue"], width=2.2, shape="spline", smoothing=0.8),
        fill="tozeroy", fillcolor="rgba(56,189,248,.08)", hovertemplate="%{y:.1f} Mbps<extra>History</extra>"))
    xf = np.arange(0, horizon + 1)
    yf = np.concatenate([[now_val], pred])
    fig.add_trace(go.Scatter(
        x=xf, y=yf, name="LSTM forecast", mode="lines+markers" if horizon <= 15 else "lines",
        line=dict(color=C["orange"], width=3, dash="dot"), marker=dict(size=6, color=C["orange"]),
        hovertemplate="%{y:.1f} Mbps<extra>Forecast</extra>"))
    fig.add_trace(go.Scatter(
        x=[0], y=[now_val], name="Now", mode="markers",
        marker=dict(size=13, color="#fde047", line=dict(color="#fff", width=2)),
        hovertemplate="%{y:.1f} Mbps<extra>Now</extra>"))
    fig.add_vline(x=0, line_dash="dot", line_color="rgba(226,232,240,.35)")
    fig.update_layout(hovermode="x unified", xaxis_title="Steps  (0 = now)", yaxis_title="Traffic (Mbps)")
    return fig


def fig_anomaly(scores, labels, cur):
    scores, labels = np.asarray(scores, float), np.asarray(labels)
    n = len(scores)
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=np.arange(n), y=scores, name="Anomaly score", mode="lines",
        line=dict(color=C["violet"], width=1.8, shape="spline", smoothing=0.5),
        fill="tozeroy", fillcolor="rgba(167,139,250,.10)", hovertemplate="%{y:.3f}<extra>score</extra>"))
    idx = np.where(labels == 1)[0]
    if len(idx):
        fig.add_trace(go.Scatter(
            x=idx, y=scores[idx], name="Flagged anomaly", mode="markers",
            marker=dict(size=8, color=C["red"], line=dict(color="#0b1220", width=1)),
            hovertemplate="%{y:.3f}<extra>flagged</extra>"))
    fig.add_trace(go.Scatter(
        x=[n], y=[cur], name="Current input", mode="markers+text", text=["Now"], textposition="top center",
        textfont=dict(color="#fde047"), marker=dict(size=12, color="#fde047", symbol="diamond",
                                                      line=dict(color="#fff", width=1.5))))
    fig.update_layout(xaxis_title="Sample (most recent →)", yaxis_title="Score  (1 = most anomalous)",
                      hovermode="x unified")
    return fig


def fig_gauges(conf, esc, tau):
    conf_col = C["green"] if conf >= 0.7 else C["amber"] if conf >= 0.4 else C["red"]
    esc_col = C["red"] if esc > tau else C["cyan"]
    base = dict(bgcolor="rgba(148,163,184,.10)", borderwidth=0)
    fig = go.Figure()
    fig.add_trace(go.Indicator(
        mode="gauge+number", value=conf * 100, domain=dict(x=[0, 0.47], y=[0, 1]),
        number=dict(suffix="%", valueformat=".1f", font=dict(size=30, family="Plus Jakarta Sans")),
        title=dict(text="Confidence", font=dict(size=13, color="#94a3b8")),
        gauge=dict(axis=dict(range=[0, 100], tickwidth=0, tickfont=dict(size=10, color="#64748b")),
                   bar=dict(color=conf_col, thickness=0.30), **base)))
    fig.add_trace(go.Indicator(
        mode="gauge+number", value=esc, domain=dict(x=[0.53, 1], y=[0, 1]),
        number=dict(valueformat=".3f", font=dict(size=30, family="Plus Jakarta Sans")),
        title=dict(text=f"Escalation  ·  τ {tau:.2f}", font=dict(size=13, color="#94a3b8")),
        gauge=dict(axis=dict(range=[0, 1], tickwidth=0, tickfont=dict(size=10, color="#64748b")),
                   bar=dict(color=esc_col, thickness=0.30),
                   threshold=dict(line=dict(color="#fde047", width=3), thickness=0.85, value=tau), **base)))
    return fig


def fig_waterfall(norm_err, a_score, qos_risk, esc, tau):
    parts = [W_ERROR * norm_err, W_ANOMALY * a_score, W_QOS * qos_risk]
    fig = go.Figure(go.Waterfall(
        orientation="v", measure=["relative", "relative", "relative", "total"],
        x=[f"Error ×{W_ERROR:g}", f"Anomaly ×{W_ANOMALY:g}", f"QoS risk ×{W_QOS:g}", "Score S"],
        y=[*parts, 0], text=[f"{p:.3f}" for p in parts] + [f"{sum(parts):.3f}"], textposition="outside",
        increasing=dict(marker=dict(color=C["violet"])),
        totals=dict(marker=dict(color=C["red"] if esc > tau else C["green"])),
        connector=dict(line=dict(color="rgba(148,163,184,.35)", dash="dot")),
        hovertemplate="%{x}<br>%{y:.3f}<extra></extra>"))
    fig.add_hline(y=tau, line_dash="dash", line_color="#fde047",
                  annotation_text=f"τ = {tau:.2f}", annotation_position="top left",
                  annotation_font_color="#fde047")
    top = max(tau, sum(parts)) * 1.25 + 0.02
    fig.update_layout(showlegend=False, yaxis=dict(range=[0, top], title="Contribution to S"))
    return fig


def fig_alloc_bars(profile, predicted, alloc):
    from plotly.subplots import make_subplots
    fig = make_subplots(rows=2, cols=1, vertical_spacing=0.30,
                        subplot_titles=("Bandwidth (Mbps)", "Latency (ms) — lower is better"))
    bw_names = ["Required", "Predicted traffic", "Allocated"]
    bw_vals = [profile["bandwidth_mbps"], predicted, alloc["allocated_bandwidth"]]
    fig.add_trace(go.Bar(
        y=bw_names, x=bw_vals, orientation="h", text=[f"{v:.1f}" for v in bw_vals], textposition="outside",
        marker=dict(color=[C["slate"], C["cyan"], C["violet"]], cornerradius=6), cliponaxis=False,
        hoverinfo="skip"), row=1, col=1)
    lat_vals = [profile["latency_ms"], alloc["allocated_latency"]]
    lat_ok = alloc["allocated_latency"] <= profile["latency_ms"] * 1.0001
    fig.add_trace(go.Bar(
        y=["Required (max)", "Allocated"], x=lat_vals, orientation="h",
        text=[f"{v:.1f}" for v in lat_vals], textposition="outside",
        marker=dict(color=[C["slate"], C["green"] if lat_ok else C["red"]], cornerradius=6), cliponaxis=False,
        hoverinfo="skip"), row=2, col=1)
    fig.update_layout(showlegend=False, bargap=0.45)
    fig.update_xaxes(range=[0, max(bw_vals) * 1.22], row=1, col=1)
    fig.update_xaxes(range=[0, max(lat_vals) * 1.3 + 0.1], row=2, col=1)
    fig.update_yaxes(autorange="reversed")
    for a in fig.layout.annotations:
        a.update(font=dict(size=12, color="#94a3b8"), x=0, xanchor="left")
    return fig


def fig_radar(vals: dict):
    cats = list(vals.keys())
    r = [float(np.clip(v, 0, 1)) for v in vals.values()]
    fig = go.Figure()
    fig.add_trace(go.Scatterpolar(
        r=[1] * (len(cats) + 1), theta=cats + [cats[0]], name="Target", mode="lines",
        line=dict(color="rgba(148,163,184,.55)", dash="dot", width=1.5), hoverinfo="skip"))
    fig.add_trace(go.Scatterpolar(
        r=r + [r[0]], theta=cats + [cats[0]], name="Current", fill="toself", mode="lines+markers",
        line=dict(color=C["cyan"], width=2.5), fillcolor="rgba(34,211,238,.22)", marker=dict(size=7, color=C["cyan"]),
        hovertemplate="%{theta}: %{r:.2f}<extra></extra>"))
    fig.update_layout(polar=dict(
        bgcolor="rgba(0,0,0,0)",
        radialaxis=dict(range=[0, 1], tickvals=[0.25, 0.5, 0.75, 1], tickfont=dict(size=10, color="#64748b"),
                        gridcolor="rgba(148,163,184,.18)", linecolor="rgba(148,163,184,.18)"),
        angularaxis=dict(gridcolor="rgba(148,163,184,.18)", tickfont=dict(size=12, color="#cbd5e1"))))
    return fig


def fig_strategy(comparison):
    metrics = [("avg_latency", "Latency"), ("avg_energy", "Energy"), ("llm_calls", "LLM calls"),
               ("avg_waste", "Resource waste"), ("cost", "Total cost")]
    colors = {"Always-LLM": C["pink"], "LSTM-Only": C["amber"], "Proposed Framework": C["green"]}
    fig = go.Figure()
    for name, m in comparison.items():
        rel, raw = [], []
        for key, _ in metrics:
            worst = max(abs(comparison[s][key]) for s in comparison) or 1.0
            rel.append(m[key] / worst)
            raw.append(m[key])
        fig.add_trace(go.Bar(
            x=[lbl for _, lbl in metrics], y=rel, name=name, marker=dict(color=colors.get(name, C["slate"]),
                                                                     cornerradius=6),
            customdata=raw, hovertemplate="%{x}<br>%{customdata:.3f}  (%{y:.0%} of worst)<extra>" + name + "</extra>"))
    fig.update_layout(barmode="group", bargap=0.25, bargroupgap=0.06,
                      yaxis=dict(title="Relative to worst strategy", tickformat=".0%", range=[0, 1.08]))
    return fig


st.markdown(CSS, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# CACHED DATA / MODEL HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def _mtime(path) -> float:
    try:
        return float(path.stat().st_mtime)
    except OSError:
        return 0.0


def read_saved_tau() -> float:
    try:
        with open(THRESHOLD_PATH) as f:
            return float(json.load(f)["optimal_threshold"])
    except Exception:
        return float(DEFAULT_THRESHOLD)


@st.cache_resource(show_spinner="Loading models…")
def load_models():
    lstm = load_lstm()
    iso = load_isolation_forest()
    return lstm, iso, read_saved_tau()


@st.cache_data(show_spinner="Preparing dataset…")
def get_demo_data():
    df = generate_dataset()
    df = clean_data(df)
    df = engineer_features(df)
    df, _ = scale_features(df, fit=False)
    return df


@st.cache_data(show_spinner=False)
def run_forecast(traffic_input: float, pred_window: int, model_mtime: float, _model):
    """LSTM auto-regressive forecast, converted back to Mbps. Cached so UI reruns are instant."""
    df = get_demo_data()
    scaler = joblib.load(SCALER_PATH)
    idx = FEATURE_COLS.index("traffic_mbps")
    t_min, t_rng = float(scaler.data_min_[idx]), float(scaler.data_range_[idx])
    series = df["traffic_mbps"].values.copy()
    seed = series[-SEQ_LEN:].copy()
    seed[-1] = np.clip((traffic_input - t_min) / max(t_rng, 1e-8), 0.0, 1.0)
    pred = np.clip(predict_horizon(_model, seed, pred_window) * t_rng + t_min, 0, 200)
    hist = np.clip(series * t_rng + t_min, 0, 200)
    return pred, hist, t_min, t_rng


@st.cache_data(show_spinner=False)
def simulate_runs(device_type: str, threshold: float, n: int = 50, seed: int = 7):
    """
    Offline Monte-Carlo of the escalation policy.
    NOTE: deliberately does NOT call Groq — v1 invoked the real LLM for every simulated step on every rerun.
    Escalated steps use a deterministic surrogate that mirrors modules.llm._rule_based_fallback.
    """
    rng = np.random.default_rng(seed)
    profile = get_qos_profile(device_type)
    out = []
    for _ in range(n):
        t = float(rng.uniform(20, 150))
        p = max(0.0, t + float(rng.normal(0, 5)))
        a = float(rng.uniform(0, 0.6))
        err = normalise_error(t, p, max_val=200.0)
        qrisk = compute_qos_risk(device_type, profile["latency_ms"], t * 0.8, profile["reliability"])
        esc = escalation_score(err, a, qrisk)
        invoke = esc > threshold
        if invoke:
            if p > 120:
                rec = {"slice": "Emergency", "bandwidth": 180, "latency": 1, "priority": "Critical"}
            elif p > 80:
                rec = {"slice": "High-Priority", "bandwidth": 120, "latency": 3, "priority": "High"}
            else:
                rec = {"slice": "Standard", "bandwidth": 60, "latency": 10, "priority": "Medium"}
        else:
            rec = default_slice(device_type)
        al = allocate_resources(p, rec, invoke, device_type)
        out.append({
            "actual_traffic": t, "predicted_traffic": p, "escalation_score": esc, "llm_invoked": invoke,
            "slice": rec, "qos_score": compute_qos(t * 0.8, profile["reliability"], profile["latency_ms"], device_type),
            **al,
        })
    return out, compare_strategies(out)


@st.cache_data(show_spinner=False)
def telemetry_cloud(iso_mtime: float, scaler_mtime: float, _iso, n: int = 700):
    """Sample of dataset in physical units + Isolation-Forest anomaly score (for the 3-D point cloud)."""
    df = get_demo_data()
    feat = [c for c in FEATURE_COLS if c in df.columns]
    scaler = joblib.load(SCALER_PATH)
    take = df.iloc[-n:]
    scores = batch_scores(_iso, take[feat].values)
    ti, li = FEATURE_COLS.index("traffic_mbps"), FEATURE_COLS.index("latency_ms")
    return pd.DataFrame({
        "traffic_mbps": take["traffic_mbps"].values * scaler.data_range_[ti] + scaler.data_min_[ti],
        "latency_ms":   take["latency_ms"].values * scaler.data_range_[li] + scaler.data_min_[li],
        "anomaly_score": scores,
        "label": take["anomaly_label"].values if "anomaly_label" in take.columns else np.zeros(len(take)),
    })


# ══════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════════════════════════════════════

saved_tau = read_saved_tau()

with st.sidebar:
    st.markdown(
        '<div class="brand"><div class="brand-logo">🏥</div><div>'
        '<div class="brand-name">Adaptive Escalation</div><div class="brand-sub">6G · Healthcare</div></div></div>',
        unsafe_allow_html=True,
    )
    st.markdown('<div class="side-h">Scenario</div>', unsafe_allow_html=True)
    device_type = st.selectbox(
        "Device / intent type", list(QOS_PROFILES.keys()),
        index=list(QOS_PROFILES.keys()).index(DEFAULT_DEVICE),
    )
    traffic_input = st.slider("Current traffic (Mbps)", 5.0, 200.0, float(DEFAULT_TRAFFIC), 1.0)
    pred_window = st.slider("Prediction horizon (steps)", 1, 30, int(DEFAULT_PRED_WIN))

    st.markdown('<div class="side-h">Escalation policy</div>', unsafe_allow_html=True)
    threshold = st.slider(
        "τ escalation threshold", 0.20, 0.95, float(np.clip(saved_tau, 0.20, 0.95)), 0.01,
        help=f"Default is the saved optimum τ* = {saved_tau:.2f} from optimal_threshold.json",
    )
    emergency = st.toggle("🚨 Emergency mode", value=DEFAULT_EMERGENCY)

    profile = get_qos_profile(device_type)
    st.markdown('<div class="side-h">QoS requirements</div>', unsafe_allow_html=True)
    pcol = PRIORITY_COLOR.get(profile["priority"], C["slate"])
    st.markdown(
        '<div class="mini-grid">'
        + mini("Latency", f'{profile["latency_ms"]} ms')
        + mini("Bandwidth", f'{profile["bandwidth_mbps"]:g} Mbps')
        + mini("Reliability", f'{profile["reliability"]}%')
        + f'<div class="mini"><div class="k">Priority</div><div class="v"><span class="pill" style="--pc:{pcol}">'
          f'{profile["priority"]}</span></div></div></div>',
        unsafe_allow_html=True,
    )
    st.markdown("<br>", unsafe_allow_html=True)
    run_btn = st.button("▶  Run framework", type="primary", use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# HERO
# ══════════════════════════════════════════════════════════════════════════════

models_ok = LSTM_MODEL_PATH.exists() and ISO_FOREST_PATH.exists() and SCALER_PATH.exists()


def chip(text, color):
    return f'<span class="chip" style="--c:{color}"><i></i>{text}</span>'


hero_chips = "".join([
    chip("Models ready" if models_ok else "Models missing", C["green"] if models_ok else C["red"]),
    chip("Groq key set" if GROQ_API_KEY else "Groq key missing · fallback active", C["green"] if GROQ_API_KEY else C["amber"]),
    chip("Emergency override ON" if emergency else "Normal operation", C["red"] if emergency else C["cyan"]),
    chip(f"τ = {threshold:.2f}", C["violet"]),
])

st.markdown(_h(f"""
<div class="hero">
  <div style="position:relative;z-index:1">
    <div class="eyebrow">IEEE research prototype · AI-native network slicing</div>
    <h1>Adaptive Escalation Framework</h1>
    <p>Intent-aware slicing for 6G healthcare networks. A lightweight LSTM + Isolation Forest pipeline handles routine
    traffic locally and escalates to an LLM only when risk, anomaly or low confidence demands it.</p>
    <div class="chips">{hero_chips}</div>
  </div>
  <div class="scene">
    <div class="stack"><div class="layer l1"></div><div class="layer l2"></div><div class="layer l3"></div></div>
    <div class="legend3d">
      <span><b style="background:#f472b6"></b>URLLC</span>
      <span><b style="background:#38bdf8"></b>eMBB</span>
      <span><b style="background:#34d399"></b>mMTC</span>
    </div>
  </div>
</div>
"""), unsafe_allow_html=True)

tab1, tab2, tab3 = st.tabs(["📊  Framework Analysis", "🧊  3D Insight Lab", "🔴  Live Simulator"])


# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 — Framework analysis
# ══════════════════════════════════════════════════════════════════════════════

ctx = {}   # values shared with the 3-D tab

with tab1:
    if not models_ok:
        banner("warn", "Trained models not found",
               "Run Notebooks 1–4 first, or bootstrap a demo model below.")
        if st.button("🚀 Bootstrap demo (train models now)"):
            with st.spinner("Training LSTM & Isolation Forest — this takes ~2 min…"):
                from modules.preprocessing import run_pipeline
                from modules.predictor import train_lstm
                from modules.anomaly_detector import train_isolation_forest

                df, scaler, X_tr, X_te, y_tr, y_te = run_pipeline(save=True)
                val_split = int(len(X_tr) * 0.9)
                model, _ = train_lstm(X_tr[:val_split], y_tr[:val_split],
                                      X_tr[val_split:], y_tr[val_split:])
                feat_cols = [c for c in FEATURE_COLS if c in df.columns]
                train_isolation_forest(df[feat_cols].values)

                X_feat = df[feat_cols].values
                a_sc = batch_scores(load_isolation_forest(), X_feat)
                traffic = df["traffic_mbps"].values
                pe = np.clip(np.abs(np.diff(traffic, prepend=traffic[0])) / (traffic.max() + 1e-8), 0, 1)
                qr = np.clip(df["packet_loss"].values if "packet_loss" in df.columns else np.zeros(len(df)), 0, 1)
                esc_sc = np.array([escalation_score(pe[i], a_sc[i], qr[i]) for i in range(len(df))])
                y_true = df["anomaly_label"].values
                from sklearn.metrics import f1_score
                best_tau, best_f1 = DEFAULT_THRESHOLD, 0
                for tau_c in np.linspace(0.4, 0.95, 56):
                    f1 = f1_score(y_true, (esc_sc > tau_c).astype(int), zero_division=0)
                    if f1 > best_f1:
                        best_f1, best_tau = f1, float(tau_c)
                THRESHOLD_PATH.parent.mkdir(parents=True, exist_ok=True)
                with open(THRESHOLD_PATH, "w") as fp:
                    json.dump({"optimal_threshold": best_tau, "f1": best_f1}, fp)
            st.success("✅ Models trained — refresh the page.")
        st.stop()

    lstm_model, iso_clf, opt_tau = load_models()

    # ── Inference ──────────────────────────────────────────────────────────
    try:
        df_demo = get_demo_data()
        feat_cols = [c for c in FEATURE_COLS if c in df_demo.columns]
        pred_series, traffic_history_mbps, t_min, t_rng = run_forecast(
            float(traffic_input), int(pred_window), _mtime(LSTM_MODEL_PATH), lstm_model
        )
        predicted_now = float(pred_series[0])
    except Exception as e:
        st.error(f"Prediction error: {e}")
        raise

    try:
        x_feat = df_demo[feat_cols].values[-1].copy()
        if "traffic_mbps" in feat_cols:   # make the anomaly score respond to the slider
            x_feat[feat_cols.index("traffic_mbps")] = np.clip((traffic_input - t_min) / max(t_rng, 1e-8), 0, 1)
        a_score = get_anomaly_score(iso_clf, x_feat)
    except Exception:
        a_score = 0.0

    norm_err = normalise_error(traffic_input, predicted_now, max_val=200.0)
    conf = confidence_score(norm_err)
    qos_risk = compute_qos_risk(device_type, profile["latency_ms"], traffic_input * 0.8, profile["reliability"])
    esc = escalation_score(norm_err, a_score, qos_risk)
    llm_needed = (esc > threshold) or emergency
    qos_score = compute_qos(traffic_input * 0.8, profile["reliability"], profile["latency_ms"], device_type)

    ctx.update(norm_err=norm_err, a_score=a_score, qos_risk=qos_risk, esc=esc, threshold=threshold)

    input_signature = (device_type, float(traffic_input), int(pred_window), float(threshold), bool(emergency))
    if st.session_state.get("analysis_signature") != input_signature:
        st.session_state.analysis_signature = input_signature
        st.session_state.analysis_result = None

    analysis_result = st.session_state.get("analysis_result")
    if run_btn:
        llm_invoked, llm_error, llm_latency_ms = False, None, None
        if llm_needed:
            from modules.llm import invoke_llm_with_status

            context = {
                "device_type": device_type, "traffic_mbps": traffic_input,
                "predicted_mbps": predicted_now, "pred_error": norm_err,
                "confidence": conf, "anomaly_score": a_score,
                "escalation_score": esc, "latency_ms": profile["latency_ms"],
                "bandwidth_mbps": traffic_input * 0.8,
                "reliability": profile["reliability"],
                "current_slice": device_type, "qos_score": qos_score,
                "emergency": emergency,
            }
            started_at = time.perf_counter()
            with st.spinner("🤖 Invoking Groq LLM…"):
                slice_rec, llm_invoked, llm_error = invoke_llm_with_status(context)
            llm_latency_ms = (time.perf_counter() - started_at) * 1000
        else:
            slice_rec = default_slice(device_type)

        alloc = allocate_resources(predicted_now, slice_rec, llm_needed, device_type)
        analysis_result = {
            "slice_rec": slice_rec, "alloc": alloc, "llm_invoked": llm_invoked,
            "llm_error": llm_error, "llm_latency_ms": llm_latency_ms,
        }
        st.session_state.analysis_result = analysis_result

    decision_executed = analysis_result is not None
    if decision_executed:
        slice_rec = analysis_result["slice_rec"]
        alloc = analysis_result["alloc"]
        llm_invoked = analysis_result["llm_invoked"]
        llm_error = analysis_result["llm_error"]
        llm_latency_ms = analysis_result["llm_latency_ms"]
    else:
        slice_rec = default_slice(device_type)
        alloc = allocate_resources(predicted_now, slice_rec, False, device_type)
        llm_invoked, llm_error, llm_latency_ms = False, None, None

    # ── KPI strip (always visible) ─────────────────────────────────────────
    if llm_invoked:
        llm_txt, llm_sub, llm_acc = "YES", "Groq responded", C["pink"]
    elif llm_error:
        llm_txt, llm_sub, llm_acc = "FAILED", "fallback policy used", C["amber"]
    elif llm_needed and not decision_executed:
        llm_txt, llm_sub, llm_acc = "READY", "press ▶ Run framework", C["violet"]
    else:
        llm_txt, llm_sub, llm_acc = "NO", "local policy", C["green"]

    above = esc > threshold
    kpi_row([
        kpi("Traffic", f"{traffic_input:.1f}", device_type, C["blue"], "📶", "Mbps"),
        kpi("Predicted", f"{predicted_now:.2f}", f"Δ {abs(traffic_input - predicted_now):.2f} Mbps", C["cyan"], "🔮", "Mbps"),
        kpi("Confidence", f"{conf * 100:.1f}", "exp(−λ·E)", C["green"], "🎯", "%"),
        kpi("Escalation score", f"{esc:.3f}", f"{'▲ above' if above else '▼ below'} τ = {threshold:.2f}",
            C["red"] if above else C["violet"], "⚡"),
        kpi("LLM invoked", llm_txt, llm_sub, llm_acc, "🤖"),
    ])

    energy = energy_model(alloc["allocated_bandwidth"], llm_invoked)
    cost = compute_cost(alloc["allocated_latency"], energy, int(llm_invoked), alloc["resource_waste"])
    sim_results, comparison = simulate_runs(device_type, float(threshold))
    ctx["comparison"] = comparison

    v_over, v_det, v_alloc, v_strat = st.tabs(["Overview", "Detection", "Allocation & QoS", "Strategy cost"])

    # ── Overview ───────────────────────────────────────────────────────────
    with v_over:
        go_llm = llm_needed
        sec("Decision pipeline", "highlighted path = current decision")
        st.markdown(_h(f"""
        <div class="pipe">
          <div class="step on" style="--sc:#38bdf8"><div class="ic">📡</div><div class="t">Telemetry</div><div class="d">{traffic_input:.0f} Mbps</div></div>
          <div class="arrow">›</div>
          <div class="step on" style="--sc:#22d3ee"><div class="ic">🧠</div><div class="t">LSTM</div><div class="d">E={norm_err:.3f}</div></div>
          <div class="arrow">›</div>
          <div class="step on" style="--sc:#a78bfa"><div class="ic">🌲</div><div class="t">Isolation Forest</div><div class="d">A={a_score:.3f}</div></div>
          <div class="arrow">›</div>
          <div class="step on" style="--sc:#fbbf24"><div class="ic">⚖️</div><div class="t">Escalation gate</div><div class="d">S={esc:.2f} vs τ={threshold:.2f}</div></div>
          <div class="arrow">›</div>
          <div class="branch">
            <div class="step {'off' if go_llm else 'on'}" style="--sc:#34d399"><div class="ic">🛡️</div><div class="t">Local policy</div><div class="d">default profile</div></div>
            <div class="step {'on' if go_llm else 'off'}" style="--sc:#f472b6"><div class="ic">🤖</div><div class="t">Groq LLM</div><div class="d">{'emergency' if emergency else 'escalated'}</div></div>
          </div>
          <div class="arrow">›</div>
          <div class="step on" style="--sc:#34d399"><div class="ic">🔧</div><div class="t">Slice + allocate</div><div class="d">{alloc['allocated_bandwidth']:.0f} Mbps</div></div>
        </div>
        """), unsafe_allow_html=True)

        col_l, col_r = st.columns([3, 2], gap="large")
        with col_l, st.container(border=True):
            sec("Traffic forecast", f"next {pred_window} steps")
            st.plotly_chart(style(fig_forecast(traffic_history_mbps, pred_series, traffic_input, pred_window), 400),
                            use_container_width=True, key="t1_forecast")
        with col_r, st.container(border=True):
            sec("Escalation decision")
            if llm_invoked:
                banner("ok", "Groq invoked", f"{GROQ_MODEL} · {llm_latency_ms:.0f} ms")
            elif llm_error:
                banner("err", "Groq failed — fallback used", llm_error)
            elif llm_needed:
                banner("warn", "LLM required — not yet executed", "Press ▶ Run framework to invoke Groq.")
            else:
                banner("ok", "Local policy — LLM not required", f"Default profile: {device_type}")
            st.plotly_chart(style(fig_gauges(conf, esc, threshold), 230),
                            use_container_width=True, key="t1_gauges")
            with st.expander("Slice recommendation (JSON)"):
                st.json(slice_rec)

    # ── Detection ──────────────────────────────────────────────────────────
    with v_det:
        col_l, col_r = st.columns([3, 2], gap="large")
        with col_l, st.container(border=True):
            sec("Isolation Forest anomaly score", "last 200 samples · red = flagged")
            sample_n = min(200, len(df_demo))
            Xs = df_demo[feat_cols].values[-sample_n:]
            st.plotly_chart(
                style(fig_anomaly(batch_scores(iso_clf, Xs), batch_labels(iso_clf, Xs), a_score), 400),
                use_container_width=True, key="t1_anom")
        with col_r, st.container(border=True):
            sec("Why this score?", "S = w_E·E + w_A·A + w_Q·Q")
            st.plotly_chart(style(fig_waterfall(norm_err, a_score, qos_risk, esc, threshold), 400),
                            use_container_width=True, key="t1_waterfall")
        kpi_row([
            kpi("Prediction error E", f"{norm_err:.3f}", f"weight {W_ERROR:g}", C["cyan"], "📉"),
            kpi("Anomaly score A", f"{a_score:.3f}", f"weight {W_ANOMALY:g}", C["violet"], "🌲"),
            kpi("QoS risk Q", f"{qos_risk:.3f}", f"weight {W_QOS:g}", C["amber"], "🩺"),
        ])

    # ── Allocation & QoS ───────────────────────────────────────────────────
    with v_alloc:
        pri = alloc.get("priority", profile["priority"])
        radar_vals = {
            "Bandwidth fit":  min(alloc["allocated_bandwidth"] / max(profile["bandwidth_mbps"], 1e-8), 1.0),
            "Latency margin": min(profile["latency_ms"] / max(alloc["allocated_latency"], 1e-8), 1.0),
            "Utilisation":    alloc["utilisation"],
            "QoS score":      min(qos_score, 1.0),
            "Confidence":     conf,
        }
        col_l, col_r = st.columns(2, gap="large")
        with col_l, st.container(border=True):
            sec("Operating health", "1.0 = meets target")
            st.plotly_chart(style(fig_radar(radar_vals), 380), use_container_width=True, key="t1_radar")
        with col_r, st.container(border=True):
            sec("Required vs allocated")
            st.plotly_chart(style(fig_alloc_bars(profile, predicted_now, alloc), 380),
                            use_container_width=True, key="t1_alloc")
        kpi_row([
            kpi("Allocated slice", str(slice_rec.get("slice", "—")), f"priority {pri}",
                PRIORITY_COLOR.get(pri, C["amber"]), "🔧"),
            kpi("Utilisation", f"{alloc['utilisation'] * 100:.1f}", "predicted ÷ allocated", C["cyan"], "📈", "%"),
            kpi("Resource waste", f"{alloc['resource_waste']:.1f}", "over-provisioned", C["orange"], "♻️", "Mbps"),
            kpi("QoS score", f"{qos_score:.2f}", "weighted fit", C["green"], "✅"),
        ])
        banner("info", "Rationale", slice_rec.get("reason", "—"))

    # ── Strategy cost ──────────────────────────────────────────────────────
    with v_strat:
        alw, prop = comparison["Always-LLM"], comparison["Proposed Framework"]
        calls_saved = (1 - prop["llm_calls"] / max(alw["llm_calls"], 1)) * 100
        cost_red = (1 - prop["cost"] / max(alw["cost"], 1e-9)) * 100
        kpi_row([
            kpi("LLM calls saved", f"{calls_saved:.0f}", f"{prop['llm_calls']} of {alw['llm_calls']} steps escalated",
                C["green"], "🤖", "%"),
            kpi("Cost vs Always-LLM", f"{cost_red:+.1f}", "lower is better", C["green"] if cost_red >= 0 else C["red"],
                "💰", "%"),
            kpi("This step · cost", f"{cost:.4f}", "weighted objective", C["amber"], "🧮"),
            kpi("This step · energy", f"{energy:.2f}", "proxy", C["cyan"], "🔋", "J"),
        ])
        with st.container(border=True):
            sec("Strategy comparison", "each metric scaled to the worst strategy (100%)")
            st.plotly_chart(style(fig_strategy(comparison), 400), use_container_width=True, key="t1_strategy")
            st.caption("Offline Monte-Carlo · 50 samples · fixed seed · no API calls")
        with st.container(border=True):
            sec("Raw values")
            comp_df = pd.DataFrame(comparison).T.reset_index().rename(columns={"index": "Strategy"})
            st.dataframe(
                comp_df, use_container_width=True, hide_index=True,
                column_config={
                    "Strategy":    st.column_config.TextColumn("Strategy"),
                    "avg_latency": st.column_config.NumberColumn("Latency (ms)", format="%.2f"),
                    "avg_energy":  st.column_config.NumberColumn("Energy (J)", format="%.1f"),
                    "llm_calls":   st.column_config.NumberColumn("LLM calls", format="%d"),
                    "avg_qos":     st.column_config.NumberColumn("QoS", format="%.3f"),
                    "avg_waste":   st.column_config.NumberColumn("Waste (Mbps)", format="%.1f"),
                    "cost":        st.column_config.NumberColumn("Cost", format="%.4f"),
                })


# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 — 3D Insight Lab
# ══════════════════════════════════════════════════════════════════════════════

with tab2:
    if not models_ok or not ctx:
        banner("warn", "Models required", "Train or bootstrap the models in the Framework Analysis tab first.")
    else:
        st.caption("Drag to orbit · scroll to zoom · use ▶ Rotate for an automatic orbit")

        # 1) Decision surface -------------------------------------------------
        with st.container(border=True):
            sec("Escalation decision surface", "S = w_E·E + w_A·A + w_Q·Q  ·  white plane = threshold τ")
            e = np.linspace(0, 1, 36)
            a = np.linspace(0, 1, 36)
            E, A = np.meshgrid(e, a)
            S = np.clip(W_ERROR * E + W_ANOMALY * A + W_QOS * ctx["qos_risk"], 0, 1)
            fig_s = go.Figure()
            fig_s.add_trace(go.Surface(
                x=E, y=A, z=S, name="Escalation score", showscale=False, opacity=0.95,
                colorscale=[[0, "#0ea5e9"], [0.5, "#8b5cf6"], [1, "#f43f5e"]],
                contours=dict(z=dict(show=True, usecolormap=True, project_z=True, highlightcolor="#fff")),
                hovertemplate="E=%{x:.2f}<br>A=%{y:.2f}<br>S=%{z:.2f}<extra></extra>"))
            fig_s.add_trace(go.Surface(
                x=E, y=A, z=np.full_like(S, ctx["threshold"]), showscale=False, opacity=0.28, hoverinfo="skip",
                colorscale=[[0, "#ffffff"], [1, "#ffffff"]], name="τ plane"))
            fig_s.add_trace(go.Scatter3d(
                x=[ctx["norm_err"]], y=[ctx["a_score"]], z=[ctx["esc"]], mode="markers+text",
                text=["  Operating point"], textfont=dict(color="#fde047"),
                marker=dict(size=8, color="#fde047", symbol="diamond", line=dict(color="#fff", width=1)),
                name="Operating point"))
            fig_s.add_trace(go.Scatter3d(
                x=[ctx["norm_err"]] * 2, y=[ctx["a_score"]] * 2, z=[0, ctx["esc"]], mode="lines",
                line=dict(color="#fde047", width=5), showlegend=False, hoverinfo="skip"))
            scene_style(fig_s, ["Prediction error E", "Anomaly score A", "Escalation score S"], 560, "cube")
            add_rotation(fig_s)
            st.plotly_chart(fig_s, use_container_width=True, key="t2_surface")
            st.caption(
                f"Q (QoS risk) is held at {ctx['qos_risk']:.2f} for the selected device. "
                "Anything above the white plane is escalated to the LLM."
            )

        # 2) Telemetry cloud + strategy Pareto -------------------------------
        c_left, c_right = st.columns(2)
        with c_left, st.container(border=True):
            sec("Telemetry point cloud", "traffic × latency × anomaly score")
            cloud = telemetry_cloud(_mtime(ISO_FOREST_PATH), _mtime(SCALER_PATH), iso_clf)
            fig_c = go.Figure()
            for lab, name, col in [(0, "Normal", C["blue"]), (1, "Labelled anomaly", C["red"])]:
                sub = cloud[cloud["label"] == lab]
                if len(sub):
                    fig_c.add_trace(go.Scatter3d(
                        x=sub["traffic_mbps"], y=sub["latency_ms"], z=sub["anomaly_score"], mode="markers", name=name,
                        marker=dict(size=3 if lab == 0 else 5, color=col, opacity=0.75 if lab == 0 else 0.95),
                        hovertemplate="Traffic %{x:.1f} Mbps<br>Latency %{y:.2f} ms<br>Score %{z:.3f}<extra></extra>"))
            scene_style(fig_c, ["Traffic (Mbps)", "Latency (ms)", "Anomaly score"], 470)
            add_rotation(fig_c, radius=2.2)
            st.plotly_chart(fig_c, use_container_width=True, key="t2_cloud")

        with c_right, st.container(border=True):
            sec("Strategy Pareto", "LLM calls × energy × cost")
            comp = ctx["comparison"]
            names = list(comp.keys())
            xs = [comp[n]["llm_calls"] for n in names]
            ys = [comp[n]["avg_energy"] for n in names]
            zs = [comp[n]["cost"] for n in names]
            cols = [C["pink"], C["amber"], C["green"]]
            fig_p = go.Figure()
            for n, x, y, z, col in zip(names, xs, ys, zs, cols):
                fig_p.add_trace(go.Scatter3d(
                    x=[x, x], y=[y, y], z=[0, z], mode="lines", line=dict(color=col, width=6),
                    showlegend=False, hoverinfo="skip"))
                fig_p.add_trace(go.Scatter3d(
                    x=[x], y=[y], z=[z], mode="markers+text", name=n, text=[f"  {n}"], textfont=dict(color=col),
                    marker=dict(size=11, color=col, line=dict(color="#fff", width=1)),
                    hovertemplate=f"{n}<br>LLM calls %{{x}}<br>Energy %{{y:.1f}} J<br>Cost %{{z:.4f}}<extra></extra>"))
            scene_style(fig_p, ["LLM calls", "Avg energy (J)", "Cost"], 470)
            add_rotation(fig_p, radius=2.3)
            st.plotly_chart(fig_p, use_container_width=True, key="t2_pareto")
            st.caption("Lower-left-front is better. Stems drop to the cost = 0 floor for depth.")


# ══════════════════════════════════════════════════════════════════════════════
# TAB 3 — Live simulator (MQTT virtual devices → models)
# ══════════════════════════════════════════════════════════════════════════════

STATE_COLORS = {
    "ACTIVE": C["green"], "RECOVERING": C["amber"], "THROTTLED": C["orange"],
    "EMERGENCY": C["red"], "DISCONNECTED": C["slate"],
}
LIVE_VIEWS = ["Overview", "Devices", "Analytics", "Actions & events", "3D view"]


def fig_load(hist, capacity, congest_level):
    import datetime as dt
    xs = [dt.datetime.fromtimestamp(t) for t, _ in hist]
    ys = [v for _, v in hist]
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=xs, y=ys, mode="lines", name="Network usage",
        line=dict(color=C["cyan"], width=2.6, shape="spline", smoothing=0.5),
        fill="tozeroy", fillcolor="rgba(34,211,238,.10)", hovertemplate="%{y:.1f} Mbps<extra></extra>"))
    fig.add_trace(go.Scatter(
        x=[xs[-1]], y=[ys[-1]], mode="markers", showlegend=False, hoverinfo="skip",
        marker=dict(size=10, color="#fde047", line=dict(color="#fff", width=2))))
    fig.add_hline(y=capacity, line_dash="dot", line_color=C["red"], annotation_text=f"Capacity {capacity:.0f}",
                  annotation_position="top left", annotation_font_color=C["red"])
    fig.add_hline(y=congest_level, line_dash="dash", line_color=C["amber"],
                  annotation_text=f"Congestion {congest_level:.0f}", annotation_position="bottom left",
                  annotation_font_color=C["amber"])
    fig.update_layout(showlegend=False, hovermode="x unified",
                      yaxis=dict(title="Mbps", range=[0, max(capacity * 1.12, max(ys) * 1.1)]),
                      xaxis=dict(title=None, tickformat="%H:%M:%S"))
    return fig


def fig_util_gauge(pct):
    cong = CONGESTION_RATIO * 100
    col = C["red"] if pct >= cong else C["amber"] if pct >= 70 else C["green"]
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=pct,
        number=dict(suffix="%", valueformat=".0f", font=dict(size=34, family="Plus Jakarta Sans")),
        gauge=dict(axis=dict(range=[0, 100], tickwidth=0, tickfont=dict(size=10, color="#64748b")),
                   bar=dict(color=col, thickness=0.3), bgcolor="rgba(148,163,184,.08)", borderwidth=0,
                   steps=[dict(range=[0, 70], color="rgba(52,211,153,.14)"),
                          dict(range=[70, cong], color="rgba(251,191,36,.14)"),
                          dict(range=[cong, 100], color="rgba(248,113,113,.16)")])))
    return fig


def fig_type_donut(df):
    g = df.groupby("device_type")["bandwidth"].sum()
    fig = go.Figure(go.Pie(
        labels=list(g.index), values=list(g.values), hole=0.66, sort=False, textinfo="percent",
        marker=dict(colors=[DEVICE_COLORS.get(k, C["slate"]) for k in g.index], line=dict(color="#0b1222", width=3)),
        hovertemplate="%{label}<br>%{value:.1f} Mbps<extra></extra>"))
    fig.add_annotation(text=f"<b>{g.sum():.0f}</b><br><span style='font-size:11px;color:#94a3b8'>Mbps</span>",
                       showarrow=False, font=dict(size=22, family="Plus Jakarta Sans"))
    fig.update_layout(legend=dict(orientation="h", y=-0.05, x=0.5, xanchor="center"))
    return fig


def fig_risk_scatter(df, tau):
    fig = go.Figure()
    fig.add_shape(type="rect", x0=0.6, x1=1, y0=tau, y1=1, fillcolor="rgba(248,113,113,.07)", line_width=0, layer="below")
    for dt_, sub in df.groupby("device_type"):
        fig.add_trace(go.Scatter(
            x=sub["anomaly_score"], y=sub["escalation_score"], mode="markers", name=dt_, text=sub["device_id"],
            marker=dict(size=12, color=DEVICE_COLORS.get(dt_, C["slate"]), opacity=0.9,
                        line=dict(color="#0b1222", width=1.5)),
            hovertemplate="%{text}<br>anomaly %{x:.2f} · escalation %{y:.2f}<extra></extra>"))
    fig.add_vline(x=0.6, line_dash="dash", line_color=C["red"], opacity=0.6)
    fig.add_hline(y=tau, line_dash="dash", line_color="#fde047", opacity=0.6,
                  annotation_text=f"τ {tau:.2f}", annotation_font_color="#fde047", annotation_position="top left")
    fig.update_layout(xaxis=dict(title="Anomaly score", range=[0, 1]), yaxis=dict(title="Escalation score", range=[0, 1]))
    return fig


def fig_obs_alloc(df):
    g = df.groupby("device_type").agg(obs=("bandwidth", "sum"), alloc=("allocated_bandwidth", "sum")).reset_index()
    fig = go.Figure()
    fig.add_trace(go.Bar(x=g["device_type"], y=g["obs"], name="Observed", marker=dict(color=C["blue"], cornerradius=6)))
    fig.add_trace(go.Bar(x=g["device_type"], y=g["alloc"], name="Allocated", marker=dict(color=C["violet"], cornerradius=6)))
    fig.update_layout(barmode="group", bargap=0.35, yaxis_title="Mbps", xaxis_title=None)
    return fig


def fig_latency(df):
    fig = go.Figure()
    for dt_, sub in df.groupby("device_type"):
        col = DEVICE_COLORS.get(dt_, C["slate"])
        fig.add_trace(go.Box(y=sub["latency"], name=dt_, boxpoints="all", jitter=0.5, pointpos=0, line=dict(color=col),
                             fillcolor="rgba(148,163,184,.08)", marker=dict(color=col, size=6), showlegend=False))
    fig.update_layout(yaxis_title="Latency (ms)")
    return fig


def fig_states(df):
    col = "device_state" if "device_state" in df.columns else "status"
    s = df[col].fillna("UNKNOWN").value_counts().reset_index()
    s.columns = ["state", "n"]
    fig = go.Figure(go.Bar(
        y=s["state"], x=s["n"], orientation="h", text=s["n"], textposition="outside", cliponaxis=False,
        marker=dict(color=[STATE_COLORS.get(x, C["slate"]) for x in s["state"]], cornerradius=6), hoverinfo="skip"))
    fig.update_layout(showlegend=False, bargap=0.4, xaxis=dict(range=[0, max(s["n"]) * 1.2 + 1], title="Devices"),
                      yaxis=dict(autorange="reversed", title=None))
    return fig


def events_html(n=25, height=None):
    events = sim_state.get_events(n)
    if not events:
        return '<div class="timeline">No events yet.</div>'
    body = "<br>".join(html.escape(e) for e in reversed(events))
    h = f"max-height:{height}px;" if height else ""
    return f'<div class="timeline" style="{h}">{body}</div>'


def view_selector(options, key):
    seg = getattr(st, "segmented_control", None)
    if seg is not None:
        v = seg("View", options, default=options[0], key=key, label_visibility="collapsed")
        return v or options[0]
    return st.radio("View", options, horizontal=True, key=key, label_visibility="collapsed")


def _safe_control(device_id, command, reason):
    from modules.network_manager import send_control
    send_control(device_id, command, reason)


def _inject(device_kind, command, reason, event_text):
    ok, sent, err = True, 0, None
    for did, d in sim_state.get_all().items():
        if d.get("device_type") == device_kind:
            try:
                _safe_control(did, command, reason)
                sent += 1
            except Exception as exc:   # broker down, etc.
                ok, err = False, str(exc)
                break
    if ok:
        sim_state.add_event(event_text)
        st.toast(f"Injected · {sent} device(s) affected", icon="💥")
    else:
        st.toast(f"Could not reach MQTT broker: {err}", icon="⚠️")


with tab3:
    if models_ok and "subscriber_started" not in st.session_state:
        try:
            _lstm, _iso, _tau = load_models()
            start_subscriber(_lstm, _iso, _tau)
            st.session_state.subscriber_started = True
        except Exception as e:
            st.error(f"Could not start subscriber: {e}")

    # ── Control centre (compact, one row) ─────────────────────────────────
    with st.container(border=True):
        sec("Control centre", "inject failures over MQTT · toggle live refresh")
        f1, f2, f3, f4, f5 = st.columns([1, 1, 1.25, 1, 1.15], gap="small")
        if f1.button("🏥 ICU failure", use_container_width=True):
            _inject("ICU Monitoring", {"publish_interval": 200, "max_bandwidth": 0.1}, "ICU Failure injected",
                    "💥 INJECTED: ICU Failure — all ICU devices throttled")
        if f2.button("💀 Wearable flood", use_container_width=True):
            _inject("Wearable Devices", {"publish_interval": 100, "max_bandwidth": 50}, "DDoS flood injected",
                    "💥 INJECTED: Wearable Flood — bandwidth spike on all wearables")
        if f3.button("🚑 Ambulance emergency", use_container_width=True):
            _inject("Emergency Ambulance", {"emergency": True, "publish_interval": 200}, "Emergency injected",
                    "💥 INJECTED: Ambulance Emergency — all ambulances activated")
        if f4.button("🔪 Surgery spike", use_container_width=True):
            _inject("Remote Surgery", {"max_bandwidth": 150, "publish_interval": 200}, "Surgery spike injected",
                    "💥 INJECTED: Surgery Spike — max bandwidth on all surgery devices")
        auto_refresh = f5.toggle("🔄 Live refresh (1 s)", value=True)
        with st.expander("How to start the simulator"):
            st.code("# Terminal 1\nmosquitto\n\n# Terminal 2\npython -m simulator.publisher", language="bash")

    def render_live():
        from modules.network_manager import (
            get_slice_state,
            get_action_log,
        )

        devices = sim_state.get_all()
        if not devices:
            banner("info", "Waiting for telemetry…", "Start Mosquitto and run  python -m simulator.publisher")
            return

        df = pd.DataFrame(list(devices.values()))
        has = lambda c: c in df.columns          # noqa: E731
        active = int((df["status"] != "DISCONNECTED").sum()) if has("status") else len(df)
        total_bw = float(df["bandwidth"].sum())
        avg_lat = float(df["latency"].mean())
        anomalies = (
            int(df["anomaly_detected"].fillna(False).astype(bool).sum())
            if has("anomaly_detected")
            else 0
        )
        llm_flag = df["llm_needed"].fillna(False).astype(bool) if has("llm_needed") else pd.Series(False, index=df.index)
        escalated = int(llm_flag.sum())
        # Network manager is the authoritative source for slice usage.
        slice_state = get_slice_state()
        net_usage = sum(float(s["used"]) for s in slice_state.values())
        congestion_threshold = NETWORK_CAPACITY_MBPS * CONGESTION_RATIO
        congested = net_usage > congestion_threshold
        util = net_usage / NETWORK_CAPACITY_MBPS

        # rolling load history (kept in session so the chart survives reruns)
        lh = st.session_state.setdefault("load_hist", [])
        now = time.time()
        if not lh or now - lh[-1][0] >= 0.8:
            lh.append((now, net_usage))
            del lh[:-180]

        kpi_row([
            kpi("Devices", len(devices), f"{active} active", C["blue"], "🖥️"),
            kpi("Total bandwidth", f"{total_bw:.1f}", "all devices", C["cyan"], "📶", "Mbps"),
            kpi("Avg latency", f"{avg_lat:.2f}", "mean", C["green"], "⏱️", "ms"),
            kpi("Anomalies", anomalies, "Isolation Forest flagged", C["red"] if anomalies else C["green"], "🔴"),
            kpi("Escalations", escalated, "LLM flagged", C["violet"], "⚡"),
        ])

        view = view_selector(LIVE_VIEWS, "live_view")

        # ── Overview ──────────────────────────────────────────────────────
        if view == "Overview":
            c_l, c_r = st.columns([3, 2], gap="large")
            with c_l, st.container(border=True):
                sec("Network load", "live · last ~3 min")
                st.plotly_chart(
                    style(fig_load(lh, NETWORK_CAPACITY_MBPS, NETWORK_CAPACITY_MBPS * CONGESTION_RATIO), 330),
                    use_container_width=True, key="t3_load")
            with c_r, st.container(border=True):
                sec("Capacity", "🔴 congested" if congested else "🟢 healthy")
                st.plotly_chart(style(fig_util_gauge(util * 100), 190), use_container_width=True, key="t3_gauge")
                pal = [("#f472b6", "#a78bfa"), ("#38bdf8", "#22d3ee"), ("#34d399", "#a3e635")]
                for (sname, sd), (c1, c2) in zip(slice_state.items(), pal):
                    slice_util = sd["used"] / max(sd["capacity"], 1)
                    overloaded = slice_util > 1.0
                    status = "OVERLOADED" if overloaded else "NORMAL"
                    status_color = "#f87171" if overloaded else "#34d399"
                    st.markdown(
                        _h(
                            f'<div class="slice-card" style="padding:10px 14px;margin-bottom:8px">'
                            f'<div style="display:flex;justify-content:space-between">'
                            f'<span class="n">{sname}</span>'
                            f'<span class="u" style="margin:0">'
                            f'{sd["used"]:.1f} / {sd["capacity"]:.0f} Mbps'
                            f'</span></div>'
                            f'<div style="display:flex;justify-content:space-between;margin-top:5px">'
                            f'<span style="color:{status_color};font-size:11px">{status}</span>'
                            f'<span style="font-size:11px">{slice_util * 100:.1f}%</span>'
                            f'</div>'
                            f'<div style="margin-top:6px">'
                            f'{bar(slice_util, c1, c2)}</div></div>'
                        ),
                        unsafe_allow_html=True,
                    )
            d_l, d_r = st.columns([2, 3], gap="large")
            with d_l, st.container(border=True):
                sec("Bandwidth share", "by device type")
                st.plotly_chart(style(fig_type_donut(df), 280), use_container_width=True, key="t3_donut")
            with d_r, st.container(border=True):
                sec("Latest events")
                st.markdown(events_html(8, 250), unsafe_allow_html=True)

        # ── Devices ───────────────────────────────────────────────────────
        elif view == "Devices":
            with st.container(border=True):
                sec("Device status", f"{len(df)} devices")
                types = sorted(df["device_type"].unique())
                pick = st.multiselect("Filter by type", types, default=types, key="live_type_filter")
                tbl = df[df["device_type"].isin(pick)].copy()
                if has("priority"):
                    tbl = tbl.sort_values("priority", ascending=False)
                if "llm_needed" in tbl.columns:
                    tbl["llm_needed"] = tbl["llm_needed"].fillna(False).astype(bool)
                order = [c for c in ["device_id", "device_type", "status", "bandwidth", "latency", "anomaly_score",
                                     "escalation_score", "llm_needed", "allocated_bandwidth", "policy_action"]
                         if c in tbl.columns]
                cfg = {
                    "device_id":           st.column_config.TextColumn("Device", width="small"),
                    "device_type":         st.column_config.TextColumn("Type"),
                    "status":              st.column_config.TextColumn("Status", width="small"),
                    "bandwidth":           st.column_config.NumberColumn("BW (Mbps)", format="%.1f"),
                    "latency":             st.column_config.NumberColumn("Latency (ms)", format="%.2f"),
                    "anomaly_score":       st.column_config.ProgressColumn("Anomaly", min_value=0.0, max_value=1.0, format="%.2f"),
                    "escalation_score":    st.column_config.ProgressColumn("Escalation", min_value=0.0, max_value=1.0, format="%.2f"),
                    "llm_needed":          st.column_config.CheckboxColumn("LLM"),
                    "allocated_bandwidth": st.column_config.NumberColumn("Alloc. BW", format="%.1f"),
                    "policy_action":       st.column_config.TextColumn("Policy action"),
                }
                st.dataframe(tbl.reset_index(drop=True), use_container_width=True, height=460, hide_index=True,
                             column_order=order, column_config=cfg)
                st.caption("More columns (priority, packet loss, predicted BW …) via the column menu ⋮ in the table header.")

        # ── Analytics ─────────────────────────────────────────────────────
        elif view == "Analytics":
            a1, a2 = st.columns(2, gap="large")
            with a1, st.container(border=True):
                sec("Risk map", "anomaly × escalation · shaded = high risk")
                if has("anomaly_score") and has("escalation_score"):
                    st.plotly_chart(style(fig_risk_scatter(df, threshold), 320), use_container_width=True, key="t3_risk")
                else:
                    st.info("Waiting for enough history to score devices…")
            with a2, st.container(border=True):
                sec("Observed vs allocated bandwidth", "per device type")
                if has("allocated_bandwidth") and df["allocated_bandwidth"].notna().any():
                    st.plotly_chart(style(fig_obs_alloc(df), 320), use_container_width=True, key="t3_alloc")
                else:
                    st.info("Waiting for allocations…")
            a3, a4 = st.columns(2, gap="large")
            with a3, st.container(border=True):
                sec("Latency distribution")
                st.plotly_chart(style(fig_latency(df), 300), use_container_width=True, key="t3_lat")
            with a4, st.container(border=True):
                sec("Device states")
                st.plotly_chart(style(fig_states(df), 300), use_container_width=True, key="t3_states")

        # ── Actions & events ──────────────────────────────────────────────
        elif view == "Actions & events":
            ds = df["device_state"] if has("device_state") else pd.Series(dtype=str)
            action_log = get_action_log(10)
            kpi_row([
                kpi("Throttled", int((ds == "THROTTLED").sum()), "devices", C["orange"], "🐢"),
                kpi("Recovering", int((ds == "RECOVERING").sum()), "devices", C["amber"], "🔁"),
                kpi("Policy actions", len(action_log), "last 10", C["cyan"], "🛠️"),
                kpi("LLM flagged", escalated, "right now", C["pink"], "🤖"),
            ])
            e1, e2 = st.columns(2, gap="large")
            with e1, st.container(border=True):
                sec("Policy action log")
                if action_log:
                    adf = pd.DataFrame(action_log)
                    adf["command"] = adf["command"].astype(str)
                    st.dataframe(adf, use_container_width=True, height=300, hide_index=True)
                else:
                    st.info("No policy actions yet.")
            with e2, st.container(border=True):
                sec("Event timeline")
                st.markdown(events_html(25, 300), unsafe_allow_html=True)
            llm_rows = [d for d in devices.values() if d.get("llm_response")]
            if llm_rows:
                with st.container(border=True):
                    sec("LLM slice decisions", f"{len(llm_rows)} device(s)")
                    for d in llm_rows:
                        r = d["llm_response"]
                        with st.expander(f"{d['device_id']} — {r.get('slice', '?')} [{r.get('priority', '?')}]"):
                            st.json(r)

        # ── 3D view ───────────────────────────────────────────────────────
        else:
            with st.container(border=True):
                sec("Device constellation", "bandwidth × latency × anomaly score · size = priority")
                if has("anomaly_score"):
                    fig3 = go.Figure()
                    for dt_, sub in df.groupby("device_type"):
                        size = (sub["priority"].astype(float) * 1.4 + 5) if has("priority") else 9
                        fig3.add_trace(go.Scatter3d(
                            x=sub["bandwidth"], y=sub["latency"], z=sub["anomaly_score"].fillna(0), mode="markers",
                            name=dt_, text=sub["device_id"],
                            marker=dict(size=size, color=DEVICE_COLORS.get(dt_, C["slate"]), opacity=0.9,
                                        line=dict(color="#fff", width=1)),
                            hovertemplate="%{text}<br>BW %{x:.1f} Mbps<br>Lat %{y:.2f} ms<br>Score %{z:.3f}<extra></extra>"))
                    scene_style(fig3, ["Bandwidth (Mbps)", "Latency (ms)", "Anomaly score"], 560)
                    st.plotly_chart(fig3, use_container_width=True, key="t3_const")
                    st.caption("Drag to orbit · scroll to zoom. Pause live refresh to inspect without the view resetting.")
                else:
                    st.info("Waiting for enough history to score devices…")

    # Fragment: only this block reruns every second — the rest of the page stays still.
    st.fragment(render_live, run_every=1 if auto_refresh else None)()


st.markdown(
    '<div class="foot">Adaptive Escalation Framework · 6G Healthcare Network Slicing · '
    'LSTM + Isolation Forest + Groq LLM · IEEE Research Prototype</div>',
    unsafe_allow_html=True,
)