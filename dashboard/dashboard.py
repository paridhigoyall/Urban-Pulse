"""
Urban Pulse v2 — Interactive Intelligence Dashboard
====================================================
Color Theme: Black, Green, Orange, Red, Yellow
Government-Grade: Multi-department authentication & RBAC access control.
Integrates with backend_v2 pipeline for real-time video, sample images, and stream processing.

Author: Urban Pulse v2
"""

import sys
import os
import time
import random
import tempfile
from pathlib import Path
from datetime import datetime
from collections import deque

import cv2
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# ── Backend_v2 imports ──────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

BACKEND_OK = False
try:
    from backend_v2.detection.detector import VehicleDetector
    from backend_v2.anpr.plate_detector import PlateDetector
    from backend_v2.traffic.density import DensityCalculator
    from backend_v2.traffic.prediction import TrafficPredictor
    from backend_v2.traffic.signal_controller import SignalController
    from backend_v2.analytics.logger import TrafficLogger
    from backend_v2.analytics.statistics import TrafficStatistics
    from backend_v2.analytics.heatmap import TrafficHeatmap
    from backend_v2.config import config
    BACKEND_OK = True
except ImportError as e:
    print(f"[Dashboard Import Warning] {e}")
    BACKEND_OK = False

# ── Auth imports ────────────────────────────────────────────────
AUTH_OK = False
try:
    from auth.auth_manager import AuthManager
    from auth.rbac import DEPARTMENTS, ROLES, Perm, has_permission
    from auth.models import Role
    from dashboard.login_page import render_login_page
    from dashboard.admin_panel import render_admin_panel
    AUTH_OK = True
except ImportError as e:
    print(f"[Auth Import Warning] {e}")
    AUTH_OK = False

# ══════════════════════════════════════════════════════════════
# PAGE CONFIG
# ══════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="Urban Pulse v2 — Traffic Intelligence",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ══════════════════════════════════════════════════════════════
# AUTH GATE — must come after set_page_config
# ══════════════════════════════════════════════════════════════
if AUTH_OK:
    # Initialise AuthManager once per process
    if "_auth_manager" not in st.session_state:
        st.session_state["_auth_manager"] = AuthManager()
    _auth_mgr: AuthManager = st.session_state["_auth_manager"]

    # Check existing session token
    _token = st.session_state.get("auth_token", None)
    _current_user = None
    if _token:
        _current_user = _auth_mgr.validate_token(_token)
        if _current_user is None:
            # Token expired / revoked
            st.session_state.pop("auth_token", None)
            st.session_state.pop("auth_user", None)

    if _current_user is None:
        # Show login gate — halt rest of dashboard
        logged_in = render_login_page(_auth_mgr)
        if logged_in:
            st.rerun()
        st.stop()
    else:
        # Token valid — refresh user object
        st.session_state["auth_user"] = _current_user
else:
    # Auth package not installed — warn but allow through (dev mode)
    _auth_mgr = None
    _current_user = None

# ══════════════════════════════════════════════════════════════
# COLOR PALETTE (Black, Green, Orange, Red, Yellow)
# ══════════════════════════════════════════════════════════════
COLOR_BLACK_BG  = "#08090C"
COLOR_CARD_BG   = "#10121A"
COLOR_BORDER    = "#1C2030"
COLOR_GREEN     = "#00E676"  # Primary Green
COLOR_ORANGE    = "#FF9100"  # Vibrant Orange
COLOR_RED       = "#FF1744"  # Alert Red
COLOR_YELLOW    = "#FFD600"  # Caution Yellow
COLOR_TEXT_MUTED= "#8A92A6"
COLOR_MUTED     = "#8A92A6"  # alias

# ══════════════════════════════════════════════════════════════
# CUSTOM CSS (Black, Green, Orange, Red, Yellow)
# ══════════════════════════════════════════════════════════════
st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Rajdhani:wght@500;600;700&family=JetBrains+Mono:wght@400;500;700&display=swap');

html, body, [class*="css"] {{ font-family: 'Rajdhani', sans-serif; }}
.stApp {{ background-color: {COLOR_BLACK_BG} !important; color: #E0E6F0; }}
#MainMenu, footer, header {{ visibility: hidden; }}
.block-container {{ padding: 0.8rem 1.4rem 1rem 1.4rem !important; max-width: 100% !important; }}

/* Sidebar Styling */
[data-testid="stSidebar"] {{ background-color: #0C0E14 !important; border-right: 1px solid {COLOR_BORDER} !important; }}
[data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3 {{ color: {COLOR_GREEN} !important; font-family:'Rajdhani',sans-serif; letter-spacing:1.5px; }}
[data-testid="stSidebar"] p, [data-testid="stSidebar"] label {{ color: {COLOR_TEXT_MUTED} !important; font-size:13px; }}

/* Metric Cards Styling */
[data-testid="metric-container"] {{
    background-color: {COLOR_CARD_BG} !important;
    border: 1px solid {COLOR_BORDER} !important;
    border-radius: 8px !important;
    padding: 10px 14px !important;
    box-shadow: 0 4px 12px rgba(0,0,0,0.4);
}}
[data-testid="metric-container"] label {{
    color: {COLOR_ORANGE} !important;
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 11px !important;
    letter-spacing: 1px !important;
    text-transform: uppercase !important;
}}
[data-testid="metric-container"] [data-testid="stMetricValue"] {{
    color: {COLOR_GREEN} !important;
    font-size: 26px !important;
    font-weight: 700 !important;
    font-family: 'Rajdhani', sans-serif !important;
}}

/* Buttons */
.stButton > button {{
    background: linear-gradient(135deg, {COLOR_GREEN}, {COLOR_YELLOW}) !important;
    color: #000000 !important;
    font-family: 'Rajdhani', sans-serif !important;
    font-weight: 700 !important;
    font-size: 16px !important;
    letter-spacing: 1.5px !important;
    border: none !important;
    border-radius: 6px !important;
    padding: 10px 24px !important;
    transition: all 0.2s ease-in-out;
}}
.stButton > button:hover {{
    transform: translateY(-2px);
    box-shadow: 0 4px 14px rgba(0,230,118,0.4) !important;
}}

/* Custom Cards & Headers */
.dash-header {{
    background: #000000;
    border-bottom: 2px solid {COLOR_GREEN};
    padding: 12px 20px;
    margin: -0.8rem -1.4rem 1rem -1.4rem;
    display: flex;
    align-items: center;
    justify-content: space-between;
}}
.brand {{ font-size: 26px; font-weight: 700; letter-spacing: 3px; color: {COLOR_GREEN}; }}
.brand span {{ color: {COLOR_ORANGE}; }}

.sec-title {{
    font-family: 'JetBrains Mono', monospace;
    font-size: 11px;
    letter-spacing: 2px;
    color: {COLOR_YELLOW};
    text-transform: uppercase;
    border-bottom: 1px solid {COLOR_BORDER};
    padding-bottom: 4px;
    margin-bottom: 10px;
}}

/* Badges */
.badge-green {{ background: rgba(0,230,118,0.15); color: {COLOR_GREEN}; border: 1px solid {COLOR_GREEN}; padding: 3px 12px; border-radius: 14px; font-family: 'JetBrains Mono', monospace; font-size: 11px; font-weight: 700; }}
.badge-yellow {{ background: rgba(255,214,0,0.15); color: {COLOR_YELLOW}; border: 1px solid {COLOR_YELLOW}; padding: 3px 12px; border-radius: 14px; font-family: 'JetBrains Mono', monospace; font-size: 11px; font-weight: 700; }}
.badge-orange {{ background: rgba(255,145,0,0.15); color: {COLOR_ORANGE}; border: 1px solid {COLOR_ORANGE}; padding: 3px 12px; border-radius: 14px; font-family: 'JetBrains Mono', monospace; font-size: 11px; font-weight: 700; }}
.badge-red {{ background: rgba(255,23,68,0.2); color: {COLOR_RED}; border: 1px solid {COLOR_RED}; padding: 3px 12px; border-radius: 14px; font-family: 'JetBrains Mono', monospace; font-size: 11px; font-weight: 700; }}

/* Logs */
.log-entry {{ font-family: 'JetBrains Mono', monospace; font-size: 11px; padding: 6px 12px; border-radius: 4px; margin-bottom: 4px; background: {COLOR_CARD_BG}; }}
.log-info  {{ border-left: 4px solid {COLOR_GREEN}; }}
.log-warn  {{ border-left: 4px solid {COLOR_YELLOW}; }}
.log-orange{{ border-left: 4px solid {COLOR_ORANGE}; }}
.log-alert {{ border-left: 4px solid {COLOR_RED}; color: {COLOR_RED}; }}

.info-card {{
    background: {COLOR_CARD_BG};
    border: 1px solid {COLOR_BORDER};
    border-radius: 8px;
    padding: 16px 20px;
    margin-bottom: 12px;
}}
.stProgress > div > div {{ background: linear-gradient(90deg, {COLOR_GREEN}, {COLOR_YELLOW}, {COLOR_ORANGE}) !important; }}
</style>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════
# SESSION STATE
# ══════════════════════════════════════════════════════════════
def init_state():
    defaults = {
        "processing": False, "done": False,
        "frame_count": 0, "total_frames": 0,
        "density_hist": deque(maxlen=100),
        "pred_hist": deque(maxlen=100),
        "gt_hist": deque(maxlen=100),
        "vehicle_hist": deque(maxlen=100),
        "logs": deque(maxlen=20),
        "anpr_records": [],
        "last_density": 0.0, "last_gt": 15.0,
        "last_vehicles": 0, "emergency": False,
        "cong_events": 0, "fps_live": 0.0,
        "video_path": None, "stop_flag": False,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

init_state()

# ══════════════════════════════════════════════════════════════
# PLOTLY CHART HELPERS (Black, Green, Orange, Red, Yellow)
# ══════════════════════════════════════════════════════════════
DARK_THEME = dict(
    paper_bgcolor=COLOR_CARD_BG,
    plot_bgcolor=COLOR_BLACK_BG,
    font=dict(family='JetBrains Mono, monospace', color=COLOR_TEXT_MUTED, size=10),
    margin=dict(l=36, r=10, t=10, b=28),
)

def make_density_chart():
    hist = list(st.session_state.density_hist)
    pred = list(st.session_state.pred_hist)
    gt   = list(st.session_state.gt_hist)
    x    = list(range(len(hist)))

    fig = make_subplots(rows=2, cols=1, vertical_spacing=0.12, row_heights=[0.65, 0.35])

    # Actual Density (Green)
    fig.add_trace(go.Scatter(
        x=x, y=hist, mode='lines', name='Actual Density',
        line=dict(color=COLOR_GREEN, width=2),
        fill='tozeroy', fillcolor='rgba(0,230,118,0.10)'
    ), row=1, col=1)

    # Predicted Density (Yellow)
    fig.add_trace(go.Scatter(
        x=x, y=pred, mode='lines', name='LSTM Forecast',
        line=dict(color=COLOR_YELLOW, width=1.8, dash='dash')
    ), row=1, col=1)

    # High Congestion Threshold (Red)
    fig.add_hline(y=0.15, line=dict(color=COLOR_RED, width=1.2, dash='dot'),
                  annotation_text="High Congestion", annotation_position="top right", row=1, col=1)

    # Green Time Bar Chart (Orange)
    fig.add_trace(go.Bar(
        x=x, y=gt, name='Green Time (s)',
        marker=dict(color=COLOR_ORANGE, opacity=0.75)
    ), row=2, col=1)

    fig.update_layout(**DARK_THEME, height=270, showlegend=True,
                      legend=dict(font=dict(size=9), bgcolor='rgba(0,0,0,0)', orientation='h', y=1.08, x=0))
    fig.update_yaxes(gridcolor=COLOR_BORDER, tickfont=dict(size=8), row=1, col=1, title_text='Density')
    fig.update_yaxes(gridcolor=COLOR_BORDER, tickfont=dict(size=8), row=2, col=1, title_text='Tg (s)')
    fig.update_xaxes(gridcolor=COLOR_BORDER, tickfont=dict(size=8))
    return fig


def make_vehicle_chart():
    hist = list(st.session_state.vehicle_hist)
    x    = list(range(len(hist)))
    fig  = go.Figure(go.Scatter(
        x=x, y=hist, mode='lines+markers',
        line=dict(color=COLOR_ORANGE, width=2), marker=dict(size=4, color=COLOR_YELLOW),
        fill='tozeroy', fillcolor='rgba(255,145,0,0.10)'
    ))
    fig.update_layout(**DARK_THEME, height=140,
        yaxis=dict(gridcolor=COLOR_BORDER, tickfont=dict(size=8), title_text='Vehicles'),
        xaxis=dict(gridcolor=COLOR_BORDER, tickfont=dict(size=8), title_text='Frame'))
    return fig


def make_phase_chart(densities, active_phase, t_base, alpha):
    phases = ['NORTH', 'SOUTH', 'EAST', 'WEST']
    gts    = [min(90, max(8, t_base + alpha * d * 100)) for d in densities]
    colors = [COLOR_GREEN if i == active_phase else COLOR_CARD_BG for i in range(4)]
    ec     = [COLOR_GREEN if i == active_phase else COLOR_BORDER for i in range(4)]
    tc     = [COLOR_GREEN if i == active_phase else COLOR_TEXT_MUTED for i in range(4)]

    fig = go.Figure(go.Bar(
        x=phases, y=gts,
        marker=dict(color=colors, line=dict(color=ec, width=1.5)),
        text=[f'{g:.0f}s' for g in gts], textposition='outside',
        textfont=dict(size=10, color=tc)
    ))
    fig.update_layout(**DARK_THEME, height=180, showlegend=False,
        yaxis=dict(range=[0, 100], gridcolor=COLOR_BORDER, tickfont=dict(size=8)),
        xaxis=dict(tickfont=dict(size=9)))
    return fig


# ══════════════════════════════════════════════════════════════
# CORE PROCESSING LOOP
# ══════════════════════════════════════════════════════════════
def process_video(video_source, zone_area, alpha, t_base, skip_frames,
                  ph_video, ph_progress, ph_metrics, ph_charts,
                  ph_phases, ph_anpr, ph_log):
    """Processes video or webcam frame-by-frame and updates Streamlit placeholders."""

    if "detector" not in st.session_state:
        if BACKEND_OK:
            st.session_state.detector   = VehicleDetector()
            st.session_state.plate_det  = PlateDetector()
            st.session_state.density_calc= DensityCalculator(zone_area=zone_area)
            st.session_state.predictor  = TrafficPredictor()
            st.session_state.controller = SignalController(base_green=t_base, alpha=alpha)
        else:
            st.session_state.detector   = None

    # Resolve source (webcam int or file path)
    source = video_source
    if str(source).isdigit():
        source = int(source)

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        st.error(f"Unable to open video source: {video_source}")
        return

    total      = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if isinstance(source, (str, Path)) else 1000
    if total <= 0: total = 1000

    t_start    = time.perf_counter()
    frame_id   = 0
    phase_tick = 0
    active_ph  = 0

    st.session_state.total_frames = total

    while True:
        if st.session_state.stop_flag:
            break

        # Frame skipping
        for _ in range(skip_frames):
            cap.grab()
            frame_id += 1

        ret, frame = cap.read()
        if not ret:
            break
        frame_id += 1

        # ── INFERENCE ─────────────────────────────────────────────────────
        if BACKEND_OK and st.session_state.detector:
            processed_frame, detections = st.session_state.detector.detect(frame)
            vehicle_count = len(detections)

            density_res   = st.session_state.density_calc.evaluate(detections, processed_frame.shape)
            density       = density_res["density"]
            congestion_idx= density_res["congestion_index"]

            pred_res      = st.session_state.predictor.update(density)
            pred_density  = pred_res["predicted_density"]

            emergency     = (vehicle_count >= 15 and congestion_idx > 0.70)
            signal_res    = st.session_state.controller.evaluate(
                predicted_density=pred_density,
                congestion_index=congestion_idx,
                emergency=emergency
            )
            green_time    = signal_res["green_time"]
            signal_state  = signal_res["signal"]

            # ANPR Plate Detection
            plates = st.session_state.plate_det.detect_multiple(processed_frame, detections)
            for p in plates:
                if p.get("valid", False):
                    st.session_state.anpr_records.insert(0, {
                        "Plate": p["plate"],
                        "Conf%": int(p["confidence"] * 100),
                        "Frame": frame_id,
                        "Time":  datetime.now().strftime("%H:%M:%S"),
                        "Signal": signal_state,
                    })
                    st.session_state.anpr_records = st.session_state.anpr_records[:10]

            viz = processed_frame.copy()

        else:
            # ── DEMO FALLBACK ─────────────────────────────────────────────
            emergency     = random.random() < 0.04
            vehicle_count = max(0, int(12 + 14 * np.sin(frame_id * 0.06) + random.gauss(0, 2)))
            density       = vehicle_count / zone_area
            pred_density  = max(0.0, density + random.gauss(0.01, 0.02))
            congestion_idx= min(1.0, density * 4.0)

            signal_state  = "RED" if congestion_idx > 0.60 else ("YELLOW" if congestion_idx > 0.25 else "GREEN")
            green_time    = 90.0 if emergency else round(max(8, min(90, t_base + alpha * pred_density * 100)), 1)

            viz = cv2.resize(frame, (1280, 720))
            for i in range(min(vehicle_count, 6)):
                x1 = random.randint(20, max(21, viz.shape[1] - 140))
                y1 = random.randint(20, max(21, viz.shape[0] - 100))
                cv2.rectangle(viz, (x1, y1), (x1 + 120, y1 + 70), (0, 230, 118), 2)
                cv2.putText(viz, 'vehicle', (x1, y1 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 230, 118), 2)

            if frame_id % 7 == 0:
                plates_sample = ["DL3CAB1234", "HR26DQ8871", "UP32ET4521", "MH12AB5567", "RJ14GH0023", "KA01MN7712"]
                st.session_state.anpr_records.insert(0, {
                    "Plate": random.choice(plates_sample),
                    "Conf%": random.randint(82, 98),
                    "Frame": frame_id,
                    "Time":  datetime.now().strftime("%H:%M:%S"),
                    "Signal": signal_state,
                })
                st.session_state.anpr_records = st.session_state.anpr_records[:10]

        # ── HUD OVERLAY (Black, Green, Orange, Red, Yellow) ───────────────
        ov = viz.copy()
        cv2.rectangle(ov, (0, 0), (viz.shape[1], 110), (0, 0, 0), -1)
        viz = cv2.addWeighted(ov, 0.65, viz, 0.35, 0)

        sig_color = (0, 230, 118) if signal_state == "GREEN" else ((0, 214, 255) if signal_state == "YELLOW" else (68, 23, 255))

        cv2.putText(viz, f"URBAN PULSE v2  |  Frame {frame_id}/{total}", (16, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
        cv2.putText(viz, f"VEHICLES : {vehicle_count}", (16, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.70, (0, 230, 118), 2)
        cv2.putText(viz, f"DENSITY  : {density:.4f} veh/m2", (16, 76), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (0, 214, 255), 2)
        cv2.putText(viz, f"SIGNAL   : {signal_state} ({green_time:.1f}s)", (16, 98), cv2.FONT_HERSHEY_SIMPLEX, 0.60, sig_color, 2)

        if emergency:
            cx = viz.shape[1] // 2
            cv2.putText(viz, "!! EMERGENCY PRIORITY !!", (cx - 180, 140), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (68, 23, 255), 3)

        # ── STATE & METRIC UPDATES ────────────────────────────────────────
        st.session_state.density_hist.append(round(density, 4))
        st.session_state.pred_hist.append(round(max(0, pred_density), 4))
        st.session_state.gt_hist.append(round(green_time, 1))
        st.session_state.vehicle_hist.append(vehicle_count)

        st.session_state.last_density   = density
        st.session_state.last_gt        = green_time
        st.session_state.last_vehicles  = vehicle_count
        st.session_state.emergency      = emergency
        st.session_state.frame_count    = frame_id

        if density > 0.15:
            st.session_state.cong_events += 1

        elapsed = time.perf_counter() - t_start
        st.session_state.fps_live = round(frame_id / max(elapsed, 0.001), 1)

        # Phase cycle simulation
        phase_tick += 1
        if phase_tick > 10:
            phase_tick = 0
            active_ph = (active_ph + 1) % 4
        phase_densities = [max(0.01, density + random.gauss(d * 0.01, 0.005)) for d in [0, -1, 2, -0.5]]

        # Event Logging
        if frame_id % 20 == 0:
            msg_type = "info"
            msg = f"INT_01: {vehicle_count} vehicles | Density={density:.3f} | Tg={green_time:.1f}s"

            if congestion_idx > 0.60:
                msg_type = "orange"
                msg = f"CONGESTION SURGE: Index={congestion_idx:.2f} (Level HIGH)"

            if emergency:
                msg_type = "alert"
                msg = "EMERGENCY VEHICLE PRE-EMPTION TRIGGERED (Tg=90s)"

            st.session_state.logs.appendleft({
                "t": datetime.now().strftime("%H:%M:%S"),
                "msg": msg,
                "type": msg_type
            })

        # ── STREAMLIT PLACEHOLDER RENDER ──────────────────────────────────
        viz_rgb = cv2.cvtColor(viz, cv2.COLOR_BGR2RGB)

        with ph_video.container():
            st.image(viz_rgb, caption=f"📹 Live Feed — Frame {frame_id} / {total}", use_container_width=True)

        pct = frame_id / max(total, 1)
        with ph_progress.container():
            st.progress(min(pct, 1.0), text=f"Processing Pipeline: {frame_id}/{total} ({pct*100:.1f}%) · {st.session_state.fps_live} FPS")

        with ph_metrics.container():
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Active Vehicles", vehicle_count, f"D={density:.3f}")
            m2.metric("Green Time (Tg)", f"{green_time:.1f}s", "EMERGENCY" if emergency else f"Signal: {signal_state}")
            m3.metric("Congestion Events", st.session_state.cong_events, "Surges")
            m4.metric("Pipeline Speed", f"{st.session_state.fps_live} FPS", f"Frame {frame_id}")

        with ph_charts.container():
            st.markdown('<div class="sec-title">Traffic Density · LSTM Forecast · Signal Green Time</div>', unsafe_allow_html=True)
            st.plotly_chart(make_density_chart(), use_container_width=True, config={"displayModeBar": False})

        with ph_phases.container():
            st.markdown('<div class="sec-title">Adaptive Signal Phase Controller</div>', unsafe_allow_html=True)
            st.plotly_chart(make_phase_chart(phase_densities, active_ph, t_base, alpha), use_container_width=True, config={"displayModeBar": False})
            st.markdown(
                f'<div style="background:{COLOR_CARD_BG};border:1px solid {COLOR_BORDER};border-radius:6px;'
                f'padding:8px 12px;font-family:JetBrains Mono,monospace;font-size:11px;color:{COLOR_TEXT_MUTED}">'
                f'Tg = Base ({t_base}s) + α ({alpha}) × Density &nbsp;·&nbsp; Predicted: '
                f'<span style="color:{COLOR_YELLOW}">{pred_density:.4f}</span> &nbsp;·&nbsp; Optimal Tg: '
                f'<span style="color:{COLOR_GREEN}">{green_time:.1f}s</span></div>',
                unsafe_allow_html=True
            )

        with ph_anpr.container():
            st.markdown('<div class="sec-title">ANPR License Plate Detections</div>', unsafe_allow_html=True)
            if st.session_state.anpr_records:
                df_anpr = pd.DataFrame(st.session_state.anpr_records[:6])
                st.dataframe(
                    df_anpr,
                    hide_index=True,
                    use_container_width=True,
                    column_config={
                        "Conf%": st.column_config.ProgressColumn("Confidence", min_value=0, max_value=100, format="%d%%")
                    }
                )
            else:
                st.markdown(f"<small style='color:{COLOR_TEXT_MUTED}'>Scanning license plates...</small>", unsafe_allow_html=True)

        with ph_log.container():
            st.markdown('<div class="sec-title">System Event Log</div>', unsafe_allow_html=True)
            html = "".join(
                f'<div class="log-entry log-{e["type"]}">'
                f'<span style="color:{COLOR_TEXT_MUTED};margin-right:8px">{e["t"]}</span>'
                f'<span>{e["msg"]}</span></div>'
                for e in list(st.session_state.logs)[:8]
            )
            st.markdown(html, unsafe_allow_html=True)

    cap.release()
    st.session_state.processing = False
    st.session_state.done       = True
    st.session_state.stop_flag  = False


# ══════════════════════════════════════════════════════════════
# SIDEBAR CONTROLS
# ══════════════════════════════════════════════════════════════
with st.sidebar:
    # ── User Identity Banner ───────────────────────────────────
    if AUTH_OK and _current_user:
        dept_obj   = DEPARTMENTS.get(_current_user.department_code)
        dept_icon  = dept_obj.icon if dept_obj else "🏛️"
        dept_name  = dept_obj.short_name if dept_obj else _current_user.department_code
        role_name  = ROLES.get(_current_user.role, _current_user.role.value)
        st.markdown(f"""
        <div style='background:rgba(0,230,118,0.08);border:1px solid #1C2030;
                    border-radius:10px;padding:10px 14px;margin-bottom:8px'>
            <div style='color:#00E676;font-weight:700;font-size:1.05rem'>
                {dept_icon} {_current_user.display_name}
            </div>
            <div style='color:#8A92A6;font-size:0.78rem;margin-top:2px'>
                {role_name} · {dept_name}
            </div>
        </div>
        """, unsafe_allow_html=True)

        # Logout button
        if st.button("🔓 Logout", key="logout_btn"):
            _auth_mgr.logout(
                st.session_state.get("auth_token", ""),
                _current_user.id, _current_user.username,
                _current_user.department_code
            )
            for k in ["auth_token", "auth_user", "auth_dept", "auth_success"]:
                st.session_state.pop(k, None)
            st.rerun()

    else:
        st.markdown("<h2 style='margin-bottom:0;'>🚦 URBAN PULSE v2</h2>", unsafe_allow_html=True)
        st.markdown(f"<p style='color:{COLOR_ORANGE};font-weight:600;margin-top:0;'>Adaptive Traffic Intelligence</p>", unsafe_allow_html=True)

    st.markdown("---")

    # ── Admin Panel link (admin roles only) ───────────────────
    if AUTH_OK and _current_user and _current_user.role in (Role.SUPER_ADMIN, Role.DEPT_ADMIN):
        if st.button("🔐 Administration Panel", key="admin_panel_btn"):
            st.session_state["show_admin"] = not st.session_state.get("show_admin", False)
        st.markdown("---")

    st.markdown("### 📹 Input Source")

    # RBAC: Viewers can only use sample — no webcam or uploads
    _can_upload = (not AUTH_OK) or (not _current_user) or has_permission(_current_user.role, Perm.EXPORT_REPORTS)
    _src_options = ["Sample Image/Video"]
    if _can_upload:
        _src_options += ["Upload Video File", "Webcam (Live)"]
    input_type = st.radio("Select Input Type", _src_options)

    video_target_path = None

    if input_type == "Sample Image/Video":
        sample_img = PROJECT_ROOT / "samples" / "images" / "new-delhi-indiasep-28-2023-260nw-2371093357.webp"
        if sample_img.exists():
            video_target_path = str(sample_img)
            st.success(f"Loaded Sample: {sample_img.name}")

    elif input_type == "Upload Video File":
        uploaded = st.file_uploader("Upload Footage", type=["mp4", "avi", "mov", "mkv"])
        if uploaded:
            suffix = Path(uploaded.name).suffix
            tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
            tmp.write(uploaded.read())
            tmp.close()
            video_target_path = tmp.name

    else:
        video_target_path = "0"
        st.info("Using Webcam index 0")

    st.markdown("---")
    st.markdown("### ⚙️ Pipeline Parameters")
    zone_area   = st.slider("Zone Area (m²)", 50, 500, 200, 10)
    alpha       = st.slider("Signal α Multiplier", 0.5, 3.0, 1.25, 0.05)
    t_base      = st.slider("Base Green Time (s)", 5, 30, 15, 1)
    skip_frames = st.slider("Frame Skip", 0, 8, 1, 1, help="0 = Process every single frame")

    st.markdown("---")
    mode_text = f"🟢 Real Backend_v2 Enabled" if BACKEND_OK else "🟡 Simulation Mode"
    st.markdown(f"**{mode_text}**")

    if st.session_state.processing:
        if st.button("⏹ Stop Execution"):
            st.session_state.stop_flag = True

    st.caption(f"Processed Frames: {st.session_state.frame_count}")

# ══════════════════════════════════════════════════════════════
# ADMIN PANEL (shown when toggled, above main dashboard)
# ══════════════════════════════════════════════════════════════
if AUTH_OK and _current_user and st.session_state.get("show_admin", False):
    render_admin_panel(_auth_mgr, _current_user)
    st.markdown("---")

# ══════════════════════════════════════════════════════════════
# HEADER BAR (Black, Green, Orange, Red, Yellow)
# ══════════════════════════════════════════════════════════════
badge_html = (
    f'<span class="badge-red">● PROCESSING</span>' if st.session_state.processing
    else (f'<span class="badge-green">✓ COMPLETE</span>' if st.session_state.done else f'<span class="badge-yellow">● READY</span>')
)

# User role badge in header
_role_badge = ""
if AUTH_OK and _current_user:
    dept_obj   = DEPARTMENTS.get(_current_user.department_code)
    dept_icon  = dept_obj.icon if dept_obj else "🏛️"
    _role_badge = (f'<span style="font-family:JetBrains Mono,monospace;font-size:10px;'
                   f'color:{COLOR_ORANGE};border:1px solid {COLOR_ORANGE}44;'
                   f'border-radius:10px;padding:2px 10px;margin-right:8px">'
                   f'{dept_icon} {_current_user.username} · {_current_user.role.display()}</span>')

st.markdown(f"""
<div class="dash-header">
  <div style="display:flex;align-items:center;gap:16px">
    <div class="brand">URBAN<span>PULSE</span> <small style="font-size:12px;color:{COLOR_YELLOW}">v2.0</small></div>
    <div style="font-family:'JetBrains Mono',monospace;font-size:11px;color:{COLOR_TEXT_MUTED};letter-spacing:1.5px;padding-left:16px;border-left:1px solid {COLOR_BORDER}">
      DEEP LEARNING ADAPTIVE TRAFFIC CONTROL & ANPR
    </div>
  </div>
  <div style="display:flex;align-items:center;gap:16px">
    {badge_html}
    <span style="font-family:'JetBrains Mono',monospace;font-size:12px;color:{COLOR_GREEN};font-weight:700">
      {datetime.now().strftime('%H:%M:%S')}
    </span>
  </div>
</div>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════
# DASHBOARD STATE MACHINE
# ══════════════════════════════════════════════════════════════

# 1. Idle state
if not st.session_state.processing and not st.session_state.done:

    st.markdown(f"""
    <div style="text-align:center;padding:30px 20px;" class="info-card">
      <div style="font-size:48px;margin-bottom:10px">🚥</div>
      <div style="font-size:24px;color:{COLOR_GREEN};font-weight:700;margin-bottom:6px">
        Urban Pulse v2 — Interactive Intelligence Dashboard
      </div>
      <div style="color:{COLOR_TEXT_MUTED};font-size:14px;margin-bottom:20px">
        YOLOv8 Detection &nbsp;·&nbsp; Centroid Tracking &nbsp;·&nbsp; LSTM Density Forecast &nbsp;·&nbsp; Adaptive Signals &nbsp;·&nbsp; ANPR
      </div>
    </div>
    """, unsafe_allow_html=True)

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown(f"""
        <div class="info-card">
          <div style="color:{COLOR_GREEN};font-size:14px;font-weight:700;margin-bottom:6px">🟢 VEHICLE DETECTION</div>
          <div style="color:{COLOR_TEXT_MUTED};font-size:12px">YOLOv8n model detecting cars, buses, trucks, motorcycles, and auto-rickshaws.</div>
        </div>
        """, unsafe_allow_html=True)
    with col2:
        st.markdown(f"""
        <div class="info-card">
          <div style="color:{COLOR_YELLOW};font-size:14px;font-weight:700;margin-bottom:6px">🟡 LSTM PREDICTION</div>
          <div style="color:{COLOR_TEXT_MUTED};font-size:12px">2-layer LSTM network forecasting next-step traffic density and surge trends.</div>
        </div>
        """, unsafe_allow_html=True)
    with col3:
        st.markdown(f"""
        <div class="info-card">
          <div style="color:{COLOR_ORANGE};font-size:14px;font-weight:700;margin-bottom:6px">🟠 ADAPTIVE CONTROL</div>
          <div style="color:{COLOR_TEXT_MUTED};font-size:12px">Dynamic green wave allocation with emergency vehicle pre-emption.</div>
        </div>
        """, unsafe_allow_html=True)
    with col4:
        st.markdown(f"""
        <div class="info-card">
          <div style="color:{COLOR_RED};font-size:14px;font-weight:700;margin-bottom:6px">🔴 ANPR & ANALYTICS</div>
          <div style="color:{COLOR_TEXT_MUTED};font-size:12px">Robust license plate recognition, cumulative heatmaps, and JSON report exports.</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    if video_target_path:
        if st.button("🚀 Start Pipeline Execution", width="stretch"):
            # Log pipeline start in audit trail
            if AUTH_OK and _current_user and _auth_mgr:
                _auth_mgr.log_action(_current_user, "PIPELINE_START",
                                     f"Input: {input_type}")
            st.session_state.video_path  = video_target_path
            st.session_state.density_hist= deque(maxlen=100)
            st.session_state.pred_hist   = deque(maxlen=100)
            st.session_state.gt_hist     = deque(maxlen=100)
            st.session_state.vehicle_hist= deque(maxlen=100)
            st.session_state.logs        = deque(maxlen=20)
            st.session_state.anpr_records= []
            st.session_state.frame_count = 0
            st.session_state.cong_events = 0
            st.session_state.processing  = True
            st.session_state.done        = False
            st.session_state.stop_flag   = False
            st.rerun()

# 2. Processing state
elif st.session_state.processing:
    col_l, col_r = st.columns([1.5, 1])
    with col_l:
        ph_video    = st.empty()
        ph_progress = st.empty()
        ph_metrics  = st.empty()
        ph_charts   = st.empty()
    with col_r:
        ph_phases   = st.empty()
        ph_anpr     = st.empty()
        ph_log      = st.empty()

    process_video(
        st.session_state.video_path,
        zone_area, alpha, t_base, skip_frames,
        ph_video, ph_progress, ph_metrics, ph_charts,
        ph_phases, ph_anpr, ph_log,
    )
    st.rerun()

# 3. Done state
elif st.session_state.done:
    st.markdown(f"""
    <div style='background:rgba(0,230,118,0.15);border:1px solid {COLOR_GREEN};border-radius:8px;
         padding:12px 20px;margin-bottom:16px;font-family:JetBrains Mono,monospace;
         font-size:13px;color:{COLOR_GREEN};font-weight:700'>
      ✓ Pipeline Execution Complete — Results Summary Generated
    </div>
    """, unsafe_allow_html=True)

    d_hist = list(st.session_state.density_hist)
    g_hist = list(st.session_state.gt_hist)

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Processed Frames", f"{st.session_state.frame_count:,}")
    c2.metric("Average Density", f"{np.mean(d_hist):.4f}" if d_hist else "—", "veh/m²")
    c3.metric("Avg Green Time", f"{np.mean(g_hist):.1f}s" if g_hist else "—")
    c4.metric("Congestion Surges", st.session_state.cong_events)
    c5.metric("Plates Recognized", len(st.session_state.anpr_records))

    st.markdown("<br>", unsafe_allow_html=True)
    cl, cr = st.columns([1.6, 1])
    with cl:
        st.markdown('<div class="sec-title">Density Forecast & Signal Timeline</div>', unsafe_allow_html=True)
        st.plotly_chart(make_density_chart(), use_container_width=True, config={"displayModeBar": False})
        st.markdown('<div class="sec-title">Vehicle Tracking Count History</div>', unsafe_allow_html=True)
        st.plotly_chart(make_vehicle_chart(), use_container_width=True, config={"displayModeBar": False})
    with cr:
        st.markdown('<div class="sec-title">ANPR License Plate Log</div>', unsafe_allow_html=True)
        if st.session_state.anpr_records:
            st.dataframe(
                pd.DataFrame(st.session_state.anpr_records),
                hide_index=True,
                use_container_width=True,
                column_config={"Conf%": st.column_config.ProgressColumn("Confidence", min_value=0, max_value=100, format="%d%%")}
            )
        st.markdown('<div class="sec-title" style="margin-top:16px">Event Execution Log</div>', unsafe_allow_html=True)
        html = "".join(
            f'<div class="log-entry log-{e["type"]}">'
            f'<span style="color:{COLOR_TEXT_MUTED};margin-right:8px">{e["t"]}</span>'
            f'<span>{e["msg"]}</span></div>'
            for e in list(st.session_state.logs)
        )
        st.markdown(html, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    if st.button("🔄 Reset & Run Another Input"):
        st.session_state.done = False
        st.session_state.processing = False
        st.session_state.video_path = None
        for k in ["detector", "predictor", "controller", "plate_det", "density_calc"]:
            st.session_state.pop(k, None)
        st.rerun()

# ══════════════════════════════════════════════════════════════
# FOOTER BAR
# ══════════════════════════════════════════════════════════════
st.markdown(f"""
<div style='background:#000000;border-top:1px solid {COLOR_BORDER};padding:10px 20px;
     margin:1.5rem -1.4rem -1rem -1.4rem;display:flex;justify-content:space-between;
     font-family:JetBrains Mono,monospace;font-size:11px;color:{COLOR_TEXT_MUTED}'>
  <div style='display:flex;gap:24px'>
    <span>MODEL: <strong style="color:{COLOR_GREEN}">YOLOv8n</strong></span>
    <span>FORECAST: <strong style="color:{COLOR_YELLOW}">LSTM</strong></span>
    <span>SIGNAL: <strong style="color:{COLOR_ORANGE}">Adaptive Tg</strong></span>
    <span>ZONE: {zone_area} m²</span>
  </div>
  <div>
    Urban Pulse v2.0 &nbsp;·&nbsp; <span style="color:{COLOR_GREEN}">● SYSTEM ACTIVE</span>
    &nbsp;·&nbsp; <span style="color:{COLOR_MUTED}">🔐 RESTRICTED ACCESS</span>
  </div>
</div>
""", unsafe_allow_html=True)
