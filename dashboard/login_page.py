"""
Urban Pulse v2 — Login Page
==============================
Full-screen branded government login gate with:
  - Department-aware authentication
  - Brute-force lockout display
  - Show/hide password toggle
  - Session state JWT management
"""

from __future__ import annotations
import sys
import time
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from auth.auth_manager import AuthManager
from auth.rbac import DEPARTMENTS

# ─────────────────────────────────────────────────────────────────
# COLOR PALETTE (matches dashboard)
# ─────────────────────────────────────────────────────────────────
C_BLACK   = "#08090C"
C_CARD    = "#10121A"
C_BORDER  = "#1C2030"
C_GREEN   = "#00E676"
C_ORANGE  = "#FF9100"
C_RED     = "#FF1744"
C_YELLOW  = "#FFD600"
C_MUTED   = "#8A92A6"

LOGIN_CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Rajdhani:wght@500;600;700&family=JetBrains+Mono:wght@400;700&display=swap');

html, body, [class*="css"] {{ font-family: 'Rajdhani', sans-serif; }}
.stApp {{ background-color: {C_BLACK} !important; }}
#MainMenu, footer, header {{ visibility: hidden; }}
.block-container {{ max-width: 480px !important; margin: 0 auto !important; padding-top: 2rem !important; }}

/* Card */
.login-card {{
    background: {C_CARD};
    border: 1px solid {C_BORDER};
    border-radius: 16px;
    padding: 2.5rem 2rem;
    box-shadow: 0 0 40px rgba(0,230,118,0.08), 0 8px 40px rgba(0,0,0,0.6);
}}

/* Header */
.login-logo {{
    font-family: 'Rajdhani', sans-serif;
    font-size: 2.4rem;
    font-weight: 700;
    text-align: center;
    color: {C_GREEN};
    letter-spacing: 2px;
    margin-bottom: 0.1rem;
}}
.login-subtitle {{
    text-align: center;
    color: {C_MUTED};
    font-size: 0.85rem;
    margin-bottom: 1.8rem;
    text-transform: uppercase;
    letter-spacing: 1px;
}}
.dept-badge {{
    display: inline-block;
    background: rgba(0,230,118,0.12);
    border: 1px solid {C_GREEN}44;
    color: {C_GREEN};
    border-radius: 20px;
    padding: 2px 12px;
    font-size: 0.78rem;
    font-weight: 600;
    letter-spacing: 0.5px;
    margin: 0.2rem;
}}
/* Input fields */
.stTextInput > div > div > input {{
    background: #181C28 !important;
    border: 1px solid {C_BORDER} !important;
    border-radius: 8px !important;
    color: #E0E6F0 !important;
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 0.95rem !important;
    padding: 0.7rem 1rem !important;
}}
.stTextInput > div > div > input:focus {{
    border-color: {C_GREEN} !important;
    box-shadow: 0 0 0 2px {C_GREEN}22 !important;
}}
/* Button */
.stButton > button {{
    width: 100% !important;
    background: linear-gradient(135deg, {C_GREEN}, #00B050) !important;
    color: #08090C !important;
    border: none !important;
    border-radius: 8px !important;
    font-family: 'Rajdhani', sans-serif !important;
    font-weight: 700 !important;
    font-size: 1.05rem !important;
    letter-spacing: 1.5px !important;
    padding: 0.65rem !important;
    text-transform: uppercase !important;
    transition: all 0.2s ease !important;
    cursor: pointer !important;
}}
.stButton > button:hover {{
    background: linear-gradient(135deg, #00FF85, {C_GREEN}) !important;
    box-shadow: 0 0 20px {C_GREEN}55 !important;
    transform: translateY(-1px) !important;
}}
/* Alert boxes */
.stAlert {{ border-radius: 8px !important; }}

/* Divider */
.login-divider {{
    border: none;
    border-top: 1px solid {C_BORDER};
    margin: 1.2rem 0;
}}
.security-badge {{
    text-align: center;
    color: {C_MUTED};
    font-size: 0.75rem;
    margin-top: 1.2rem;
    letter-spacing: 0.5px;
}}
.lockout-bar {{
    background: rgba(255,23,68,0.12);
    border: 1px solid {C_RED}66;
    border-radius: 8px;
    padding: 0.7rem 1rem;
    color: {C_RED};
    font-size: 0.88rem;
    text-align: center;
    margin-bottom: 1rem;
}}
.warning-bar {{
    background: rgba(255,145,0,0.12);
    border: 1px solid {C_ORANGE}66;
    border-radius: 8px;
    padding: 0.55rem 1rem;
    color: {C_ORANGE};
    font-size: 0.82rem;
    text-align: center;
    margin-bottom: 0.8rem;
}}
</style>
"""

DEPT_ICONS = {d.code: d.icon for d in DEPARTMENTS.values()}
DEPT_NAMES = {d.code: d.short_name for d in DEPARTMENTS.values()}


def render_login_page(auth_manager: AuthManager) -> bool:
    """
    Render the login page. Returns True when authentication succeeds
    (caller should st.rerun() immediately after).
    """
    st.markdown(LOGIN_CSS, unsafe_allow_html=True)

    # Centre column layout
    _, col, _ = st.columns([1, 3, 1])

    with col:
        st.markdown('<div class="login-card">', unsafe_allow_html=True)

        # ── Logo / Header ─────────────────────────────────────
        st.markdown(
            '<div class="login-logo">🚦 URBAN PULSE</div>'
            '<div class="login-subtitle">Traffic Intelligence Platform — v2</div>',
            unsafe_allow_html=True,
        )

        # Department badges
        badges = " ".join(
            f'<span class="dept-badge">{d.icon} {d.short_name}</span>'
            for d in DEPARTMENTS.values()
        )
        st.markdown(
            f'<div style="text-align:center;margin-bottom:1.5rem">{badges}</div>',
            unsafe_allow_html=True,
        )

        # ── Warning: default JWT secret ───────────────────────
        from auth.session import SessionManager
        if SessionManager.is_default_secret():
            st.markdown(
                '<div class="warning-bar">⚠️ Default JWT secret active — '
                'set URBAN_PULSE_JWT_SECRET for production</div>',
                unsafe_allow_html=True,
            )

        # ── Login Form ────────────────────────────────────────
        with st.form("login_form", clear_on_submit=False):
            username = st.text_input(
                "👤 Username",
                placeholder="Enter your username",
                key="login_username",
            )
            password = st.text_input(
                "🔑 Password",
                type="password",
                placeholder="Enter your password",
                key="login_password",
            )
            submitted = st.form_submit_button("🔐  SECURE LOGIN")

        # ── Handle submission ─────────────────────────────────
        if submitted:
            if not username or not password:
                st.error("Please enter both username and password.")
            else:
                with st.spinner("Authenticating…"):
                    time.sleep(0.4)   # subtle delay (anti-timing attack)
                    token, message = auth_manager.authenticate(
                        username.strip(), password, ip_address="streamlit-session"
                    )

                if token:
                    user = auth_manager.validate_token(token)
                    # Store in session state
                    st.session_state["auth_token"]   = token
                    st.session_state["auth_user"]    = user
                    st.session_state["auth_dept"]    = DEPARTMENTS.get(user.department_code)
                    st.session_state["auth_success"] = True
                    st.success(f"✅ Welcome, {user.display_name}!")
                    time.sleep(0.5)
                    return True
                else:
                    if "locked" in message.lower():
                        st.markdown(
                            f'<div class="lockout-bar">🔒 {message}</div>',
                            unsafe_allow_html=True,
                        )
                    else:
                        st.error(f"❌ {message}")

        st.markdown('<hr class="login-divider"/>', unsafe_allow_html=True)
        st.markdown(
            '<div class="security-badge">'
            '🛡️ RESTRICTED ACCESS — AUTHORISED GOVERNMENT PERSONNEL ONLY<br>'
            'All access attempts are logged and monitored'
            '</div>',
            unsafe_allow_html=True,
        )
        st.markdown('</div>', unsafe_allow_html=True)   # close login-card

    return False
