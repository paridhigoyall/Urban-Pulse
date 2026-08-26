"""
Urban Pulse v2 — Admin Panel
==============================
Accessible only to super_admin and dept_admin roles.
Features:
  - User management (create / deactivate / reset password)
  - Audit log viewer with filters and CSV export
  - Department access summary
"""

from __future__ import annotations
import sys
import time
import secrets
import string
from pathlib import Path
from datetime import datetime

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from auth.models import User, Role
from auth.auth_manager import AuthManager
from auth.rbac import DEPARTMENTS, ROLES, Perm, has_permission

C_GREEN  = "#00E676"
C_ORANGE = "#FF9100"
C_RED    = "#FF1744"
C_YELLOW = "#FFD600"
C_CARD   = "#10121A"
C_BORDER = "#1C2030"
C_MUTED  = "#8A92A6"


def _gen_temp_password(length: int = 16) -> str:
    """Generate a cryptographically secure temporary password."""
    alphabet = string.ascii_letters + string.digits + "!@#$%^&*"
    return "".join(secrets.choice(alphabet) for _ in range(length))


def render_admin_panel(auth_manager: AuthManager, current_user: User):
    """Render the full admin panel. Call this inside a Streamlit page."""

    role = current_user.role
    is_super = role == Role.SUPER_ADMIN
    dept_filter = None if is_super else current_user.department_code

    st.markdown(f"""
    <div style='background:{C_CARD};border:1px solid {C_BORDER};border-radius:12px;
                padding:1.2rem 1.5rem;margin-bottom:1.2rem;'>
        <span style='color:{C_RED};font-size:1.3rem;font-weight:700;letter-spacing:1px'>
            🔐 ADMINISTRATION PANEL
        </span>
        <span style='color:{C_MUTED};font-size:0.85rem;margin-left:1rem'>
            {ROLES.get(role, role.value)} — {current_user.display_name}
        </span>
    </div>
    """, unsafe_allow_html=True)

    tab_users, tab_audit, tab_depts = st.tabs(
        ["👥 User Management", "📋 Audit Log", "🏛️ Departments"]
    )

    # ══════════════════════════════════════════════════════════════
    # TAB 1 — User Management
    # ══════════════════════════════════════════════════════════════
    with tab_users:
        col_list, col_create = st.columns([3, 2], gap="large")

        with col_list:
            st.markdown(f"#### 👥 {'All Users' if is_super else 'Department Users'}")
            users = auth_manager.list_users(dept_code=dept_filter)

            if not users:
                st.info("No users found.")
            else:
                for u in users:
                    dept_info = DEPARTMENTS.get(u.department_code)
                    dept_icon = dept_info.icon if dept_info else "🏛️"
                    status_color = C_GREEN if u.is_active else C_RED
                    status_text  = "Active" if u.is_active else "Disabled"
                    locked_text  = " 🔒 LOCKED" if u.is_locked else ""

                    with st.expander(
                        f"{dept_icon} {u.username}  •  {u.role.display()}  •  {status_text}{locked_text}"
                    ):
                        st.markdown(f"""
                        <div style='font-size:0.88rem;color:{C_MUTED}'>
                            <b style='color:#E0E6F0'>Full Name:</b> {u.full_name or '—'}<br>
                            <b style='color:#E0E6F0'>Badge:</b> {u.badge_number or '—'}<br>
                            <b style='color:#E0E6F0'>Email:</b> {u.email or '—'}<br>
                            <b style='color:#E0E6F0'>Department:</b> {dept_info.name if dept_info else u.department_code}<br>
                            <b style='color:#E0E6F0'>Last Login:</b> {str(u.last_login)[:19] if u.last_login else 'Never'}<br>
                            <b style='color:#E0E6F0'>Failed Attempts:</b> {u.failed_attempts}
                        </div>
                        """, unsafe_allow_html=True)

                        c1, c2, c3 = st.columns(3)
                        with c1:
                            if u.is_active and u.id != current_user.id:
                                if st.button(f"🚫 Deactivate", key=f"deact_{u.id}"):
                                    auth_manager.deactivate_user(u.id)
                                    auth_manager.log_action(
                                        current_user, "ADMIN_DEACTIVATE",
                                        f"Deactivated user: {u.username}"
                                    )
                                    st.success(f"User {u.username} deactivated.")
                                    st.rerun()
                        with c2:
                            if st.button(f"🔑 Reset PW", key=f"reset_{u.id}"):
                                temp_pw = _gen_temp_password()
                                auth_manager.reset_password(u.id, temp_pw)
                                auth_manager.log_action(
                                    current_user, "ADMIN_RESET_PW",
                                    f"Password reset for: {u.username}"
                                )
                                st.success(f"Temp password: `{temp_pw}`")
                                st.warning("⚠️ Share securely — visible only once!")

        with col_create:
            st.markdown("#### ➕ Create New User")
            with st.form("create_user_form"):
                new_username = st.text_input("Username*", placeholder="e.g. tpd_officer2")
                new_fullname = st.text_input("Full Name", placeholder="Inspector R. Sharma")
                new_email    = st.text_input("Email", placeholder="r.sharma@tpd.gov.in")
                new_badge    = st.text_input("Badge / Employee ID")

                # Dept selector
                if is_super:
                    dept_options = list(DEPARTMENTS.keys())
                else:
                    dept_options = [current_user.department_code]
                selected_dept = st.selectbox(
                    "Department*",
                    dept_options,
                    format_func=lambda k: f"{DEPARTMENTS[k].icon} {DEPARTMENTS[k].name}",
                )

                # Role selector (filtered by dept's allowed roles)
                allowed = [r.value for r in DEPARTMENTS[selected_dept].allowed_roles]
                # super_admin can only assign their own dept
                if not is_super:
                    allowed = [r for r in allowed if r != Role.SUPER_ADMIN.value]
                selected_role = st.selectbox(
                    "Role*",
                    allowed,
                    format_func=lambda r: ROLES.get(Role(r), r),
                )

                use_temp = st.checkbox("Generate temporary password", value=True)
                if not use_temp:
                    manual_pw = st.text_input("Password*", type="password")
                else:
                    manual_pw = None

                submitted = st.form_submit_button("✅ Create User")

                if submitted:
                    if not new_username:
                        st.error("Username is required.")
                    else:
                        pw = manual_pw if not use_temp else _gen_temp_password()
                        try:
                            auth_manager.create_user(
                                username=new_username.strip(),
                                password=pw,
                                dept_code=selected_dept,
                                role=Role(selected_role),
                                full_name=new_fullname,
                                email=new_email,
                                badge_number=new_badge,
                            )
                            auth_manager.log_action(
                                current_user, "ADMIN_CREATE_USER",
                                f"Created user: {new_username} [{selected_dept}/{selected_role}]"
                            )
                            st.success(f"✅ User **{new_username}** created!")
                            if use_temp:
                                st.info(f"🔑 Temp password: `{pw}`")
                                st.warning("Share this password via secure channel only.")
                            st.rerun()
                        except ValueError as e:
                            st.error(f"❌ {e}")
                        except Exception as e:
                            st.error(f"❌ Error: {e}")

    # ══════════════════════════════════════════════════════════════
    # TAB 2 — Audit Log
    # ══════════════════════════════════════════════════════════════
    with tab_audit:
        st.markdown("#### 📋 Tamper-Evident Audit Trail")
        st.caption("All rows are SHA-256 hash-chained. Any tampering breaks the chain.")

        c1, c2, c3 = st.columns(3)
        with c1:
            user_filter = st.text_input("Filter by username", "")
        with c2:
            action_filter = st.selectbox(
                "Filter by action",
                ["", "LOGIN_SUCCESS", "LOGIN_FAIL", "LOGOUT",
                 "PIPELINE_START", "PIPELINE_STOP", "DATA_EXPORT",
                 "SIGNAL_CHANGE", "ADMIN_CREATE_USER", "ADMIN_DEACTIVATE",
                 "ADMIN_RESET_PW"],
            )
        with c3:
            limit = st.number_input("Max rows", 50, 1000, 200, 50)

        events = auth_manager.get_audit_log(
            limit=int(limit),
            username_filter=user_filter,
            action_filter=action_filter,
        )

        if not events:
            st.info("No audit events found for these filters.")
        else:
            df = pd.DataFrame(events)
            df = df[["timestamp", "username", "department", "action",
                      "details", "ip_address", "success"]]
            df["success"] = df["success"].map({1: "✅", 0: "❌", True: "✅", False: "❌"})
            df.columns = ["Timestamp", "User", "Department",
                          "Action", "Details", "IP", "OK"]

            st.dataframe(df, use_container_width=True, height=400)

            csv = df.to_csv(index=False)
            st.download_button(
                "📥 Export Audit Log (CSV)",
                data=csv,
                file_name=f"audit_log_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv",
            )
            auth_manager.log_action(
                current_user, "VIEW_AUDIT_LOG",
                f"Viewed {len(events)} events"
            )

    # ══════════════════════════════════════════════════════════════
    # TAB 3 — Departments
    # ══════════════════════════════════════════════════════════════
    with tab_depts:
        st.markdown("#### 🏛️ Department Access Summary")
        for code, dept in DEPARTMENTS.items():
            users_in_dept = auth_manager.list_users(dept_code=code)
            active_count  = sum(1 for u in users_in_dept if u.is_active)

            with st.expander(f"{dept.icon} {dept.name}  ({active_count} active users)"):
                st.markdown(f"""
                <div style='font-size:0.88rem'>
                    <b>Code:</b> {dept.code} &nbsp;|&nbsp;
                    <b>Short Name:</b> {dept.short_name} &nbsp;|&nbsp;
                    <b>Access Level:</b> {'⭐' * dept.access_level}<br>
                    <b>Description:</b> {dept.description}<br>
                    <b>Allowed Roles:</b> {', '.join(r.display() for r in dept.allowed_roles)}
                </div>
                """, unsafe_allow_html=True)

                if users_in_dept:
                    rows = [
                        {
                            "Username":   u.username,
                            "Full Name":  u.full_name or "—",
                            "Role":       u.role.display(),
                            "Active":     "✅" if u.is_active else "❌",
                            "Last Login": str(u.last_login)[:16] if u.last_login else "Never",
                        }
                        for u in users_in_dept
                    ]
                    st.dataframe(pd.DataFrame(rows), use_container_width=True)
