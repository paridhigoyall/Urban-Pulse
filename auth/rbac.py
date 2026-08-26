"""
Urban Pulse v2 — RBAC Configuration
=====================================
Role-Based Access Control: departments, roles, and permission matrix.

Government Departments:
  1. Traffic Police Department    — operators, analysts, viewers
  2. Municipal Corporation         — analysts, viewers
  3. Transport Department          — analysts, viewers
  4. Smart City PMU (Admins)       — super_admin, dept_admin
  5. Emergency Services            — operators, viewers
"""

from __future__ import annotations
from typing import Dict, Set
from auth.models import Role, Department

# ─────────────────────────────────────────────────────────────────
# DEPARTMENT REGISTRY
# ─────────────────────────────────────────────────────────────────
DEPARTMENTS: Dict[str, Department] = {
    "traffic_police": Department(
        code="traffic_police",
        name="Traffic Police Department",
        short_name="TPD",
        allowed_roles=[Role.OPERATOR, Role.ANALYST, Role.VIEWER],
        access_level=4,
        color="#FF9100",
        icon="🚔",
        description="Traffic enforcement and signal management authority",
    ),
    "municipal_corp": Department(
        code="municipal_corp",
        name="Municipal Corporation",
        short_name="MC",
        allowed_roles=[Role.ANALYST, Role.VIEWER],
        access_level=2,
        color="#00E676",
        icon="🏙️",
        description="Urban infrastructure and road management body",
    ),
    "transport_dept": Department(
        code="transport_dept",
        name="Transport Department",
        short_name="TD",
        allowed_roles=[Role.ANALYST, Role.VIEWER],
        access_level=2,
        color="#FFD600",
        icon="🚌",
        description="State public transport and vehicle regulation",
    ),
    "smart_city_pmu": Department(
        code="smart_city_pmu",
        name="Smart City PMU",
        short_name="SCPMU",
        allowed_roles=[Role.SUPER_ADMIN, Role.DEPT_ADMIN, Role.ANALYST],
        access_level=5,
        color="#FF1744",
        icon="🏛️",
        description="Project Management Unit — system administration",
    ),
    "emergency_svc": Department(
        code="emergency_svc",
        name="Emergency Services",
        short_name="EMS",
        allowed_roles=[Role.OPERATOR, Role.VIEWER],
        access_level=3,
        color="#FF4444",
        icon="🚨",
        description="Police, Fire, and Ambulance coordination center",
    ),
}


# ─────────────────────────────────────────────────────────────────
# PERMISSION KEYS
# ─────────────────────────────────────────────────────────────────
class Perm:
    # Dashboard views
    VIEW_LIVE_FEED        = "view_live_feed"
    VIEW_ANALYTICS        = "view_analytics"
    VIEW_HEATMAP          = "view_heatmap"
    VIEW_DENSITY          = "view_density"
    VIEW_PREDICTIONS      = "view_predictions"

    # ANPR
    VIEW_ANPR             = "view_anpr"
    EXPORT_ANPR           = "export_anpr"

    # Signal control
    VIEW_SIGNALS          = "view_signals"
    CONTROL_SIGNALS       = "control_signals"

    # Data
    EXPORT_REPORTS        = "export_reports"
    VIEW_AUDIT_LOG        = "view_audit_log"

    # Administration
    MANAGE_USERS          = "manage_users"
    MANAGE_DEPARTMENTS    = "manage_departments"
    SYSTEM_CONFIG         = "system_config"


# ─────────────────────────────────────────────────────────────────
# PERMISSION MATRIX — role → set of allowed permissions
# ─────────────────────────────────────────────────────────────────
PERMISSIONS: Dict[str, Set[str]] = {

    Role.SUPER_ADMIN: {
        Perm.VIEW_LIVE_FEED,
        Perm.VIEW_ANALYTICS,
        Perm.VIEW_HEATMAP,
        Perm.VIEW_DENSITY,
        Perm.VIEW_PREDICTIONS,
        Perm.VIEW_ANPR,
        Perm.EXPORT_ANPR,
        Perm.VIEW_SIGNALS,
        Perm.CONTROL_SIGNALS,
        Perm.EXPORT_REPORTS,
        Perm.VIEW_AUDIT_LOG,
        Perm.MANAGE_USERS,
        Perm.MANAGE_DEPARTMENTS,
        Perm.SYSTEM_CONFIG,
    },

    Role.DEPT_ADMIN: {
        Perm.VIEW_LIVE_FEED,
        Perm.VIEW_ANALYTICS,
        Perm.VIEW_HEATMAP,
        Perm.VIEW_DENSITY,
        Perm.VIEW_PREDICTIONS,
        Perm.VIEW_ANPR,
        Perm.EXPORT_ANPR,
        Perm.VIEW_SIGNALS,
        Perm.EXPORT_REPORTS,
        Perm.VIEW_AUDIT_LOG,
        Perm.MANAGE_USERS,       # own dept only (enforced in auth_manager)
    },

    Role.OPERATOR: {
        Perm.VIEW_LIVE_FEED,
        Perm.VIEW_ANALYTICS,
        Perm.VIEW_HEATMAP,
        Perm.VIEW_DENSITY,
        Perm.VIEW_PREDICTIONS,
        Perm.VIEW_ANPR,
        Perm.VIEW_SIGNALS,
        Perm.CONTROL_SIGNALS,
        Perm.EXPORT_REPORTS,
    },

    Role.ANALYST: {
        Perm.VIEW_LIVE_FEED,
        Perm.VIEW_ANALYTICS,
        Perm.VIEW_HEATMAP,
        Perm.VIEW_DENSITY,
        Perm.VIEW_PREDICTIONS,
        Perm.VIEW_ANPR,
        Perm.VIEW_SIGNALS,
        Perm.EXPORT_REPORTS,
        Perm.EXPORT_ANPR,
    },

    Role.VIEWER: {
        Perm.VIEW_LIVE_FEED,
        Perm.VIEW_ANALYTICS,
        Perm.VIEW_DENSITY,
        Perm.VIEW_SIGNALS,
    },
}

# Friendly role display names
ROLES: Dict[str, str] = {
    Role.SUPER_ADMIN:  "System Administrator",
    Role.DEPT_ADMIN:   "Department Administrator",
    Role.OPERATOR:     "Traffic Operator",
    Role.ANALYST:      "Data Analyst",
    Role.VIEWER:       "Read-Only Viewer",
}


def has_permission(user_role: Role, permission: str) -> bool:
    """Check if a given role has the specified permission."""
    return permission in PERMISSIONS.get(user_role, set())
