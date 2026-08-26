"""
Urban Pulse v2 — Authentication & RBAC Package
===============================================
Government-grade multi-department access control.
"""

from auth.models import User, Department, AuditEvent, Role
from auth.rbac import DEPARTMENTS, ROLES, PERMISSIONS, has_permission
from auth.session import SessionManager
from auth.auth_manager import AuthManager

__all__ = [
    "User",
    "Department",
    "AuditEvent",
    "Role",
    "DEPARTMENTS",
    "ROLES",
    "PERMISSIONS",
    "has_permission",
    "SessionManager",
    "AuthManager",
]
