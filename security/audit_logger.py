"""
Urban Pulse v2 — Audit Logger (Standalone)
============================================
Thin wrapper around AuthManager's audit trail for use by
non-auth modules (e.g., dashboard pipeline events).
"""

from __future__ import annotations
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from auth.models import User


class AuditLogger:
    """
    Convenience class for logging application events to the audit trail.
    Requires an initialized AuthManager instance.
    """

    def __init__(self, auth_manager):
        self._mgr = auth_manager

    def log(self, user: "User", action: str, details: str = "", ip: str = "dashboard"):
        """Log a user action to the tamper-evident audit trail."""
        self._mgr.log_action(user, action, details, ip)

    def log_pipeline_start(self, user: "User", source: str):
        self.log(user, "PIPELINE_START", f"Input source: {source}")

    def log_pipeline_stop(self, user: "User"):
        self.log(user, "PIPELINE_STOP", "Pipeline stopped by user")

    def log_export(self, user: "User", export_type: str, path: str = ""):
        self.log(user, "DATA_EXPORT", f"Type: {export_type}, Path: {path}")

    def log_signal_change(self, user: "User", intersection: str, new_phase: str):
        self.log(user, "SIGNAL_CHANGE",
                 f"Intersection: {intersection}, New phase: {new_phase}")

    def log_admin_action(self, user: "User", action: str, target_user: str):
        self.log(user, f"ADMIN_{action.upper()}", f"Target user: {target_user}")
