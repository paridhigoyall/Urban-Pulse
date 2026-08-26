"""
Urban Pulse v2 — Auth Data Models
===================================
Core dataclasses for users, departments, roles, and audit events.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional, List
from enum import Enum


# ─────────────────────────────────────────────────────────────────
# ROLE ENUM
# ─────────────────────────────────────────────────────────────────
class Role(str, Enum):
    SUPER_ADMIN  = "super_admin"
    DEPT_ADMIN   = "dept_admin"
    OPERATOR     = "operator"
    ANALYST      = "analyst"
    VIEWER       = "viewer"

    def display(self) -> str:
        return self.value.replace("_", " ").title()


# ─────────────────────────────────────────────────────────────────
# USER MODEL
# ─────────────────────────────────────────────────────────────────
@dataclass
class User:
    id:               int
    username:         str
    hashed_password:  str
    department_code:  str
    role:             Role
    full_name:        str        = ""
    email:            str        = ""
    badge_number:     str        = ""
    is_active:        bool       = True
    failed_attempts:  int        = 0
    locked_until:     Optional[datetime] = None
    last_login:       Optional[datetime] = None
    created_at:       datetime   = field(default_factory=datetime.utcnow)

    @property
    def display_name(self) -> str:
        return self.full_name or self.username

    @property
    def is_locked(self) -> bool:
        if self.locked_until is None:
            return False
        return datetime.utcnow() < self.locked_until

    def to_dict(self) -> dict:
        return {
            "id":             self.id,
            "username":       self.username,
            "department":     self.department_code,
            "role":           self.role.value,
            "full_name":      self.full_name,
            "email":          self.email,
            "badge_number":   self.badge_number,
            "is_active":      self.is_active,
            "last_login":     str(self.last_login) if self.last_login else None,
        }


# ─────────────────────────────────────────────────────────────────
# DEPARTMENT MODEL
# ─────────────────────────────────────────────────────────────────
@dataclass
class Department:
    code:          str
    name:          str
    short_name:    str
    allowed_roles: List[Role]
    access_level:  int          # 1=lowest, 5=highest
    color:         str          = "#00E676"
    icon:          str          = "🏛️"
    description:   str          = ""

    def can_assign_role(self, role: Role) -> bool:
        return role in self.allowed_roles


# ─────────────────────────────────────────────────────────────────
# AUDIT EVENT MODEL
# ─────────────────────────────────────────────────────────────────
@dataclass
class AuditEvent:
    id:          int
    timestamp:   datetime
    user_id:     int
    username:    str
    department:  str
    action:      str
    details:     str
    ip_address:  str
    success:     bool
    row_hash:    str            = ""   # SHA-256 tamper-evidence chain

    def to_dict(self) -> dict:
        return {
            "id":         self.id,
            "timestamp":  str(self.timestamp),
            "username":   self.username,
            "department": self.department,
            "action":     self.action,
            "details":    self.details,
            "ip_address": self.ip_address,
            "success":    self.success,
        }
