"""
Urban Pulse v2 — Authentication Manager
=========================================
SQLite-backed user management with bcrypt password hashing, 
brute-force lockout, and full audit trail integration.
"""

from __future__ import annotations
import os
import sqlite3
import secrets
import hashlib
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional, List, Tuple

try:
    import bcrypt
    BCRYPT_AVAILABLE = True
except ImportError:
    BCRYPT_AVAILABLE = False
    import hashlib as _hashlib

from auth.models import User, AuditEvent, Role
from auth.rbac import DEPARTMENTS, PERMISSIONS, Perm, has_permission
from auth.session import SessionManager

# ─────────────────────────────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────────────────────────────
DB_PATH          = Path(os.environ.get("URBAN_PULSE_AUTH_DB", "auth.db"))
MAX_FAILED_TRIES = 5
LOCKOUT_MINUTES  = 15
SALT_ROUNDS      = 12


def _hash_password(password: str) -> str:
    if BCRYPT_AVAILABLE:
        salt = bcrypt.gensalt(rounds=SALT_ROUNDS)
        return bcrypt.hashpw(password.encode(), salt).decode()
    # Fallback: PBKDF2-HMAC-SHA256 (secure but not bcrypt)
    salt = secrets.token_hex(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode(), salt.encode(), 200_000)
    return f"pbkdf2:{salt}:{dk.hex()}"


def _verify_password(password: str, hashed: str) -> bool:
    if BCRYPT_AVAILABLE and not hashed.startswith("pbkdf2:"):
        return bcrypt.checkpw(password.encode(), hashed.encode())
    # PBKDF2 fallback
    try:
        _, salt, dk_hex = hashed.split(":", 2)
        dk = hashlib.pbkdf2_hmac("sha256", password.encode(), salt.encode(), 200_000)
        return secrets.compare_digest(dk.hex(), dk_hex)
    except Exception:
        return False


class AuthManager:
    """
    Central authentication and user management class.
    Thread-safe via check_same_thread=False + WAL mode.
    """

    def __init__(self, db_path: Path = DB_PATH):
        self.db_path = Path(db_path)
        self._init_db()
        self._seed_defaults()

    # ─────────────────────────────────────────────────────────────
    # DB INIT
    # ─────────────────────────────────────────────────────────────
    def _conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA foreign_keys=ON")
        return conn

    def _init_db(self):
        with self._conn() as conn:
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS users (
                    id              INTEGER PRIMARY KEY AUTOINCREMENT,
                    username        TEXT    UNIQUE NOT NULL,
                    hashed_password TEXT    NOT NULL,
                    department_code TEXT    NOT NULL,
                    role            TEXT    NOT NULL,
                    full_name       TEXT    DEFAULT '',
                    email           TEXT    DEFAULT '',
                    badge_number    TEXT    DEFAULT '',
                    is_active       INTEGER DEFAULT 1,
                    failed_attempts INTEGER DEFAULT 0,
                    locked_until    TEXT    DEFAULT NULL,
                    last_login      TEXT    DEFAULT NULL,
                    created_at      TEXT    DEFAULT (datetime('now'))
                );

                CREATE TABLE IF NOT EXISTS audit_log (
                    id          INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp   TEXT    NOT NULL,
                    user_id     INTEGER NOT NULL,
                    username    TEXT    NOT NULL,
                    department  TEXT    NOT NULL,
                    action      TEXT    NOT NULL,
                    details     TEXT    DEFAULT '',
                    ip_address  TEXT    DEFAULT 'unknown',
                    success     INTEGER DEFAULT 1,
                    row_hash    TEXT    DEFAULT ''
                );

                CREATE INDEX IF NOT EXISTS idx_users_username ON users(username);
                CREATE INDEX IF NOT EXISTS idx_audit_ts ON audit_log(timestamp);
                CREATE INDEX IF NOT EXISTS idx_audit_user ON audit_log(username);
            """)

    # ─────────────────────────────────────────────────────────────
    # DEFAULT SEED USERS (first-boot only)
    # ─────────────────────────────────────────────────────────────
    def _seed_defaults(self):
        defaults = [
            ("admin",     "UrbanPulse@Admin#2025",   "smart_city_pmu", Role.SUPER_ADMIN,
             "System Administrator", "admin@urbanpulse.gov", "SCP-001"),
            ("tpd_op",    "Traffic@Op#2025",          "traffic_police", Role.OPERATOR,
             "Traffic Control Room", "ops@tpd.gov", "TPD-001"),
            ("mc_analyst","Municipal@View#2025",       "municipal_corp", Role.ANALYST,
             "MC Analytics Desk", "analytics@mc.gov", "MC-001"),
            ("td_analyst","Transport@View#2025",       "transport_dept", Role.ANALYST,
             "Transport Analyst", "analyst@td.gov", "TD-001"),
            ("ems_viewer","Emergency@View#2025",       "emergency_svc",  Role.VIEWER,
             "EMS Control", "control@ems.gov", "EMS-001"),
        ]

        with self._conn() as conn:
            existing = conn.execute("SELECT COUNT(*) FROM users").fetchone()[0]
            if existing > 0:
                return   # already seeded

        print("\n" + "=" * 60)
        print("  URBAN PULSE v2 — FIRST BOOT CREDENTIALS")
        print("  CHANGE ALL PASSWORDS IMMEDIATELY AFTER LOGIN")
        print("=" * 60)

        for username, password, dept, role, full_name, email, badge in defaults:
            self.create_user(username, password, dept, role, full_name, email, badge)
            print(f"  [{dept.upper()[:4]}] {username:15s} → {password}")

        print("=" * 60 + "\n")

    # ─────────────────────────────────────────────────────────────
    # USER CRUD
    # ─────────────────────────────────────────────────────────────
    def create_user(
        self,
        username:     str,
        password:     str,
        dept_code:    str,
        role:         Role,
        full_name:    str = "",
        email:        str = "",
        badge_number: str = "",
    ) -> User:
        """Create a new user. Raises ValueError on duplicate username."""
        if dept_code not in DEPARTMENTS:
            raise ValueError(f"Unknown department: {dept_code}")
        dept = DEPARTMENTS[dept_code]
        if role not in dept.allowed_roles:
            raise ValueError(f"Role '{role}' not allowed for dept '{dept_code}'")

        hashed = _hash_password(password)
        with self._conn() as conn:
            cur = conn.execute(
                """INSERT INTO users
                   (username, hashed_password, department_code, role,
                    full_name, email, badge_number)
                   VALUES (?,?,?,?,?,?,?)""",
                (username, hashed, dept_code, role.value,
                 full_name, email, badge_number),
            )
            user_id = cur.lastrowid

        return self.get_user_by_id(user_id)

    def get_user_by_id(self, user_id: int) -> Optional[User]:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT * FROM users WHERE id=?", (user_id,)
            ).fetchone()
        return self._row_to_user(row) if row else None

    def get_user_by_username(self, username: str) -> Optional[User]:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT * FROM users WHERE username=?", (username,)
            ).fetchone()
        return self._row_to_user(row) if row else None

    def list_users(self, dept_code: Optional[str] = None) -> List[User]:
        with self._conn() as conn:
            if dept_code:
                rows = conn.execute(
                    "SELECT * FROM users WHERE department_code=? ORDER BY username",
                    (dept_code,)
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM users ORDER BY department_code, username"
                ).fetchall()
        return [self._row_to_user(r) for r in rows]

    def deactivate_user(self, user_id: int) -> bool:
        with self._conn() as conn:
            conn.execute(
                "UPDATE users SET is_active=0 WHERE id=?", (user_id,)
            )
        return True

    def reset_password(self, user_id: int, new_password: str) -> bool:
        hashed = _hash_password(new_password)
        with self._conn() as conn:
            conn.execute(
                "UPDATE users SET hashed_password=?, failed_attempts=0, locked_until=NULL WHERE id=?",
                (hashed, user_id)
            )
        return True

    def change_password(self, user_id: int, old_password: str, new_password: str) -> bool:
        user = self.get_user_by_id(user_id)
        if not user:
            return False
        if not _verify_password(old_password, user.hashed_password):
            return False
        return self.reset_password(user_id, new_password)

    # ─────────────────────────────────────────────────────────────
    # AUTHENTICATION
    # ─────────────────────────────────────────────────────────────
    def authenticate(
        self,
        username:   str,
        password:   str,
        ip_address: str = "unknown",
    ) -> Tuple[Optional[str], str]:
        """
        Authenticate a user. Returns (access_token, message).
        access_token is None on failure.
        """
        user = self.get_user_by_username(username)

        if user is None:
            self._audit(0, "unknown", "unknown", "LOGIN_FAIL",
                        f"No such user: {username}", ip_address, False)
            return None, "Invalid username or password."

        if not user.is_active:
            self._audit(user.id, username, user.department_code,
                        "LOGIN_FAIL", "Account disabled", ip_address, False)
            return None, "Account is disabled. Contact your administrator."

        if user.is_locked:
            remaining = int((user.locked_until - datetime.now(timezone.utc)).total_seconds() / 60) + 1
            return None, f"Account locked. Try again in {remaining} minute(s)."

        if not _verify_password(password, user.hashed_password):
            self._increment_failed(user)
            attempts_left = max(0, MAX_FAILED_TRIES - (user.failed_attempts + 1))
            self._audit(user.id, username, user.department_code,
                        "LOGIN_FAIL", f"Wrong password (attempt {user.failed_attempts + 1})",
                        ip_address, False)
            if attempts_left == 0:
                return None, (f"Account locked for {LOCKOUT_MINUTES} minutes "
                              f"due to too many failed attempts.")
            return None, f"Invalid username or password. {attempts_left} attempt(s) remaining."

        # ── Success ──
        self._reset_failed(user)
        self._update_last_login(user.id)
        token = SessionManager.create_access_token(
            user.id, user.username, user.department_code, user.role.value
        )
        self._audit(user.id, username, user.department_code,
                    "LOGIN_SUCCESS", "Authenticated successfully", ip_address, True)
        return token, "Login successful."

    def validate_token(self, token: str) -> Optional[User]:
        """Validate a JWT and return the corresponding User, or None."""
        payload = SessionManager.validate_token(token)
        if payload is None:
            return None
        return self.get_user_by_id(int(payload["sub"]))

    def logout(self, token: str, user_id: int, username: str, dept: str):
        SessionManager.revoke_token(token)
        self._audit(user_id, username, dept, "LOGOUT",
                    "User logged out", "session", True)

    # ─────────────────────────────────────────────────────────────
    # AUDIT LOG
    # ─────────────────────────────────────────────────────────────
    def _audit(
        self,
        user_id:    int,
        username:   str,
        department: str,
        action:     str,
        details:    str,
        ip_address: str,
        success:    bool,
    ):
        ts = datetime.utcnow().isoformat()
        # Build tamper-evident hash: SHA-256 of previous row hash + current data
        prev_hash = self._get_last_hash()
        chain_input = f"{prev_hash}|{ts}|{username}|{action}|{details}|{success}"
        row_hash = hashlib.sha256(chain_input.encode()).hexdigest()

        with self._conn() as conn:
            conn.execute(
                """INSERT INTO audit_log
                   (timestamp, user_id, username, department, action,
                    details, ip_address, success, row_hash)
                   VALUES (?,?,?,?,?,?,?,?,?)""",
                (ts, user_id, username, department, action,
                 details, ip_address, int(success), row_hash),
            )

    def log_action(self, user: User, action: str, details: str = "", ip: str = "dashboard"):
        """Public method for dashboard to log user actions."""
        self._audit(user.id, user.username, user.department_code,
                    action, details, ip, True)

    def get_audit_log(
        self,
        limit: int = 200,
        username_filter: str = "",
        action_filter: str = "",
    ) -> List[dict]:
        query = "SELECT * FROM audit_log WHERE 1=1"
        params: list = []
        if username_filter:
            query += " AND username LIKE ?"
            params.append(f"%{username_filter}%")
        if action_filter:
            query += " AND action LIKE ?"
            params.append(f"%{action_filter}%")
        query += " ORDER BY id DESC LIMIT ?"
        params.append(limit)

        with self._conn() as conn:
            rows = conn.execute(query, params).fetchall()
        return [dict(r) for r in rows]

    def _get_last_hash(self) -> str:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT row_hash FROM audit_log ORDER BY id DESC LIMIT 1"
            ).fetchone()
        return row["row_hash"] if row else "GENESIS"

    # ─────────────────────────────────────────────────────────────
    # HELPERS
    # ─────────────────────────────────────────────────────────────
    def _increment_failed(self, user: User):
        new_attempts = user.failed_attempts + 1
        locked_until = None
        if new_attempts >= MAX_FAILED_TRIES:
            locked_until = (
                datetime.now(timezone.utc) + timedelta(minutes=LOCKOUT_MINUTES)
            ).isoformat()
        with self._conn() as conn:
            conn.execute(
                "UPDATE users SET failed_attempts=?, locked_until=? WHERE id=?",
                (new_attempts, locked_until, user.id)
            )

    def _reset_failed(self, user: User):
        with self._conn() as conn:
            conn.execute(
                "UPDATE users SET failed_attempts=0, locked_until=NULL WHERE id=?",
                (user.id,)
            )

    def _update_last_login(self, user_id: int):
        with self._conn() as conn:
            conn.execute(
                "UPDATE users SET last_login=? WHERE id=?",
                (datetime.utcnow().isoformat(), user_id)
            )

    @staticmethod
    def _row_to_user(row: sqlite3.Row) -> User:
        lu = None
        if row["locked_until"]:
            try:
                lu = datetime.fromisoformat(row["locked_until"])
                if lu.tzinfo is None:
                    lu = lu.replace(tzinfo=timezone.utc)
            except Exception:
                lu = None
        ll = None
        if row["last_login"]:
            try:
                ll = datetime.fromisoformat(row["last_login"])
            except Exception:
                ll = None
        return User(
            id=row["id"],
            username=row["username"],
            hashed_password=row["hashed_password"],
            department_code=row["department_code"],
            role=Role(row["role"]),
            full_name=row["full_name"] or "",
            email=row["email"] or "",
            badge_number=row["badge_number"] or "",
            is_active=bool(row["is_active"]),
            failed_attempts=row["failed_attempts"],
            locked_until=lu,
            last_login=ll,
        )
