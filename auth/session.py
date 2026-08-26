"""
Urban Pulse v2 — JWT Session Manager
======================================
Stateless JWT-based session management with refresh token support.
Tokens are HS256-signed with configurable expiry.
"""

from __future__ import annotations
import os
import time
import uuid
import hashlib
from datetime import datetime, timedelta, timezone
from typing import Optional

try:
    import jwt
    JWT_AVAILABLE = True
except ImportError:
    JWT_AVAILABLE = False

# ─────────────────────────────────────────────────────────────────
# CONFIG — pulled from env with strong fallback (warn in prod)
# ─────────────────────────────────────────────────────────────────
_DEFAULT_SECRET = "CHANGE_ME_IN_PRODUCTION_URBPULSE_2025"
JWT_SECRET      = os.environ.get("URBAN_PULSE_JWT_SECRET", _DEFAULT_SECRET)
JWT_ALGORITHM   = "HS256"
ACCESS_EXPIRY   = int(os.environ.get("JWT_ACCESS_EXPIRY_HOURS", "8"))    # hours
REFRESH_EXPIRY  = int(os.environ.get("JWT_REFRESH_EXPIRY_DAYS", "7"))    # days

# In-memory revocation list (use Redis in production for multi-instance)
_revoked_jti: set[str] = set()


class SessionManager:
    """Creates, validates, and revokes JWT access tokens."""

    @staticmethod
    def create_access_token(user_id: int, username: str,
                             department: str, role: str) -> str:
        """
        Issue a signed JWT access token valid for ACCESS_EXPIRY hours.
        Embeds: sub, username, department, role, jti, iat, exp.
        """
        now = datetime.now(timezone.utc)
        payload = {
            "sub":        str(user_id),
            "username":   username,
            "department": department,
            "role":       role,
            "jti":        str(uuid.uuid4()),      # unique token ID
            "iat":        int(now.timestamp()),
            "exp":        int((now + timedelta(hours=ACCESS_EXPIRY)).timestamp()),
            "type":       "access",
        }
        if JWT_AVAILABLE:
            return jwt.encode(payload, JWT_SECRET, algorithm=JWT_ALGORITHM)
        # Fallback: base64-encoded JSON (dev only, never use in prod)
        import base64, json
        token = base64.urlsafe_b64encode(
            json.dumps(payload).encode()
        ).decode()
        return f"NOJWT.{token}"

    @staticmethod
    def create_refresh_token(user_id: int) -> str:
        """Issue a refresh token (longer-lived, opaque)."""
        now = datetime.now(timezone.utc)
        payload = {
            "sub":  str(user_id),
            "jti":  str(uuid.uuid4()),
            "iat":  int(now.timestamp()),
            "exp":  int((now + timedelta(days=REFRESH_EXPIRY)).timestamp()),
            "type": "refresh",
        }
        if JWT_AVAILABLE:
            return jwt.encode(payload, JWT_SECRET, algorithm=JWT_ALGORITHM)
        import base64, json
        token = base64.urlsafe_b64encode(
            json.dumps(payload).encode()
        ).decode()
        return f"NOJWT.{token}"

    @staticmethod
    def validate_token(token: str) -> Optional[dict]:
        """
        Decode and validate an access token.
        Returns the payload dict on success, None on failure/expiry/revocation.
        """
        try:
            if token.startswith("NOJWT."):
                import base64, json
                raw = base64.urlsafe_b64decode(token[6:].encode())
                payload = json.loads(raw)
            elif JWT_AVAILABLE:
                payload = jwt.decode(
                    token, JWT_SECRET,
                    algorithms=[JWT_ALGORITHM],
                    options={"verify_exp": True},
                )
            else:
                return None

            # Check revocation list
            if payload.get("jti") in _revoked_jti:
                return None

            # Ensure it's an access token
            if payload.get("type") != "access":
                return None

            return payload

        except Exception:
            return None

    @staticmethod
    def revoke_token(token: str) -> None:
        """Add a token's JTI to the revocation list (logout)."""
        try:
            if token.startswith("NOJWT."):
                import base64, json
                raw = base64.urlsafe_b64decode(token[6:].encode())
                payload = json.loads(raw)
            elif JWT_AVAILABLE:
                payload = jwt.decode(
                    token, JWT_SECRET,
                    algorithms=[JWT_ALGORITHM],
                    options={"verify_exp": False},  # still revoke expired tokens
                )
            else:
                return
            jti = payload.get("jti")
            if jti:
                _revoked_jti.add(jti)
        except Exception:
            pass

    @staticmethod
    def is_default_secret() -> bool:
        """Return True if the JWT secret is the insecure default."""
        return JWT_SECRET == _DEFAULT_SECRET
