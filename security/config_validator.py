"""
Urban Pulse v2 — Production Config Validator
==============================================
Startup checks to ensure no default/insecure settings are active.
Call validate_production_config() before starting the server in prod.
"""

from __future__ import annotations
import os
import sys
from typing import List, Tuple


def validate_production_config() -> Tuple[bool, List[str]]:
    """
    Validate that the environment is configured securely.
    Returns (is_ok, list_of_warnings).
    Warnings are non-fatal; errors will cause is_ok=False.
    """
    warnings: List[str] = []
    errors:   List[str] = []

    # ── JWT Secret ─────────────────────────────────────────────
    jwt_secret = os.environ.get("URBAN_PULSE_JWT_SECRET", "")
    if not jwt_secret or jwt_secret == "CHANGE_ME_IN_PRODUCTION_URBPULSE_2025":
        errors.append(
            "URBAN_PULSE_JWT_SECRET is not set or still uses the default value. "
            "Set a strong random secret (min 32 chars) in your .env file."
        )
    elif len(jwt_secret) < 32:
        warnings.append(
            f"URBAN_PULSE_JWT_SECRET is too short ({len(jwt_secret)} chars). "
            "Recommended: ≥ 32 random characters."
        )

    # ── HTTPS / Deployment mode ─────────────────────────────────
    env = os.environ.get("URBAN_PULSE_ENV", "development")
    if env == "production":
        # Warn if SSL certs not configured
        ssl_cert = os.environ.get("SSL_CERT_PATH", "")
        ssl_key  = os.environ.get("SSL_KEY_PATH",  "")
        if not ssl_cert or not ssl_key:
            warnings.append(
                "Production mode detected but SSL_CERT_PATH / SSL_KEY_PATH "
                "are not set. Use Nginx as a TLS terminator."
            )

    # ── Default admin password check ───────────────────────────
    # (checked at runtime by AuthManager — this is a reminder)
    if env == "production":
        warnings.append(
            "Ensure default credentials (admin / tpd_op / mc_analyst ...) "
            "have been changed. Check audit_log for any LOGIN_SUCCESS with defaults."
        )

    # ── DB Path ─────────────────────────────────────────────────
    db_path = os.environ.get("URBAN_PULSE_AUTH_DB", "auth.db")
    if db_path == "auth.db" and env == "production":
        warnings.append(
            "URBAN_PULSE_AUTH_DB is using the default path 'auth.db'. "
            "Set an absolute path in production (e.g., /var/urban-pulse/auth.db)."
        )

    is_ok = len(errors) == 0
    return is_ok, errors + warnings


def print_config_report():
    """Print a startup configuration security report."""
    env = os.environ.get("URBAN_PULSE_ENV", "development")
    if env == "development":
        return  # Skip in dev mode

    is_ok, messages = validate_production_config()

    print("\n" + "=" * 60)
    print("  URBAN PULSE v2 — SECURITY CONFIG CHECK")
    print("=" * 60)
    if is_ok:
        print("  ✅ All security checks passed.")
    else:
        print("  ❌ SECURITY ISSUES FOUND — RESOLVE BEFORE SERVING TRAFFIC")
    for msg in messages:
        icon = "⚠️ " if is_ok else "❌ "
        print(f"\n  {icon}{msg}")
    print("=" * 60 + "\n")

    if not is_ok:
        sys.exit(1)
