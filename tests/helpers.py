"""Shared database and tenant fixture helpers for test suites."""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.abspath("backend"))

import auth
import database
from models import ApiKey, Tenant


def create_key_for_tenant(*, tenant_name: str, is_admin: bool, rate_limit_rpm: int = 60) -> tuple[str, str]:
    """Create a tenant + API key in the test DB and return (tenant_id, raw_key)."""
    raw_key, key_hash, key_prefix = auth.generate_api_key()
    with database.SessionLocal() as db:
        tenant = Tenant(name=tenant_name, is_active=True)
        db.add(tenant)
        db.flush()
        key = ApiKey(
            tenant_id=tenant.id,
            key_hash=key_hash,
            key_prefix=key_prefix,
            name=f"Key ({'admin' if is_admin else 'user'})",
            rate_limit_rpm=rate_limit_rpm,
            is_active=True,
            is_admin=is_admin,
        )
        db.add(key)
        db.commit()
        return tenant.id, raw_key
