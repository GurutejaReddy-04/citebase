"""Authentication, admin RBAC, dev tenant FK safety, and DB pool tests."""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import os
import sqlite3
import subprocess
import sys
import uuid
from pathlib import Path

import pytest
from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, event, text
from sqlalchemy.orm import sessionmaker

# Ensure backend and tests helpers are importable
sys.path.insert(0, os.path.abspath("backend"))
sys.path.insert(0, os.path.abspath("tests"))

import auth
import database
import main
from helpers import create_key_for_tenant
from models import ApiKey, DocumentRecord, IngestionTask, QueryLog, Tenant


def test_production_forbids_auth_disabled() -> None:
    """Production environment must fail fast with EnvironmentError if AUTH_ENABLED=false."""
    env = os.environ.copy()
    env.update(
        {
            "ENV": "production",
            "AUTH_ENABLED": "false",
            "GEMINI_API_KEY": "test_mock_gemini_key",
            "BOOTSTRAP_API_KEY": "sk_prod_valid_high_entropy_key_1234567890",
        }
    )
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; sys.path.insert(0, 'backend'); import config",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode != 0
    assert "EnvironmentError" in proc.stderr
    assert "AUTH_ENABLED" in proc.stderr


def test_api_key_is_admin_defaults_false_and_migrates(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Create legacy sqlite table without is_admin, migrate via init_db(), and verify default False."""
    db_file = tmp_path / "legacy.db"
    raw_conn = sqlite3.connect(db_file)
    try:
        raw_conn.executescript(
            """
            CREATE TABLE tenants (
                id VARCHAR(64) PRIMARY KEY,
                name VARCHAR(128) NOT NULL UNIQUE,
                is_active BOOLEAN NOT NULL,
                created_at DATETIME NOT NULL
            );
            CREATE TABLE api_keys (
                id VARCHAR(64) PRIMARY KEY,
                tenant_id VARCHAR(64) NOT NULL,
                user_id VARCHAR(64),
                key_hash VARCHAR(64) NOT NULL UNIQUE,
                key_prefix VARCHAR(16) NOT NULL,
                name VARCHAR(128) NOT NULL,
                rate_limit_rpm INTEGER NOT NULL,
                is_active BOOLEAN NOT NULL,
                created_at DATETIME NOT NULL
            );
            INSERT INTO tenants (id, name, is_active, created_at)
            VALUES ('t1', 'legacy_org', 1, '2026-01-01 00:00:00');
            INSERT INTO api_keys (
                id, tenant_id, user_id, key_hash, key_prefix, name, rate_limit_rpm, is_active, created_at
            )
            VALUES (
                'k1', 't1', NULL, 'hash_legacy_1', 'sk_live_leg', 'Legacy Key', 60, 1, '2026-01-01 00:00:00'
            );
            """
        )
        raw_conn.commit()
    finally:
        raw_conn.close()

    test_engine = create_engine(
        f"sqlite:///{db_file}",
        connect_args={"check_same_thread": False},
    )
    try:
        monkeypatch.setattr(database, "engine", test_engine)

        # First migration adds api_keys.is_admin
        database.init_db()
        # Second call must remain idempotent
        database.init_db()

        with test_engine.connect() as conn:
            cols = [row[1] for row in conn.execute(text("PRAGMA table_info(api_keys);")).fetchall()]
            assert "is_admin" in cols

            row = conn.execute(text("SELECT is_admin FROM api_keys WHERE id = 'k1';")).fetchone()
            assert row is not None
            assert row[0] in (0, False)

        TestSession = sessionmaker(autocommit=False, autoflush=False, bind=test_engine)
        session = TestSession()
        try:
            legacy_key = session.query(ApiKey).filter(ApiKey.id == "k1").one()
            assert legacy_key.is_admin is False

            tenant = session.query(Tenant).filter(Tenant.id == "t1").one()
            new_key = ApiKey(
                id="k2",
                tenant_id=tenant.id,
                key_hash=hashlib.sha256(b"sk_test_new_key").hexdigest(),
                key_prefix="sk_test_new",
                name="New Default Key",
            )
            session.add(new_key)
            session.commit()
            session.refresh(new_key)
            assert new_key.is_admin is False
        finally:
            session.close()
    finally:
        test_engine.dispose()


def test_non_sqlite_engine_uses_explicit_pool_config() -> None:
    """Non-SQLite DATABASE_URL configures pool_size, max_overflow, pool_timeout, and pool_recycle."""
    script = """
import json
import sys
import sqlalchemy

captured = {}
def fake_create_engine(url, **kwargs):
    captured["url"] = url
    captured["kwargs"] = kwargs
    return object()

sqlalchemy.create_engine = fake_create_engine
sys.path.insert(0, "backend")
import database  # noqa: F401
print(json.dumps(captured))
"""
    env = os.environ.copy()
    env.update(
        {
            "ENV": "development",
            "AUTH_ENABLED": "true",
            "DATABASE_URL": "postgresql://user:pass@localhost:5432/citebase",
            "GEMINI_API_KEY": "test_mock_gemini_key",
            "BOOTSTRAP_API_KEY": "sk_test_fixture_master_key_internal_only",
        }
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    import json

    payload = json.loads(proc.stdout.strip().splitlines()[-1])
    kwargs = payload["kwargs"]
    assert kwargs["pool_pre_ping"] is True
    assert kwargs["pool_size"] == 10
    assert kwargs["max_overflow"] == 20
    assert kwargs["pool_timeout"] == 10
    assert kwargs["pool_recycle"] == 1800
    assert kwargs["connect_args"] == {}


def test_admin_endpoints_reject_non_admin_with_403() -> None:
    """Non-admin keys must receive 403 on POST/GET /admin/api-keys; minted keys default to non-admin."""
    suffix = uuid.uuid4().hex[:8]
    _, non_admin_key = create_key_for_tenant(tenant_name=f"non_admin_org_{suffix}", is_admin=False)
    tenant_id, admin_key = create_key_for_tenant(tenant_name=f"admin_org_{suffix}", is_admin=True)

    client = TestClient(main.app)

    # Non-admin POST and GET must fail with 403
    res_post_non_admin = client.post(
        "/admin/api-keys",
        headers={"X-API-Key": non_admin_key},
        json={"name": "Escalation Attempt", "rate_limit_rpm": 60},
    )
    assert res_post_non_admin.status_code == 403
    assert "Admin privileges required" in res_post_non_admin.json()["detail"]

    res_get_non_admin = client.get(
        "/admin/api-keys",
        headers={"X-API-Key": non_admin_key},
    )
    assert res_get_non_admin.status_code == 403
    assert "Admin privileges required" in res_get_non_admin.json()["detail"]

    # Admin POST and GET succeed, and newly created key is non-admin (never escalates)
    res_post_admin = client.post(
        "/admin/api-keys",
        headers={"X-API-Key": admin_key},
        json={"name": "Minted Standard Key", "rate_limit_rpm": 30},
    )
    assert res_post_admin.status_code == 200
    minted_raw_key = res_post_admin.json()["raw_key"]
    assert minted_raw_key

    with database.SessionLocal() as db:
        minted_rec = db.query(ApiKey).filter(ApiKey.tenant_id == tenant_id, ApiKey.name == "Minted Standard Key").one()
        assert minted_rec.is_admin is False

    res_minted_admin_call = client.get(
        "/admin/api-keys",
        headers={"X-API-Key": minted_raw_key},
    )
    assert res_minted_admin_call.status_code == 403

    res_get_admin = client.get(
        "/admin/api-keys",
        headers={"X-API-Key": admin_key},
    )
    assert res_get_admin.status_code == 200
    assert any(k["name"] == "Minted Standard Key" for k in res_get_admin.json())


def test_admin_endpoints_enforce_rate_limit_429() -> None:
    """POST and GET /admin/api-keys must enforce per-key rate limiting via check_rate_limit."""
    suffix = uuid.uuid4().hex[:8]
    _, limited_get_key = create_key_for_tenant(tenant_name=f"admin_rl_get_{suffix}", is_admin=True, rate_limit_rpm=2)
    _, limited_post_key = create_key_for_tenant(tenant_name=f"admin_rl_post_{suffix}", is_admin=True, rate_limit_rpm=1)

    client = TestClient(main.app)

    for _ in range(2):
        res = client.get("/admin/api-keys", headers={"X-API-Key": limited_get_key})
        assert res.status_code == 200
    res_get_429 = client.get("/admin/api-keys", headers={"X-API-Key": limited_get_key})
    assert res_get_429.status_code == 429
    assert "Retry-After" in res_get_429.headers

    res_post_ok = client.post(
        "/admin/api-keys",
        headers={"X-API-Key": limited_post_key},
        json={"name": "First Key", "rate_limit_rpm": 60},
    )
    assert res_post_ok.status_code == 200
    res_post_429 = client.post(
        "/admin/api-keys",
        headers={"X-API-Key": limited_post_key},
        json={"name": "Rate Limited Key", "rate_limit_rpm": 60},
    )
    assert res_post_429.status_code == 429
    assert "Retry-After" in res_post_429.headers


def test_bootstrap_default_tenant_sets_admin_only_on_master_key(tmp_path: Path) -> None:
    """bootstrap_default_tenant grants is_admin=True on the master key and remains idempotent."""
    db_file = tmp_path / "bootstrap.db"
    test_engine = create_engine(
        f"sqlite:///{db_file}",
        connect_args={"check_same_thread": False},
    )
    try:
        database.Base.metadata.create_all(bind=test_engine)
        TestSession = sessionmaker(autocommit=False, autoflush=False, bind=test_engine)
        with TestSession() as db:
            raw_key = auth.bootstrap_default_tenant(db)
            assert raw_key is not None

            master_key = db.query(ApiKey).filter(ApiKey.key_hash == auth.hash_api_key(raw_key)).one()
            assert master_key.is_admin is True

            # Subsequent call must be a no-op
            assert auth.bootstrap_default_tenant(db) is None
    finally:
        test_engine.dispose()


def test_dev_tenant_fk_integrity_under_foreign_keys_on(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """bootstrap_dev_tenant upserts dev_tenant + dev_key_id so FK writes succeed under PRAGMA foreign_keys=ON."""
    db_file = tmp_path / "dev_fk.db"
    test_engine = create_engine(
        f"sqlite:///{db_file}",
        connect_args={"check_same_thread": False},
    )

    @event.listens_for(test_engine, "connect")
    def _set_sqlite_pragma(dbapi_conn, _connection_record) -> None:
        cursor = dbapi_conn.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    try:
        database.Base.metadata.create_all(bind=test_engine)
        TestSession = sessionmaker(autocommit=False, autoflush=False, bind=test_engine)

        # Verify dev_tenant bootstrap runs cleanly and idempotently, and doesn't block default_org
        with TestSession() as db:
            auth.bootstrap_dev_tenant(db)
            auth.bootstrap_dev_tenant(db)  # idempotent
            raw_default_key = auth.bootstrap_default_tenant(db)
            assert raw_default_key is not None

            dev_tenant = db.query(Tenant).filter(Tenant.id == "dev_tenant").one()
            assert dev_tenant.name == "Development Tenant"
            assert dev_tenant.is_active is True

            dev_key = db.query(ApiKey).filter(ApiKey.id == "dev_key_id").one()
            assert dev_key.tenant_id == "dev_tenant"
            assert dev_key.is_active is False
            assert dev_key.is_admin is False
            assert len(dev_key.key_hash) == 64
            assert dev_key.key_hash != auth.hash_api_key("dev_mode_non_secret_placeholder")

            # Reconcile existing dev_tenant / dev_key rows if previously altered
            dev_tenant.is_active = False
            dev_key.is_active = True
            dev_key.is_admin = True
            db.commit()
            auth.bootstrap_dev_tenant(db)
            db.refresh(dev_tenant)
            db.refresh(dev_key)
            assert dev_tenant.is_active is True
            assert dev_key.is_active is False
            assert dev_key.is_admin is False

            # Verify downstream FK-constrained writes succeed with dev_tenant & dev_key_id
            db.add(
                DocumentRecord(
                    tenant_id="dev_tenant",
                    collection_name="dev_coll",
                    filename="dev.pdf",
                    file_path="data/dev.pdf",
                )
            )
            db.add(
                IngestionTask(
                    tenant_id="dev_tenant",
                    collection_name="dev_coll",
                    filename="dev.pdf",
                )
            )
            db.add(
                QueryLog(
                    tenant_id="dev_tenant",
                    api_key_id="dev_key_id",
                    question="test dev fk",
                    retrieval_mode="local_document",
                )
            )
            db.commit()

        # Verify lifespan runs bootstrap_dev_tenant when AUTH_ENABLED=False
        db_file_life = tmp_path / "dev_lifespan.db"
        life_engine = create_engine(
            f"sqlite:///{db_file_life}",
            connect_args={"check_same_thread": False},
        )
        LifeSession = sessionmaker(autocommit=False, autoflush=False, bind=life_engine)
        try:
            monkeypatch.setattr(database, "engine", life_engine)
            monkeypatch.setattr(main, "SessionLocal", LifeSession)
            monkeypatch.setattr(main, "AUTH_ENABLED", False)
            monkeypatch.setattr(auth, "AUTH_ENABLED", False)

            async def _run_lifespan() -> None:
                async with main.lifespan(main.app):
                    pass

            asyncio.run(_run_lifespan())

            with LifeSession() as db:
                assert db.query(Tenant).filter(Tenant.id == "dev_tenant").first() is not None
                dev_key_rec = db.query(ApiKey).filter(ApiKey.id == "dev_key_id").first()
                assert dev_key_rec is not None
                assert dev_key_rec.is_active is False
                assert dev_key_rec.is_admin is False
                assert db.query(Tenant).filter(Tenant.name == "default_org").first() is not None

            # Verify dev_key_id cannot authenticate when AUTH_ENABLED=True
            probe_auth_app = FastAPI()

            @probe_auth_app.get("/dev-auth-check")
            def dev_auth_check(
                tenant: auth.TenantContext = Depends(auth.get_current_tenant),  # noqa: B008
            ) -> dict[str, object]:
                return {"tenant_id": tenant.tenant_id}

            monkeypatch.setattr(auth, "SessionLocal", LifeSession)
            monkeypatch.setattr(auth, "AUTH_ENABLED", True)
            res_401 = TestClient(probe_auth_app).get(
                "/dev-auth-check",
                headers={"X-API-Key": "dev_mode_non_secret_placeholder"},
            )
            assert res_401.status_code == 401
        finally:
            life_engine.dispose()

        # Verify AUTH_ENABLED=False returns admin TenantContext
        probe_app = FastAPI()

        @probe_app.get("/dev-probe")
        def dev_probe(tenant: auth.TenantContext = Depends(auth.get_current_tenant)) -> dict[str, object]:  # noqa: B008
            return {
                "tenant_id": tenant.tenant_id,
                "api_key_id": tenant.api_key_id,
                "is_admin": tenant.is_admin,
            }

        monkeypatch.setattr(auth, "AUTH_ENABLED", False)
        res = TestClient(probe_app).get("/dev-probe")
        assert res.status_code == 200
        assert res.json() == {
            "tenant_id": "dev_tenant",
            "api_key_id": "dev_key_id",
            "is_admin": True,
        }
    finally:
        test_engine.dispose()


def test_auth_releases_db_session_before_route_body(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """get_current_tenant must not depend on get_db and must close its SessionLocal before route execution."""
    sig = inspect.signature(auth.get_current_tenant)
    assert "db" not in sig.parameters

    suffix = uuid.uuid4().hex[:8]
    tenant_id, raw_key = create_key_for_tenant(tenant_name=f"session_probe_{suffix}", is_admin=False)

    events: list[str] = []
    real_session_local = database.SessionLocal

    class SpySession:
        def __init__(self) -> None:
            self._inner = real_session_local()
            self.is_open = True
            events.append("open")

        def query(self, *args, **kwargs):
            return self._inner.query(*args, **kwargs)

        def close(self) -> None:
            if self.is_open:
                self.is_open = False
                events.append("close")
            self._inner.close()

        def __enter__(self) -> SpySession:
            return self

        def __exit__(self, exc_type, exc_val, exc_tb) -> None:
            self.close()

    active_sessions: list[SpySession] = []

    def spy_session_factory() -> SpySession:
        s = SpySession()
        active_sessions.append(s)
        return s

    monkeypatch.setattr(auth, "SessionLocal", spy_session_factory)

    probe_app = FastAPI()

    @probe_app.get("/probe")
    def probe_route(
        tenant: auth.TenantContext = Depends(auth.get_current_tenant),  # noqa: B008
    ) -> dict[str, object]:
        assert active_sessions, "Expected auth to open a DB session"
        assert all(not s.is_open for s in active_sessions), "Auth DB session was still open inside route handler body!"
        events.append("route_body")
        return {"tenant_id": tenant.tenant_id, "is_admin": tenant.is_admin}

    probe_client = TestClient(probe_app)
    res = probe_client.get("/probe", headers={"X-API-Key": raw_key})
    assert res.status_code == 200
    assert res.json() == {"tenant_id": tenant_id, "is_admin": False}
    assert events == ["open", "close", "route_body"]

    # Also verify error path (invalid key) closes session
    events.clear()
    active_sessions.clear()
    res_401 = probe_client.get("/probe", headers={"X-API-Key": "sk_live_nonexistent_key"})
    assert res_401.status_code == 401
    assert all(not s.is_open for s in active_sessions)
    assert events == ["open", "close"]


def test_upgrade_migration_promotes_existing_default_master_key_without_lockout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Upgrading a pre-is_admin DB promotes default_org's active master key and unblocks /admin/api-keys."""
    legacy_raw_key = "sk_live_legacy_default_master_key_0001"
    legacy_key_hash = auth.hash_api_key(legacy_raw_key)

    db_file = tmp_path / "upgrade_default_org.db"
    raw_conn = sqlite3.connect(db_file)
    try:
        raw_conn.executescript(
            f"""
            CREATE TABLE tenants (
                id VARCHAR(64) PRIMARY KEY,
                name VARCHAR(128) NOT NULL UNIQUE,
                is_active BOOLEAN NOT NULL,
                created_at DATETIME NOT NULL
            );
            CREATE TABLE api_keys (
                id VARCHAR(64) PRIMARY KEY,
                tenant_id VARCHAR(64) NOT NULL,
                user_id VARCHAR(64),
                key_hash VARCHAR(64) NOT NULL UNIQUE,
                key_prefix VARCHAR(16) NOT NULL,
                name VARCHAR(128) NOT NULL,
                rate_limit_rpm INTEGER NOT NULL,
                is_active BOOLEAN NOT NULL,
                created_at DATETIME NOT NULL
            );
            INSERT INTO tenants (id, name, is_active, created_at)
            VALUES ('default_t1', 'default_org', 1, '2026-01-01 00:00:00');
            INSERT INTO api_keys (
                id, tenant_id, user_id, key_hash, key_prefix, name, rate_limit_rpm, is_active, created_at
            )
            VALUES (
                'master_k1', 'default_t1', NULL, '{legacy_key_hash}', 'sk_live_lega',
                'Default Master API Key', 60, 1, '2026-01-01 00:00:00'
            );
            INSERT INTO api_keys (
                id, tenant_id, user_id, key_hash, key_prefix, name, rate_limit_rpm, is_active, created_at
            )
            VALUES (
                'member_k2', 'default_t1', NULL, 'member_hash_2', 'sk_live_memb',
                'Standard Key', 60, 1, '2026-01-02 00:00:00'
            );
            """
        )
        raw_conn.commit()
    finally:
        raw_conn.close()

    test_engine = create_engine(
        f"sqlite:///{db_file}",
        connect_args={"check_same_thread": False},
    )
    try:
        TestSession = sessionmaker(autocommit=False, autoflush=False, bind=test_engine)
        monkeypatch.setattr(database, "engine", test_engine)
        monkeypatch.setattr(database, "SessionLocal", TestSession)
        monkeypatch.setattr(auth, "SessionLocal", TestSession)
        monkeypatch.setattr(auth, "BOOTSTRAP_API_KEY", "")

        def _override_get_db():
            s = TestSession()
            try:
                yield s
            finally:
                s.close()

        main.app.dependency_overrides[database.get_db] = _override_get_db
        try:
            database.init_db()
            with TestSession() as db:
                auth.bootstrap_default_tenant(db)
                # Repeating startup bootstrap must be idempotent
                assert auth.bootstrap_default_tenant(db) is None

            with TestSession() as db:
                master = db.query(ApiKey).filter(ApiKey.id == "master_k1").one()
                member = db.query(ApiKey).filter(ApiKey.id == "member_k2").one()
                assert master.is_admin is True
                assert member.is_admin is False

            client = TestClient(main.app)
            res_list = client.get("/admin/api-keys", headers={"X-API-Key": legacy_raw_key})
            assert res_list.status_code == 200
            res_create = client.post(
                "/admin/api-keys",
                headers={"X-API-Key": legacy_raw_key},
                json={"name": "Post-Upgrade Key", "rate_limit_rpm": 60},
            )
            assert res_create.status_code == 200
        finally:
            main.app.dependency_overrides.pop(database.get_db, None)
    finally:
        test_engine.dispose()


def test_recovery_promotes_bootstrap_hash_first_and_never_escalates_foreign_or_demoted_keys(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Admin recovery honors BOOTSTRAP_API_KEY, skips foreign tenants, and respects intentional demotions."""
    db_file = tmp_path / "recovery_edges.db"
    test_engine = create_engine(
        f"sqlite:///{db_file}",
        connect_args={"check_same_thread": False},
    )
    try:
        database.Base.metadata.create_all(bind=test_engine)
        TestSession = sessionmaker(autocommit=False, autoflush=False, bind=test_engine)

        configured_bootstrap = "sk_live_configured_bootstrap_key_abc"
        configured_hash = auth.hash_api_key(configured_bootstrap)
        monkeypatch.setattr(auth, "BOOTSTRAP_API_KEY", configured_bootstrap)

        with TestSession() as db:
            default_t = Tenant(id="def_t", name="default_org", is_active=True)
            other_t = Tenant(id="other_t", name="other_org", is_active=True)
            db.add_all([default_t, other_t])
            db.flush()

            # Spoofed key in foreign tenant + renamed bootstrap key + inactive default_org key
            foreign_spoof = ApiKey(
                id="foreign_spoof_k",
                tenant_id=other_t.id,
                key_hash=auth.hash_api_key("sk_live_foreign_spoof"),
                key_prefix="sk_live_fore",
                name="Default Master API Key",
                is_active=True,
                is_admin=False,
            )
            inactive_old = ApiKey(
                id="inactive_old_k",
                tenant_id=default_t.id,
                key_hash=auth.hash_api_key("sk_live_inactive_old"),
                key_prefix="sk_live_inac",
                name="Default Master API Key",
                is_active=False,
                is_admin=False,
            )
            renamed_boot = ApiKey(
                id="renamed_boot_k",
                tenant_id=default_t.id,
                key_hash=configured_hash,
                key_prefix=configured_bootstrap[:12],
                name="Renamed Master Key",
                is_active=True,
                is_admin=False,
            )
            db.add_all([foreign_spoof, inactive_old, renamed_boot])
            db.commit()

            # Recover locked-out already-migrated DB
            auth.bootstrap_default_tenant(db)

            db.refresh(foreign_spoof)
            db.refresh(inactive_old)
            db.refresh(renamed_boot)
            assert renamed_boot.is_admin is True
            assert foreign_spoof.is_admin is False
            assert inactive_old.is_admin is False

            # Add rotated admin key and intentionally demote renamed_boot -> recovery must NOT re-promote it
            rotated_admin = ApiKey(
                id="rotated_admin_k",
                tenant_id=default_t.id,
                key_hash=auth.hash_api_key("sk_live_rotated_admin"),
                key_prefix="sk_live_rota",
                name="Rotated Admin",
                is_active=True,
                is_admin=True,
            )
            db.add(rotated_admin)
            renamed_boot.is_admin = False
            db.commit()

            auth.bootstrap_default_tenant(db)
            db.refresh(renamed_boot)
            assert renamed_boot.is_admin is False
    finally:
        test_engine.dispose()
