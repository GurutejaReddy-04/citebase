"""
SQLAlchemy database engine and session management.

Supports PostgreSQL in containerized production and SQLite for low-overhead local testing.
"""

import logging
import os
from collections.abc import Generator
from typing import Any

from config import DATABASE_URL
from sqlalchemy import create_engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

logger = logging.getLogger(__name__)

# Handle SQLite vs PostgreSQL connection options
connect_args: dict[str, Any] = {}
engine_kwargs: dict[str, Any] = {"pool_pre_ping": True}

if DATABASE_URL.startswith("sqlite"):
    connect_args = {"check_same_thread": False}
    # Ensure data directory exists for SQLite
    db_path = DATABASE_URL.replace("sqlite:///", "").removeprefix("./")
    dir_name = os.path.dirname(db_path)
    if dir_name:
        os.makedirs(dir_name, exist_ok=True)
else:
    engine_kwargs.update(
        {
            "pool_size": 10,
            "max_overflow": 20,
            "pool_timeout": 10,
            "pool_recycle": 1800,
        }
    )

engine = create_engine(
    DATABASE_URL,
    connect_args=connect_args,
    **engine_kwargs,
)

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


class Base(DeclarativeBase):
    pass


def get_db() -> Generator[Session, None, None]:
    """FastAPI dependency for obtaining a database session."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def init_db() -> None:
    """Create database tables if they do not exist and ensure schema migrations."""
    import models  # Ensure all model classes are imported before table creation
    from sqlalchemy import text

    models.Base.metadata.create_all(bind=engine)

    # Lightweight schema migration for SQLite and existing databases
    try:
        with engine.begin() as conn:
            if engine.dialect.name == "sqlite":
                res = conn.execute(text("PRAGMA table_info(ingestion_tasks);")).fetchall()
                col_names = [row[1] for row in res]
                if col_names and "updated_at" not in col_names:
                    conn.execute(text("ALTER TABLE ingestion_tasks ADD COLUMN updated_at DATETIME;"))

                api_keys_res = conn.execute(text("PRAGMA table_info(api_keys);")).fetchall()
                api_keys_cols = [row[1] for row in api_keys_res]
                if api_keys_cols and "is_admin" not in api_keys_cols:
                    conn.execute(text("ALTER TABLE api_keys ADD COLUMN is_admin BOOLEAN NOT NULL DEFAULT 0;"))
            elif engine.dialect.name == "postgresql":
                conn.execute(
                    text(
                        "ALTER TABLE IF EXISTS ingestion_tasks "
                        "ADD COLUMN IF NOT EXISTS updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP;"
                    )
                )
                conn.execute(
                    text(
                        "ALTER TABLE IF EXISTS api_keys "
                        "ADD COLUMN IF NOT EXISTS is_admin BOOLEAN NOT NULL DEFAULT FALSE;"
                    )
                )
    except Exception as e:
        logger.exception("Failed to execute automatic schema migration")
        raise RuntimeError(f"Database schema migration failed: {e}") from e
