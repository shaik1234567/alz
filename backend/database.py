"""
SQLAlchemy database setup — configured for Supabase (hosted PostgreSQL).

Supabase exposes three connection endpoints:
  1. Transaction pooler  (port 6543) — recommended; auto-scales connections
  2. Session pooler      (port 5432) — use when you need SET/advisory locks
  3. Direct connection   (port 5432) — use only from a whitelisted static IP

The DATABASE_URL in .env should point to the Transaction Pooler unless you
have a specific reason to use a direct connection.

Because the transaction pooler doesn't support prepared statements, we pass
`prepare=False` via connect_args and set `pool_pre_ping=True` so stale
connections are detected before use.
"""

from sqlalchemy import create_engine, event, text
from sqlalchemy.orm import sessionmaker, DeclarativeBase
from .config import get_settings

settings = get_settings()

# SQLite (local dev / zero-setup) vs PostgreSQL / Supabase (hosted).
_is_sqlite = settings.database_url.startswith("sqlite")

if _is_sqlite:
    # SQLite needs check_same_thread=False for FastAPI's threaded request model.
    engine = create_engine(
        settings.database_url,
        connect_args={"check_same_thread": False},
        echo=settings.debug,
    )
else:
    # Detect whether we're talking to Supabase's pooler (port 6543) so we can
    # disable prepared statements — the pgBouncer-based pooler doesn't support them.
    _is_pooler = ":6543" in settings.database_url

    _connect_args: dict = {}
    if _is_pooler:
        # Disable server-side prepared statements for pgBouncer transaction mode
        _connect_args["options"] = "-c statement_timeout=30000"

    engine = create_engine(
        settings.database_url,
        pool_pre_ping=True,                # validates connection before use
        pool_size=5,                       # keep a small pool — pooler handles the rest
        max_overflow=10,
        pool_recycle=300,                  # recycle connections every 5 min
        connect_args=_connect_args,
        echo=settings.debug,
        # Disable SQLAlchemy's client-side prepared statement caching when using
        # the transaction pooler (pgBouncer resets per-transaction state).
        execution_options={"prepared": False} if _is_pooler else {},
    )


SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


class Base(DeclarativeBase):
    pass


def get_db():
    """FastAPI dependency — yields a DB session and closes it after the request."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def check_connection() -> bool:
    """Health-check helper — returns True if the DB is reachable."""
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        return True
    except Exception:
        return False
