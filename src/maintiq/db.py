from __future__ import annotations

from pathlib import Path

from psycopg_pool import ConnectionPool

from maintiq.settings import Settings, get_settings

_pool: ConnectionPool | None = None


def get_pool(settings: Settings | None = None) -> ConnectionPool:
    global _pool
    settings = settings or get_settings()
    if _pool is None:
        _pool = ConnectionPool(
            conninfo=settings.database_url,
            min_size=1,
            max_size=5,
            open=False,
        )
        _pool.open(wait=True)
    return _pool


def init_db(settings: Settings | None = None) -> None:
    schema = Path(__file__).with_name("schema.sql").read_text(encoding="utf-8")
    pool = get_pool(settings)
    with pool.connection() as conn:
        with conn.cursor() as cur:
            cur.execute(schema)
        conn.commit()


def ping_db(settings: Settings | None = None) -> bool:
    try:
        pool = get_pool(settings)
        with pool.connection() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT 1")
                return cur.fetchone()[0] == 1
    except Exception:
        return False
