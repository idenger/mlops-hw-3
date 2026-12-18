"""Подключение к PostgreSQL и применение схемы."""
from pathlib import Path

import psycopg
from psycopg import AsyncConnection
from psycopg.rows import DictRow, dict_row
from psycopg_pool import AsyncConnectionPool

SCHEMA_FILE = Path(__file__).with_name("schema.sql")

# Асинхронный пул, строки как dict (для API агента)
DictPool = AsyncConnectionPool[AsyncConnection[DictRow]]


def make_pool(database_url: str) -> DictPool:
    """Пул создаётся закрытым: открыть в lifespan через await pool.open()."""
    return AsyncConnectionPool(
        database_url, open=False, connection_class=AsyncConnection[DictRow],
        kwargs={"row_factory": dict_row},
    )


def apply_schema(database_url: str) -> None:
    """Применяет schema.sql одной транзакцией (все CREATE идемпотентны)."""
    with psycopg.connect(database_url) as conn:
        conn.execute(SCHEMA_FILE.read_bytes())


def list_tables(database_url: str) -> list[str]:
    """Таблицы схем public и domain - для проверки."""
    with psycopg.connect(database_url) as conn:
        rows = conn.execute(
            "SELECT table_schema || '.' || table_name FROM information_schema.tables"
            " WHERE table_schema IN ('public', 'domain') ORDER BY 1"
        ).fetchall()
    return [r[0] for r in rows]


if __name__ == "__main__":
    from nimbus.config import load_config

    url = load_config().infra.database_url
    apply_schema(url)
    print("схема применена:", ", ".join(list_tables(url)))
