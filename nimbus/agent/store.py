"""Диалоги, запросы к агенту и история сообщений в PostgreSQL."""

from typing import Any
from uuid import UUID

from psycopg import errors
from psycopg.rows import DictRow
from psycopg.types.json import Jsonb

from nimbus.storage.db import DictPool


class Conflict(Exception):
    """Запрос нельзя начать. reason: busy - в диалоге уже идёт запрос (HTTP 409),
    duplicate_key - такой Idempotency-Key уже был."""

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


async def get_dialog(pool: DictPool, user_id: str, session: str) -> UUID:
    """Диалог пользователя по имени сессии; создаётся при первом обращении."""
    async with pool.connection() as conn:
        row = await (await conn.execute(
            "INSERT INTO dialogs (user_id, session) VALUES (%s, %s)"
            " ON CONFLICT (user_id, session) DO UPDATE SET session = EXCLUDED.session"
            " RETURNING dialog_id",
            (user_id, session),
        )).fetchone()
    assert row is not None  # RETURNING возвращает строку и при вставке, и при конфликте
    return row["dialog_id"]


async def start_request(pool: DictPool, *, kind: str, dialog_id: UUID, user_id: str, idempotency_key: str,
                        message: str, preset: str, config_version: str, proposal_id: UUID | None = None) -> UUID:
    """Новый запрос в статусе running. Конфликты отсекают уникальные индексы БД."""
    try:
        async with pool.connection() as conn:
            row = await (await conn.execute(
                "INSERT INTO agent_requests (kind, dialog_id, user_id, idempotency_key, message,"
                " proposal_id, preset, config_version) VALUES (%s, %s, %s, %s, %s, %s, %s, %s)"
                " RETURNING request_id",
                (kind, dialog_id, user_id, idempotency_key, message, proposal_id, preset, config_version),
            )).fetchone()
    except errors.UniqueViolation as e:
        busy = e.diag.constraint_name == "agent_requests_one_running"
        raise Conflict("busy" if busy else "duplicate_key") from e
    assert row is not None
    return row["request_id"]


async def load_history(pool: DictPool, dialog_id: UUID, pairs: int) -> list[tuple[str, str]]:
    """Последние pairs пар реплик диалога, от старых к новым: [(role, content), ...]."""
    async with pool.connection() as conn:
        rows = await (await conn.execute(
            "SELECT role, content FROM messages WHERE dialog_id = %s ORDER BY message_id DESC LIMIT %s",
            (dialog_id, pairs * 2),
        )).fetchall()
    return [(r["role"], r["content"]) for r in reversed(rows)]


async def finish_request(pool: DictPool, request_id: UUID, dialog_id: UUID, message: str,
                        status: str, error: str | None, answer: str, sources: list[dict[str, Any]],
                        ttft_ms: int | None, duration_ms: int, to_history: bool = True) -> None:
    """
    Итог запроса. Реплики попадают в историю только при completed и одной транзакцией с итогом.
    Подтверждения (to_history=False) в историю диалога не пишутся.
    """
    async with pool.connection() as conn:
        await conn.execute(
            "UPDATE agent_requests SET status = %s, error = %s, answer = %s, sources = %s,"
            " ttft_ms = %s, duration_ms = %s, finished_at = now() WHERE request_id = %s",
            (status, error, answer, Jsonb(sources), ttft_ms, duration_ms, request_id),
        )
        if status == "completed" and to_history:
            await conn.execute(
                "INSERT INTO messages (dialog_id, request_id, role, content)"
                " VALUES (%s, %s, 'user', %s), (%s, %s, 'assistant', %s)",
                (dialog_id, request_id, message, dialog_id, request_id, answer),
            )


async def find_chat_request(pool: DictPool, user_id: str, idempotency_key: str) -> DictRow | None:
    """Прежний chat-запрос пользователя с этим ключом и предложение, подготовленное в нём."""
    async with pool.connection() as conn:
        return await (await conn.execute(
            "SELECT r.*, (SELECT p.proposal_id FROM proposals p WHERE p.request_id = r.request_id"
            " ORDER BY p.created_at DESC LIMIT 1) AS created_proposal_id"
            " FROM agent_requests r WHERE r.user_id = %s AND r.idempotency_key = %s AND r.kind = 'chat'",
            (user_id, idempotency_key),
        )).fetchone()


async def get_request(pool: DictPool, request_id: UUID) -> DictRow | None:
    async with pool.connection() as conn:
        return await (await conn.execute(
            "SELECT * FROM agent_requests WHERE request_id = %s", (request_id,)
        )).fetchone()


async def get_trace(pool: DictPool, request_id: UUID) -> list[DictRow]:
    async with pool.connection() as conn:
        return await (await conn.execute(
            "SELECT stage, payload, duration_ms, created_at FROM trace_events"
            " WHERE request_id = %s ORDER BY event_id",
            (request_id,),
        )).fetchall()


async def fail_stale_requests(pool: DictPool) -> int:
    """При старте агента: запросы, оставшиеся running после остановки, получают failed."""
    async with pool.connection() as conn:
        cur = await conn.execute(
            "UPDATE agent_requests SET status = 'failed', error = 'interrupted: агент перезапущен',"
            " finished_at = now() WHERE status = 'running'"
        )
        return cur.rowcount
