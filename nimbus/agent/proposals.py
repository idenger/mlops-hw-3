"""
Предложения обращений: подготовка (инструмент create_ticket) и статусы при подтверждении.

Обращение в NimbusDesk создаётся только отдельной командой пользователя, которая
подтверждает конкретное предложение: proposal_id + владелец + содержимое.
"""

import hashlib
import json
from uuid import UUID

from psycopg.rows import DictRow

from nimbus.schemas import TicketCreate
from nimbus.storage.db import DictPool


def content_hash(user_id: str, body: TicketCreate) -> str:
    """Отпечаток содержимого: так же считает request_hash сервис domain."""
    return hashlib.sha256(json.dumps([user_id, body.model_dump()], sort_keys=True).encode()).hexdigest()


async def create_proposal(pool: DictPool, user_id: str, dialog_id: UUID, request_id: UUID,
                          body: TicketCreate) -> UUID:
    """Новое предложение. Прежние неподтверждённые предложения диалога становятся superseded."""
    async with pool.connection() as conn:  # одна транзакция
        await conn.execute(
            "UPDATE proposals SET status = 'superseded'"
            " WHERE dialog_id = %s AND user_id = %s AND status = 'pending'",
            (dialog_id, user_id),
        )
        row = await (await conn.execute(
            "INSERT INTO proposals (dialog_id, user_id, request_id, service_id, subject,"
            " description, priority, content_hash) VALUES (%s, %s, %s, %s, %s, %s, %s, %s)"
            " RETURNING proposal_id",
            (dialog_id, user_id, request_id, body.service_id, body.subject, body.description,
             body.priority, content_hash(user_id, body)),
        )).fetchone()
    assert row is not None  # INSERT ... RETURNING всегда возвращает строку
    return row["proposal_id"]


async def pending_proposal(pool: DictPool, dialog_id: UUID) -> TicketCreate | None:
    """Предложение диалога, ждущее подтверждения (не больше одного: прежние заменяются)."""
    async with pool.connection() as conn:
        row = await (await conn.execute(
            "SELECT service_id, subject, description, priority FROM proposals"
            " WHERE dialog_id = %s AND status = 'pending'",
            (dialog_id,),
        )).fetchone()
    return TicketCreate(**row) if row else None


async def get_proposal(pool: DictPool, proposal_id: UUID) -> DictRow | None:
    """Предложение вместе с именем сессии его диалога."""
    async with pool.connection() as conn:
        return await (await conn.execute(
            "SELECT p.*, d.session FROM proposals p JOIN dialogs d USING (dialog_id) WHERE p.proposal_id = %s",
            (proposal_id,),
        )).fetchone()


async def mark_confirmed(pool: DictPool, proposal_id: UUID, confirm_key: str) -> None:
    """pending -> confirmed: попытка записи начата. Ключ и время первой попытки сохраняются."""
    async with pool.connection() as conn:
        await conn.execute(
            "UPDATE proposals SET status = 'confirmed', confirm_key = %s, confirmed_at = now()"
            " WHERE proposal_id = %s AND status = 'pending'",
            (confirm_key, proposal_id),
        )


async def mark_created(pool: DictPool, proposal_id: UUID, ticket_id: str) -> None:
    async with pool.connection() as conn:
        await conn.execute(
            "UPDATE proposals SET status = 'created', ticket_id = %s WHERE proposal_id = %s",
            (ticket_id, proposal_id),
        )
