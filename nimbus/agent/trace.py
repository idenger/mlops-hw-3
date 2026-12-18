"""Трасса запроса: этапы с общим request_id, сохраняются в таблицу trace_events.

Секреты в трассу не попадают: только вопрос, найденные фрагменты, вызовы инструментов с аргументами модели, их результаты, шаги LLM и итог.
Служебный токен и Bearer-токены до этого кода не доходят.
"""

from dataclasses import dataclass, field
from typing import Any
from uuid import UUID

from psycopg.types.json import Jsonb

from nimbus.storage.db import DictPool


@dataclass
class Tracer:
    request_id: UUID
    events: list[tuple[str, dict[str, Any], int | None]] = field(default_factory=list)

    def add(self, stage: str, payload: dict[str, Any], duration_ms: int | None = None) -> None:
        self.events.append((stage, payload, duration_ms))

    async def save(self, pool: DictPool) -> None:
        """Записывает накопленные этапы одной транзакцией."""
        if not self.events:
            return
        async with pool.connection() as conn, conn.cursor() as cur:
            await cur.executemany(
                "INSERT INTO trace_events (request_id, stage, payload, duration_ms) VALUES (%s, %s, %s, %s)",
                [(self.request_id, stage, Jsonb(payload), ms) for stage, payload, ms in self.events],
            )
        self.events.clear()
