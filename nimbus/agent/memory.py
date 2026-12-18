"""
Долговременная память пользователя: факты "ключ: значение" (например client_os: Linux).

Источник истины - таблица memory_facts в PostgreSQL: значение, версия, признак удаления.
В Qdrant только векторы: point id = fact_id, в payload владелец, ключ и версия (значения нет).
При извлечении каждый найденный вектор сверяется с PostgreSQL: факт есть, владелец тот же,
не удалён, версия совпадает. Поэтому отставший индекс (вектор удалённого или старого факта,
чужой вектор) не попадает в контекст модели.

Записывает память только пользователь явной командой (API, CLI), у модели такого инструмента нет.

CLI: python -m nimbus.agent.memory rebuild   - привести индекс в соответствие с PostgreSQL
"""

import argparse
import asyncio
import logging
import time
from datetime import datetime
from uuid import UUID

import psycopg
from omegaconf import DictConfig
from psycopg.rows import dict_row
from pydantic import BaseModel
from qdrant_client import QdrantClient, models

from nimbus.agent.trace import Tracer
from nimbus.agent.vectors import Embedder, ensure_collection, get_embedder, get_qdrant
from nimbus.config import load_config
from nimbus.storage.db import DictPool

log = logging.getLogger(__name__)

INDEXES = {"user_id": models.PayloadSchemaType.KEYWORD}
FACT_COLUMNS = "fact_id, key, value, version, updated_at"


class Fact(BaseModel):
    key: str
    value: str
    version: int
    updated_at: datetime


def fact_text(key: str, value: str) -> str:
    """Текст для эмбеддинга факта."""
    return f"{key}: {value}"


def put_vector(qdrant: QdrantClient, embedder: Embedder, collection: str,
               fact_id: UUID, user_id: str, key: str, value: str, version: int) -> None:
    """Вектор факта. В payload нет значения: устаревший вектор не может выдать старый текст."""
    vector = embedder.passages([fact_text(key, value)])[0]
    qdrant.upsert(collection, wait=True, points=[models.PointStruct(
        id=str(fact_id), vector=vector, payload={"user_id": user_id, "key": key, "version": version})])


def check_point(point_version: int, row: dict | None, user_id: str) -> str | None:
    """Причина не брать найденный вектор в контекст, None - факт актуален."""
    if row is None:
        return "missing"
    if row["user_id"] != user_id:
        return "owner"
    if row["deleted"]:
        return "deleted"
    if row["version"] != point_version:
        return "stale_version"
    return None


class Memory:
    def __init__(self, cfg: DictConfig, pool: DictPool, qdrant: QdrantClient, embedder: Embedder):
        self.rcfg = cfg.retrieval
        self.collection = cfg.retrieval.memory_collection
        self.pool = pool
        self.qdrant = qdrant
        self.embedder = embedder
        ensure_collection(qdrant, self.collection, embedder.dim, INDEXES)

    # ---------- явные команды пользователя ----------

    async def remember(self, user_id: str, key: str, value: str) -> tuple[Fact, bool]:
        """Сохранить или изменить факт (версия +1). Второе значение - удалось ли обновить индекс.
        Если индекс недоступен, факт всё равно сохранён: повтор команды или rebuild это исправят."""
        async with self.pool.connection() as conn:
            row = await (await conn.execute(
                "INSERT INTO memory_facts (user_id, key, value) VALUES (%s, %s, %s)"
                " ON CONFLICT (user_id, key) DO UPDATE SET value = EXCLUDED.value, deleted = false,"
                " version = memory_facts.version + 1, updated_at = now()"
                f" RETURNING {FACT_COLUMNS}",
                (user_id, key, value),
            )).fetchone()
        assert row is not None  # RETURNING возвращает строку и при вставке, и при обновлении
        try:
            await asyncio.to_thread(self.index_fact, row["fact_id"], user_id, key, value, row["version"])
            indexed = True
        except Exception:
            log.exception("memory index failed for fact %s", row["fact_id"])
            indexed = False
        return Fact(**row), indexed

    async def forget(self, user_id: str, key: str) -> Fact | None:
        """Удалить факт: в PostgreSQL признак deleted, значение стирается, версия +1; затем вектор.
        None - такого факта нет (или уже удалён)."""
        async with self.pool.connection() as conn:
            row = await (await conn.execute(
                "UPDATE memory_facts SET deleted = true, value = '', version = version + 1, updated_at = now()"
                f" WHERE user_id = %s AND key = %s AND NOT deleted RETURNING {FACT_COLUMNS}",
                (user_id, key),
            )).fetchone()
        if row is None:
            return None
        try:  # не удалось - не страшно: при извлечении вектор отсеется по deleted, rebuild его уберёт
            ids: list[models.ExtendedPointId] = [str(row["fact_id"])]
            await asyncio.to_thread(self.qdrant.delete, self.collection,
                                    points_selector=models.PointIdsList(points=ids), wait=True)
        except Exception:
            log.exception("memory vector delete failed for fact %s", row["fact_id"])
        return Fact(**row)

    async def list(self, user_id: str) -> list[Fact]:
        async with self.pool.connection() as conn:
            rows = await (await conn.execute(
                f"SELECT {FACT_COLUMNS} FROM memory_facts WHERE user_id = %s AND NOT deleted ORDER BY key",
                (user_id,),
            )).fetchall()
        return [Fact(**r) for r in rows]

    # ---------- извлечение для ответа ----------

    async def recall(self, user_id: str, query: str, tracer: Tracer) -> list[str]:
        """Актуальные факты пользователя, близкие к вопросу: строки "ключ: значение" для контекста."""
        started = time.monotonic()
        points = await asyncio.to_thread(self.search, user_id, query)
        async with self.pool.connection() as conn:
            rows = await (await conn.execute(
                "SELECT fact_id, user_id, key, value, version, deleted FROM memory_facts WHERE fact_id = ANY(%s)",
                ([UUID(str(p.id)) for p in points],),
            )).fetchall()
        by_id = {str(r["fact_id"]): r for r in rows}

        facts, used, skipped = [], [], []
        for p in points:
            payload = p.payload or {}
            row = by_id.get(str(p.id))
            reason = check_point(payload.get("version", -1), row, user_id)
            if reason:
                skipped.append({"fact_id": str(p.id), "reason": reason})
            elif row and len(facts) < self.rcfg.memory_top_k:
                facts.append(fact_text(row["key"], row["value"]))
                used.append({"key": row["key"], "version": row["version"], "score": round(p.score, 4)})
        # в трассу ключи и версии, без значений: это личные данные
        tracer.add("memory", {"found": len(points), "used": used, "skipped": skipped},
                   round((time.monotonic() - started) * 1000))
        return facts

    # ---------- работа с индексом (синхронно: вызывается через asyncio.to_thread или из CLI) ----------

    def search(self, user_id: str, query: str) -> list[models.ScoredPoint]:
        """Кандидаты из Qdrant только среди векторов владельца; запас на отсев устаревших."""
        return self.qdrant.query_points(
            self.collection,
            query=self.embedder.query(query),
            query_filter=models.Filter(must=[
                models.FieldCondition(key="user_id", match=models.MatchValue(value=user_id))]),
            limit=self.rcfg.candidates,
            score_threshold=self.rcfg.memory_min_score,
            with_payload=True,
        ).points

    def index_fact(self, fact_id: UUID, user_id: str, key: str, value: str, version: int) -> None:
        """Тесты вызывают его и напрямую, чтобы воспроизвести отставший индекс."""
        put_vector(self.qdrant, self.embedder, self.collection, fact_id, user_id, key, value, version)


def rebuild(cfg: DictConfig, qdrant: QdrantClient, embedder: Embedder) -> dict:
    """Индекс памяти по PostgreSQL: недостающие и устаревшие векторы пересоздаются, лишние удаляются."""
    collection = cfg.retrieval.memory_collection
    ensure_collection(qdrant, collection, embedder.dim, INDEXES)
    with psycopg.connect(cfg.infra.database_url) as conn:
        live = {str(r["fact_id"]): r for r in conn.cursor(row_factory=dict_row).execute(
            "SELECT fact_id, user_id, key, value, version FROM memory_facts WHERE NOT deleted").fetchall()}

    indexed: dict[str, dict] = {}  # point id -> payload в индексе
    offset = None
    while True:
        points, offset = qdrant.scroll(collection, limit=256, offset=offset, with_payload=True)
        indexed |= {str(p.id): p.payload or {} for p in points}
        if offset is None:
            break

    extra: list[models.ExtendedPointId] = [pid for pid in indexed if pid not in live]
    if extra:
        qdrant.delete(collection, points_selector=models.PointIdsList(points=extra), wait=True)
    # владелец, ключ и версия в индексе должны совпадать с PostgreSQL
    outdated = [r for pid, r in live.items()
                if indexed.get(pid) != {"user_id": r["user_id"], "key": r["key"], "version": r["version"]}]
    for r in outdated:
        put_vector(qdrant, embedder, collection, r["fact_id"], r["user_id"], r["key"], r["value"], r["version"])
    return {"facts": len(live), "reindexed": len(outdated), "removed": len(extra)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Индекс памяти пользователей")
    parser.add_argument("command", choices=["rebuild"])
    parser.parse_args()
    cfg = load_config()
    print("memory:", rebuild(cfg, get_qdrant(cfg), get_embedder(cfg)))


if __name__ == "__main__":
    main()
