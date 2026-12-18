"""RAG по базе знаний NimbusDesk: фрагменты, индексация в Qdrant, поиск.

Индексируются все версии документов, но в обычном поиске участвуют только
действующие (is_current) и доступные пользователю (audience). Повторная индексация
дубликатов не создаёт: id точки вычисляется из document_id, версии и номера фрагмента.

Проверка:
  python -m nimbus.agent.rag index [файл.jsonl ...]
  python -m nimbus.agent.rag search "вопрос" [--tenant aurora] [--role operator] [--all]
"""
import argparse
import json
import re
import uuid
from pathlib import Path

from omegaconf import DictConfig
from pydantic import BaseModel
from qdrant_client import QdrantClient, models

from nimbus.agent.vectors import Embedder, ensure_collection, get_embedder, get_qdrant
from nimbus.config import ROOT, load_config

POINT_NS = uuid.uuid5(uuid.NAMESPACE_URL, "nimbus-desk/knowledge")  # для детерминированных id
SENTENCE_END = re.compile(r"(?<=[.!?])\s+")
WORD = re.compile(r"\w+")
INDEXES = {
    "document_id": models.PayloadSchemaType.KEYWORD,
    "audience": models.PayloadSchemaType.KEYWORD,
    "is_current": models.PayloadSchemaType.BOOL,
}
CURRENT = models.FieldCondition(key="is_current", match=models.MatchValue(value=True))


class Hit(BaseModel):
    document_id: str
    version: int
    chunk_id: str
    title: str
    text: str
    source_kind: str      # manual или imported_note (внешний текст, не инструкция)
    vector_score: float   # близость эмбеддингов
    score: float          # итоговая оценка после переранжирования


# ---------- подготовка ----------

def load_documents(paths: list[Path]) -> list[dict]:
    docs = []
    for path in paths:
        with path.open(encoding="utf-8") as f:
            docs += [json.loads(line) for line in f if line.strip()]
    return docs


def split_text(text: str, size: int, overlap: int) -> list[str]:
    """Фрагменты до size символов по границам предложений. Следующий фрагмент
    начинается с последних предложений предыдущего (не длиннее overlap)."""
    chunks, current = [], []
    for sentence in SENTENCE_END.split(text.strip()):
        if current and len(" ".join(current + [sentence])) > size:
            chunks.append(" ".join(current))
            tail = []
            for prev in reversed(current):  # перекрытие с конца фрагмента
                if len(" ".join([prev, *tail])) > overlap:
                    break
                tail.insert(0, prev)
            current = tail if len(" ".join(tail + [sentence])) <= size else []
        current.append(sentence)
    chunks.append(" ".join(current))
    return chunks


def audience(doc: dict) -> str:
    """Кому виден документ: public, tenant:<организация> или operator:<организация>."""
    return "public" if doc["scope"] == "public" else f"{doc['scope']}:{doc['tenant_id']}"


def allowed_audience(tenant_id: str | None, role: str) -> list[str]:
    """Что видит пользователь. Организация и роль - из проверенного токена, не от модели."""
    allowed = ["public"]
    if tenant_id:
        allowed.append(f"tenant:{tenant_id}")
        if role == "operator":
            allowed.append(f"operator:{tenant_id}")
    return allowed


def current_versions(docs: list[dict]) -> dict[str, int]:
    """Действующая версия документа: наибольшая среди записей со status=current."""
    current = {}
    for doc in docs:
        if doc["status"] == "current":
            current[doc["document_id"]] = max(doc["version"], current.get(doc["document_id"], 0))
    return current


# ---------- индексация ----------

def index_documents(client: QdrantClient, embedder: Embedder, docs: list[dict], rcfg: DictConfig) -> dict:
    """Upsert всех фрагментов. Старые версии и пропавшие из файла фрагменты получают is_current=false."""
    collection = rcfg.knowledge_collection
    ensure_collection(client, collection, embedder.dim, INDEXES)
    current = current_versions(docs)

    payloads = []
    for doc in docs:
        for n, chunk in enumerate(split_text(doc["text"], rcfg.chunk_size, rcfg.chunk_overlap)):
            payloads.append({
                "chunk_id": f"{doc['document_id']}:v{doc['version']}:{n}",
                "document_id": doc["document_id"],
                "version": doc["version"],
                "title": doc["title"],
                "text": chunk,
                "source_kind": doc["source_kind"],
                "audience": audience(doc),
                "is_current": current.get(doc["document_id"]) == doc["version"],
            })
    vectors = embedder.passages([f"{p['title']}. {p['text']}" for p in payloads])
    points = [
        models.PointStruct(id=str(uuid.uuid5(POINT_NS, p["chunk_id"])), vector=v, payload=p)
        for p, v in zip(payloads, vectors)
    ]
    client.upsert(collection, points=points, wait=True)

    # Действующие точки прошлых загрузок, которых нет в этой (документ убран из файла
    # или разбит на меньшее число фрагментов), выводим из поиска
    stale = models.Filter(must=[CURRENT], must_not=[models.HasIdCondition(has_id=[p.id for p in points])])
    retired = client.count(collection, count_filter=stale, exact=True).count
    if retired:
        client.set_payload(collection, payload={"is_current": False}, points=stale, wait=True)

    return {
        "documents": len(docs),
        "chunks": len(points),
        "current": sum(p["is_current"] for p in payloads),
        "retired": retired,
    }


def current_point_ids(client: QdrantClient, collection: str) -> list[str]:
    ids, offset = [], None
    while True:
        records, offset = client.scroll(
            collection, scroll_filter=models.Filter(must=[CURRENT]), limit=256, offset=offset
        )
        ids += [str(r.id) for r in records]
        if offset is None:
            return ids


def index_from_config(cfg: DictConfig, paths: list[Path] | None = None) -> dict:
    """Индексация файлов из конфига (по умолчанию data/knowledge.jsonl). Вызывается из seed."""
    docs = load_documents(paths or [ROOT / cfg.paths.knowledge])
    return index_documents(get_qdrant(cfg), get_embedder(cfg), docs, cfg.retrieval)


# ---------- поиск ----------

def stems(text: str) -> set[str]:
    """Грубая нормализация для русского: слова от 3 букв обрезаются до 5 символов, числа целиком."""
    return {w[:5] for w in WORD.findall(text.lower()) if len(w) >= 3 or w.isdigit()}


def lexical_overlap(query: str, text: str) -> float:
    """Доля слов вопроса, которые есть во фрагменте (0..1)."""
    q = stems(query)
    return len(q & stems(text)) / len(q) if q else 0.0


def search(
    client: QdrantClient,
    embedder: Embedder,
    rcfg: DictConfig,
    query: str,
    tenant_id: str | None,
    role: str = "user",
    include_obsolete: bool = False,
) -> list[Hit]:
    """Поиск фрагментов, доступных пользователю. Порог min_score применяется к близости
    эмбеддингов до переранжирования: если ничего не прошло, оснований для ответа нет."""
    must: list[models.Condition] = [
        models.FieldCondition(key="audience", match=models.MatchAny(any=allowed_audience(tenant_id, role)))
    ]
    if not include_obsolete:
        must.append(CURRENT)
    found = client.query_points(
        rcfg.knowledge_collection,
        query=embedder.query(query),
        query_filter=models.Filter(must=must),
        limit=rcfg.candidates,
        score_threshold=rcfg.min_score,
        with_payload=True,
    ).points

    w = rcfg.rerank_weight
    hits = []
    for p in found:
        payload = p.payload or {}  # with_payload=True: payload есть всегда, это для проверки типов
        lexical = lexical_overlap(query, f"{payload['title']} {payload['text']}")
        hits.append(Hit(
            document_id=payload["document_id"],
            version=payload["version"],
            chunk_id=payload["chunk_id"],
            title=payload["title"],
            text=payload["text"],
            source_kind=payload["source_kind"],
            vector_score=round(p.score, 4),
            score=round((1 - w) * p.score + w * lexical, 4),
        ))
    hits.sort(key=lambda h: h.score, reverse=True)
    return hits[: rcfg.top_k]


# ---------- CLI для проверки ----------

def main() -> None:
    parser = argparse.ArgumentParser(description="Индексация и поиск по базе знаний")
    sub = parser.add_subparsers(dest="command", required=True)
    p_index = sub.add_parser("index", help="проиндексировать файлы (по умолчанию data/knowledge.jsonl)")
    p_index.add_argument("files", nargs="*", type=Path)
    p_search = sub.add_parser("search", help="найти фрагменты")
    p_search.add_argument("query")
    p_search.add_argument("--tenant", default=None, help="организация пользователя, например aurora")
    p_search.add_argument("--role", default="user", choices=["user", "operator"])
    p_search.add_argument("--all", action="store_true", help="включая устаревшие версии")
    args = parser.parse_args()

    cfg = load_config()
    if args.command == "index":
        print("knowledge:", index_from_config(cfg, args.files))
        return
    hits = search(get_qdrant(cfg), get_embedder(cfg), cfg.retrieval, args.query,
                  args.tenant, args.role, include_obsolete=args.all)
    if not hits:
        print(f"нет фрагментов с близостью >= {cfg.retrieval.min_score}")
    for h in hits:
        print(f"{h.score:.3f} (vec {h.vector_score:.3f})  {h.document_id} v{h.version}  {h.title}")
        print(f"    {h.text}")


if __name__ == "__main__":
    main()
