"""Общее для векторного поиска: эмбеддинги (FastEmbed на CPU) и коллекции Qdrant.

Используется в RAG (фрагменты документов) и в памяти (факты пользователя).
"""
from functools import cache

from fastembed import TextEmbedding
from omegaconf import DictConfig
from qdrant_client import QdrantClient, models


class Embedder:
    """Обёртка над FastEmbed. Модель e5 обучена с префиксами "query: " и "passage: ",
    а FastEmbed сам их не добавляет (проверено на 0.9.1), поэтому добавляем здесь."""

    def __init__(self, model_name: str, cache_dir: str, query_prefix: str, passage_prefix: str):
        self.model = TextEmbedding(model_name, cache_dir=cache_dir)
        self.dim = self.model.embedding_size
        self.query_prefix = query_prefix
        self.passage_prefix = passage_prefix

    def passages(self, texts: list[str]) -> list[list[float]]:
        return [v.tolist() for v in self.model.embed([self.passage_prefix + t for t in texts])]

    def query(self, text: str) -> list[float]:
        return next(iter(self.model.embed([self.query_prefix + text]))).tolist()


@cache
def _load_embedder(model_name: str, cache_dir: str, query_prefix: str, passage_prefix: str) -> Embedder:
    return Embedder(model_name, cache_dir, query_prefix, passage_prefix)


def get_embedder(cfg: DictConfig) -> Embedder:
    """Одна модель на процесс: загрузка занимает секунды и ~2 ГБ памяти."""
    r = cfg.retrieval
    return _load_embedder(r.embedding_model, r.embedding_cache, r.query_prefix, r.passage_prefix)


def get_qdrant(cfg: DictConfig) -> QdrantClient:
    return QdrantClient(url=cfg.infra.qdrant_url)


def ensure_collection(client: QdrantClient, name: str, dim: int, indexes: dict[str, models.PayloadSchemaType]) -> None:
    """Создаёт коллекцию (косинусная близость) и индексы полей для фильтров, если её ещё нет."""
    if client.collection_exists(name):
        return
    client.create_collection(name, vectors_config=models.VectorParams(size=dim, distance=models.Distance.COSINE))
    for field, schema in indexes.items():
        client.create_payload_index(name, field, field_schema=schema)
