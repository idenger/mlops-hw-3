"""RAG: только действующие версии, обновление и откат документа, вопрос без оснований,
источники ответа только из показанных модели фрагментов."""

from pathlib import Path

from qdrant_client import QdrantClient

from nimbus.agent.engine import cited_sources
from nimbus.agent.rag import index_documents, load_documents, search
from nimbus.config import ROOT

V3 = Path(__file__).parent / "fixtures" / "upload_limits_v3.jsonl"
QUESTION = "Какой максимальный размер файла на тарифе Team?"


def upload_docs(paths: list[Path]) -> list[dict]:
    """Только документы upload_limits: индексировать весь корпус для этой проверки не нужно."""
    return [d for d in load_documents(paths) if d["document_id"] == "upload_limits"]


def versions(hits) -> list[int]:
    return [h.version for h in hits if h.document_id == "upload_limits"]


def test_reindex_removes_old_version(cfg, embedder):
    client = QdrantClient(":memory:")
    corpus = ROOT / cfg.paths.knowledge
    index_documents(client, embedder, upload_docs([corpus]), cfg.retrieval)
    assert versions(search(client, embedder, cfg.retrieval, QUESTION, "aurora"))[:1] == [2]

    stats = index_documents(client, embedder, upload_docs([corpus, V3]), cfg.retrieval)  # вышла v3
    assert stats["current"] == 1  # действующая только v3
    hits = search(client, embedder, cfg.retrieval, QUESTION, "aurora")
    assert versions(hits) == [3] and "2048" in hits[0].text  # v2 и устаревшая v1 в поиск не попадают
    assert set(versions(search(client, embedder, cfg.retrieval, QUESTION, "aurora", include_obsolete=True))) == {1, 2, 3}

    stats = index_documents(client, embedder, upload_docs([corpus]), cfg.retrieval)  # откат: v3 убрали из файла
    assert stats["retired"] == 1  # точка v3 выведена из поиска
    assert versions(search(client, embedder, cfg.retrieval, QUESTION, "aurora")) == [2]


def test_unknown_question_has_no_hits(cfg, qdrant: QdrantClient, embedder):
    hits = search(qdrant, embedder, cfg.retrieval, "В какой стране расположен каждый физический диск NimbusDesk?", "aurora")
    assert hits == []


def test_obsolete_version_never_returned(cfg, qdrant: QdrantClient, embedder):
    hits = search(qdrant, embedder, cfg.retrieval, "Какой лимит файла был на Team в старой версии?", "aurora")
    assert 1 not in versions(hits)


def test_sources_only_from_shown_fragments():
    shown = [{"document_id": "upload_limits", "version": 2}, {"document_id": "api_limits", "version": 2}]
    answer = "Лимит 1024 МиБ [upload_limits v1]. Выдуманное [secret_doc v9]. Повтор [upload_limits v2]."
    assert cited_sources(answer, shown) == [{"document_id": "upload_limits", "version": 2}]
