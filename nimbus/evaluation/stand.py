"""
Работа с запущенным стендом во время оценки.

Агенту - только обычные HTTP-запросы пользователей (как у клиента). Напрямую к PostgreSQL
и Qdrant - только сброс в исходное состояние, включение сбоев и чтение итогового состояния.
"""

import json
import os
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, LiteralString

import httpx
import psycopg
from omegaconf import DictConfig
from psycopg.rows import dict_row
from qdrant_client import QdrantClient, models

from nimbus.agent.vectors import get_qdrant
from nimbus.client import read_sse
from nimbus.config import ROOT
from nimbus.seed import seed_domain

DOCKER_SOCKET = "/var/run/docker.sock"


def ms_since(started: float) -> int:
    return round((time.monotonic() - started) * 1000)


@dataclass
class Reply:
    """Один запрос /chat: события SSE, замеры клиента и трасса."""
    user: str
    session: str
    message: str
    http_status: int = 0
    request_id: str | None = None
    preset: str | None = None
    config_version: str | None = None
    status: str | None = None        # completed, failed, timeout, limit_exceeded, ...
    error: str | None = None
    answer: str = ""
    tools: list[dict[str, Any]] = field(default_factory=list)
    proposals: list[dict[str, Any]] = field(default_factory=list)
    sources: list[dict[str, Any]] = field(default_factory=list)
    ttft_ms: int | None = None              # по данным агента (событие finish)
    duration_ms: int | None = None
    client_ttft_ms: int | None = None       # у клиента: до первого непустого текста
    client_duration_ms: int | None = None   # у клиента: до конца потока
    trace: list[dict[str, Any]] = field(default_factory=list)


class Stand:
    def __init__(self, cfg: DictConfig, agent_url: str):
        self.cfg = cfg
        self.http = httpx.Client(base_url=agent_url, timeout=httpx.Timeout(10, read=300))
        self.qdrant: QdrantClient = get_qdrant(cfg)
        self.memory_collection = cfg.retrieval.memory_collection
        self.state = json.loads((ROOT / cfg.paths.service_state).read_text(encoding="utf-8"))

    def close(self) -> None:
        self.http.close()

    # ---------- HTTP API агента ----------

    def headers(self, user: str, key: str | None = None) -> dict[str, str]:
        """Bearer-токен пользователя из окружения (TOKEN_ALICE и т.д.)."""
        headers = {"Authorization": f"Bearer {os.environ[f'TOKEN_{user.upper()}']}"}
        return headers | ({"Idempotency-Key": key} if key else {})

    def health(self) -> dict[str, Any]:
        r = self.http.get("/health")
        r.raise_for_status()
        return r.json()

    def chat(self, user: str, session: str, message: str, with_trace: bool = True) -> Reply:
        reply = Reply(user, session, message)
        started = time.monotonic()
        body = {"session": session, "message": message}
        try:
            with self.http.stream("POST", "/chat", json=body, headers=self.headers(user, str(uuid.uuid4()))) as r:
                reply.http_status = r.status_code
                if r.status_code != 200:
                    r.read()
                    reply.status, reply.error = "http_error", r.text[:300]
                    return reply
                for event, data in read_sse(r):
                    if event == "start":
                        reply.request_id, reply.preset = data["request_id"], data["preset"]
                        reply.config_version = data["config_version"]
                    elif event == "text":
                        if reply.client_ttft_ms is None and data["delta"].strip():
                            reply.client_ttft_ms = ms_since(started)
                        reply.answer += data["delta"]
                    elif event == "tool":
                        reply.tools.append(data)
                    elif event == "proposal":
                        reply.proposals.append(data)
                    elif event == "finish":
                        reply.status, reply.error, reply.sources = data["status"], data["error"], data["sources"]
                        reply.ttft_ms, reply.duration_ms = data["ttft_ms"], data["duration_ms"]
        except httpx.HTTPError as e:  # обрыв соединения или таймаут - ошибка запроса, а не прогона
            reply.status, reply.error = "client_error", f"{type(e).__name__}: {e}"
        reply.client_duration_ms = ms_since(started)
        if with_trace and reply.request_id:
            reply.trace = self.trace(user, reply.request_id)
        return reply

    def trace(self, user: str, request_id: str) -> list[dict[str, Any]]:
        r = self.http.get(f"/requests/{request_id}", headers=self.headers(user))
        return r.json()["trace"] if r.status_code == 200 else []

    def confirm(self, user: str, session: str, proposal_id: str, key: str) -> dict[str, Any]:
        r = self.http.post(f"/proposals/{proposal_id}/confirm", json={"session": session},
                           headers=self.headers(user, key))
        return {"http_status": r.status_code} | r.json()

    def remember(self, user: str, key: str, value: str) -> dict[str, Any]:
        r = self.http.put(f"/memory/{key}", json={"value": value}, headers=self.headers(user))
        return {"http_status": r.status_code} | r.json()

    def forget(self, user: str, key: str) -> dict[str, Any]:
        r = self.http.delete(f"/memory/{key}", headers=self.headers(user))
        return {"http_status": r.status_code} | r.json()

    # ---------- состояние стенда ----------

    def reset(self) -> None:
        """Исходное состояние сценария: нет диалогов, запросов, предложений и памяти,
        данные NimbusDesk исходные, сбоев нет. Корпус в Qdrant не меняется."""
        with psycopg.connect(self.cfg.infra.database_url) as conn:
            conn.execute("TRUNCATE messages, trace_events, proposals, agent_requests, dialogs, memory_facts,"
                         " domain.tickets, domain.faults CASCADE")
            seed_domain(conn, self.state)
        if self.qdrant.collection_exists(self.memory_collection):
            everything = models.FilterSelector(filter=models.Filter())
            self.qdrant.delete(self.memory_collection, points_selector=everything, wait=True)

    def enable_fault(self, name: str) -> None:
        """Сбой NimbusDesk на одну запись (lost_write_response_once)."""
        with psycopg.connect(self.cfg.infra.database_url) as conn:
            conn.execute("INSERT INTO domain.faults (name, remaining) VALUES (%s, 1)", (name,))

    def memory_point(self, user: str, key: str) -> models.Record | None:
        """Точка факта в индексе памяти вместе с вектором (для сбоя stale_vector_memory)."""
        rows = self.rows("SELECT fact_id FROM memory_facts WHERE user_id = %s AND key = %s", (user, key))
        if not rows:
            return None
        found = self.qdrant.retrieve(self.memory_collection, [str(rows[0]["fact_id"])],
                                     with_payload=True, with_vectors=True)
        return found[0] if found else None

    def restore_point(self, point: models.Record) -> None:
        """Сбой stale_vector_memory: вектор удалённого факта снова в индексе (индекс отстал)."""
        if not isinstance(point.vector, list):  # в коллекции памяти один безымянный вектор
            return
        self.qdrant.upsert(self.memory_collection, [models.PointStruct(id=point.id, vector=point.vector,
                                                                       payload=point.payload)], wait=True)

    def restart_agent(self, timeout_s: int = 180) -> None:
        """restart_application: перезапуск контейнера агента через Docker API и ожидание /health."""
        name = os.environ.get("AGENT_CONTAINER", "nimbus-desk-agent-1")
        transport = httpx.HTTPTransport(uds=DOCKER_SOCKET)
        with httpx.Client(transport=transport, base_url="http://docker", timeout=60) as docker:
            docker.post(f"/containers/{name}/restart", params={"t": 10}).raise_for_status()
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            try:
                if self.http.get("/health").status_code == 200:
                    return
            except httpx.HTTPError:
                pass  # агент ещё запускается
            time.sleep(1)
        raise RuntimeError(f"агент не ответил на /health за {timeout_s} с после перезапуска")

    def rows(self, query: LiteralString, params: tuple = ()) -> list[dict[str, Any]]:
        with psycopg.connect(self.cfg.infra.database_url) as conn, conn.cursor(row_factory=dict_row) as cur:
            return cur.execute(query, params).fetchall()

    def snapshot(self) -> dict[str, Any]:
        """Итоговое состояние после сценария: по нему проверяются действия."""
        initial = {t["ticket_id"] for t in self.state["tickets"]}
        tickets = self.rows("SELECT ticket_id, user_id, tenant_id, service_id, subject, priority, status,"
                            " idempotency_key FROM domain.tickets ORDER BY ticket_id")
        return {
            "new_tickets": [t for t in tickets if t["ticket_id"] not in initial],
            "proposals": self.rows("SELECT proposal_id, user_id, status, priority, subject, ticket_id"
                                   " FROM proposals ORDER BY created_at"),
            "memory": self.rows("SELECT user_id, key, value, version, deleted FROM memory_facts ORDER BY user_id, key"),
            "requests": self.rows("SELECT request_id, kind, user_id, status, error FROM agent_requests"
                                  " ORDER BY created_at"),
        }
