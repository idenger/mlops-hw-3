"""Общие фикстуры контрактных тестов.

Зависимости тестов - без ключей внешних провайдеров:
  - PostgreSQL: отдельная БД (имя обязано оканчиваться на _test), перед каждым тестом очищается;
  - Qdrant: режим в памяти процесса (qdrant-client ":memory:"), база знаний индексируется один раз;
  - эмбеддинги: та же модель FastEmbed на CPU, что и в агенте;
  - LLM: имитатор FakeLLM с заранее заданными шагами;
  - domain: настоящее приложение NimbusDesk в том же процессе (ASGI), с той же БД.
Запуск: make test.
"""
import asyncio
import json
from collections.abc import AsyncIterator, Callable, Sequence
from typing import Any

import httpx
import psycopg
import pytest
from omegaconf import DictConfig
from psycopg import sql
from psycopg.conninfo import conninfo_to_dict, make_conninfo
from qdrant_client import QdrantClient

import nimbus.api.agent as agent_api
import nimbus.api.domain as domain_api
from nimbus.agent.domain_client import DomainClient
from nimbus.agent.engine import Agent
from nimbus.agent.llm import LLMError, LLMStep, ToolCall
from nimbus.agent.memory import Memory
from nimbus.agent.rag import index_documents, load_documents
from nimbus.agent.service import AgentService
from nimbus.agent.tools import Toolbox
from nimbus.agent.vectors import Embedder, get_embedder
from nimbus.config import ROOT, load_config
from nimbus.seed import seed_domain
from nimbus.storage.db import DictPool, apply_schema, make_pool

CFG = load_config()
DB_URL = CFG.infra.database_url
DB_NAME = str(conninfo_to_dict(DB_URL).get("dbname") or "")
if not DB_NAME.endswith("_test"):  # защита рабочей БД от TRUNCATE
    pytest.exit("DATABASE_URL должен указывать на тестовую БД (имя *_test)", returncode=2)

TOKENS = {"alice": "token-alice", "anton": "token-anton", "olga": "token-olga", "boris": "token-boris"}


class FakeLLM:
    """Имитатор модели. Шаг - список из строк (текст ответа) и ToolCall (вызовы инструментов).
    seen - что модель получила на каждом шаге."""

    def __init__(self, steps: Sequence[list[str | ToolCall]] = (), delay: float = 0.0, fail: bool = False):
        self.steps = list(steps)
        self.delay = delay
        self.fail = fail
        self.seen: list[list[Any]] = []

    async def stream(self, messages: list[Any], tools: list[Any]) -> AsyncIterator[str | LLMStep]:
        self.seen.append(messages)
        if self.fail:
            raise LLMError("APIConnectionError: Connection error.")
        step = self.steps.pop(0) if self.steps else ["готово"]
        texts = [x for x in step if isinstance(x, str)]
        calls = [x for x in step if isinstance(x, ToolCall)]
        for text in texts:
            await asyncio.sleep(self.delay)
            yield text
        yield LLMStep("".join(texts), calls, "tool_calls" if calls else "stop", None)

    def system(self, step: int = 0) -> str:
        """Системное сообщение, которое модель получила на шаге step."""
        return self.seen[step][0]["content"]


class NetworkTransport(httpx.AsyncBaseTransport):
    """ASGI-транспорт к domain. Оборванный ответ (сбой lost_write_response_once) превращается
    в ту же ошибку, что и по сети через uvicorn: httpx.RemoteProtocolError."""

    def __init__(self, app: Any):
        self.inner = httpx.ASGITransport(app=app)

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        try:
            return await self.inner.handle_async_request(request)
        except ConnectionAbortedError as e:
            raise httpx.RemoteProtocolError(str(e), request=request) from e


@pytest.fixture(scope="session")
def cfg() -> DictConfig:
    return CFG


@pytest.fixture(scope="session")
def database() -> str:
    """Тестовая БД: создаётся при первом запуске, схема применяется всегда (идемпотентно)."""
    with psycopg.connect(make_conninfo(DB_URL, dbname="postgres"), autocommit=True) as conn:
        if conn.execute("SELECT 1 FROM pg_database WHERE datname = %s", (DB_NAME,)).fetchone() is None:
            conn.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(DB_NAME)))
    apply_schema(DB_URL)
    return DB_URL


@pytest.fixture(scope="session")
def embedder() -> Embedder:
    return get_embedder(CFG)


@pytest.fixture(scope="session")
def qdrant(embedder: Embedder) -> QdrantClient:
    """Qdrant в памяти с проиндексированной базой знаний."""
    client = QdrantClient(":memory:")
    index_documents(client, embedder, load_documents([ROOT / CFG.paths.knowledge]), CFG.retrieval)
    return client


@pytest.fixture(autouse=True)
def clean_state(database: str, qdrant: QdrantClient) -> None:
    """Исходное состояние перед каждым тестом: пустые таблицы агента, исходные данные
    NimbusDesk без сбоев, пустая коллекция памяти."""
    state = json.loads((ROOT / CFG.paths.service_state).read_text(encoding="utf-8"))
    with psycopg.connect(database) as conn:
        conn.execute("TRUNCATE messages, trace_events, proposals, agent_requests, dialogs, memory_facts,"
                     " domain.tickets, domain.faults CASCADE")
        seed_domain(conn, state)
    if qdrant.collection_exists(CFG.retrieval.memory_collection):
        qdrant.delete_collection(CFG.retrieval.memory_collection)


@pytest.fixture
def db(database: str):
    """Синхронное соединение для проверок состояния БД."""
    with psycopg.connect(database, autocommit=True) as conn:
        yield conn


@pytest.fixture
async def pool(database: str) -> AsyncIterator[DictPool]:
    pool = make_pool(database)
    await pool.open()
    yield pool
    await pool.close()


@pytest.fixture
async def domain(database: str) -> AsyncIterator[DomainClient]:
    """Клиент агента к настоящему приложению domain в этом процессе."""
    domain_api.pool = make_pool(database)
    await domain_api.pool.open()
    client = DomainClient("http://domain", CFG.infra.service_secret, 5, transport=NetworkTransport(domain_api.app))
    yield client
    await client.close()
    await domain_api.pool.close()


@pytest.fixture
def make_service(pool: DictPool, domain: DomainClient, qdrant: QdrantClient,
                 embedder: Embedder) -> Callable[..., tuple[AgentService, FakeLLM]]:
    """Сервис агента с имитатором модели: make_service(шаги, delay=..., fail=..., cfg=...)."""
    def make(steps: Sequence[list[str | ToolCall]] = (), delay: float = 0.0, fail: bool = False,
             config: DictConfig = CFG) -> tuple[AgentService, FakeLLM]:
        llm = FakeLLM(steps, delay, fail)
        toolbox = Toolbox(config, domain, pool, qdrant, embedder)
        agent = Agent(config, llm, toolbox)
        return AgentService(config, pool, domain, agent, Memory(config, pool, qdrant, embedder)), llm
    return make


@pytest.fixture
async def api(pool: DictPool) -> AsyncIterator[Callable[[AgentService], httpx.AsyncClient]]:
    """HTTP-клиент к API агента поверх заданного сервиса: api(service)."""
    clients: list[httpx.AsyncClient] = []

    def connect(service: AgentService) -> httpx.AsyncClient:
        agent_api.service, agent_api.pool = service, pool
        agent_api.TOKENS = {token: user for user, token in TOKENS.items()}
        client = httpx.AsyncClient(transport=httpx.ASGITransport(app=agent_api.app), base_url="http://agent")
        clients.append(client)
        return client

    yield connect
    for client in clients:
        await client.aclose()
    agent_api.service = None


def auth(user: str, key: str | None = None) -> dict[str, str]:
    """Заголовки запроса от имени пользователя (и Idempotency-Key, если задан)."""
    headers = {"Authorization": f"Bearer {TOKENS[user]}"}
    return headers | ({"Idempotency-Key": key} if key else {})


@pytest.fixture(name="auth")
def auth_fixture() -> Callable[..., dict[str, str]]:
    return auth


@pytest.fixture
def secrets() -> list[str]:
    """Значения, которые не должны попадать в трассы и ответы."""
    return [CFG.infra.service_secret, *TOKENS.values(), str(conninfo_to_dict(DB_URL).get("password") or "-")]
