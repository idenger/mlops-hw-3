"""
HTTP API агента NimbusDesk.
  POST /chat                             сообщение -> поток SSE: start, text, tool, proposal, finish
  POST /proposals/{proposal_id}/confirm  подтверждение предложения диалога -> обращение в NimbusDesk
  GET  /requests/{request_id}            состояние запроса и его трасса
  GET  /memory, PUT|DELETE /memory/{key}  память пользователя: список, сохранить или изменить, удалить

Авторизация: Authorization: Bearer <токен>. Токены учебных пользователей - переменные
TOKEN_<USER> из .env (TOKEN_ALICE -> alice). Пользователь определяется только по токену.
"""
import json
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import asdict
from typing import Annotated
from uuid import UUID

from fastapi import Depends, FastAPI, Header, HTTPException, Path, Response
from fastapi.responses import StreamingResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field

from nimbus.agent import store
from nimbus.agent.domain_client import DomainError
from nimbus.agent.engine import Event
from nimbus.agent.memory import Fact
from nimbus.agent.service import AgentService, ProposalNotFound
from nimbus.config import load_config
from nimbus.storage.db import apply_schema, make_pool

cfg = load_config()
pool = make_pool(cfg.infra.database_url)
service: AgentService | None = None   # создаётся в lifespan: загрузка эмбеддингов занимает секунды


def load_tokens() -> dict[str, str]:
    """{токен: user_id} из переменных TOKEN_<USER>. Пустые значения пропускаются."""
    return {value: key.removeprefix("TOKEN_").lower()
            for key, value in os.environ.items() if key.startswith("TOKEN_") and value}


TOKENS = load_tokens()

CONFLICTS = {
    "busy": "в этом диалоге уже выполняется запрос",
    "key_running": "запрос с этим Idempotency-Key ещё выполняется",
    "key_reused": "Idempotency-Key уже использован для другого сообщения",
    "duplicate_key": "Idempotency-Key уже использован",
}
CONFIRM_CODES = {"created": 201, "already_created": 200, "rejected": 409, "unavailable": 503}


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global service
    apply_schema(cfg.infra.database_url)
    await pool.open()
    await store.fail_stale_requests(pool)  # running от прошлого запуска уже никто не завершит
    service = AgentService.create(cfg, pool)
    yield
    await service.close()
    await pool.close()


app = FastAPI(title="NimbusDesk agent API", lifespan=lifespan)
bearer = HTTPBearer(auto_error=False)


def current_user(auth: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)]) -> str:
    user = TOKENS.get(auth.credentials) if auth else None
    if user is None:
        raise HTTPException(401, "неверный или отсутствующий токен", headers={"WWW-Authenticate": "Bearer"})
    return user


def get_service() -> AgentService:
    if service is None:
        raise HTTPException(503, "агент ещё запускается")
    return service


User = Annotated[str, Depends(current_user)]
Service = Annotated[AgentService, Depends(get_service)]
IdempotencyKey = Annotated[str, Header(pattern=r"^[A-Za-z0-9_.:-]{1,100}$")]
Session = Annotated[str, Field(pattern=r"^[A-Za-z0-9_.-]{1,64}$", description="Имя диалога, например demo")]

MemoryKey = Annotated[str, Path(pattern=r"^[a-z][a-z0-9_]{0,63}$", description="Например client_os")]


class ChatRequest(BaseModel):
    session: Session
    message: str = Field(min_length=1, max_length=4000)


class ConfirmRequest(BaseModel):
    session: Session


class MemoryValue(BaseModel):
    value: str = Field(min_length=1, max_length=500)


def sse(event: Event) -> str:
    """Событие SSE: тип отдельно от данных, служебные события не смешиваются с текстом ответа."""
    return f"event: {event.type}\ndata: {json.dumps(event.data, ensure_ascii=False)}\n\n"


async def sse_stream(first: Event, events: AsyncIterator[Event]) -> AsyncIterator[str]:
    yield sse(first)
    async for event in events:
        yield sse(event)


@app.get("/health")
async def health() -> dict:
    return {"status": "ok", "preset": cfg.app.preset}


@app.post("/chat", responses={200: {"content": {"text/event-stream": {}}}})
async def chat(body: ChatRequest, user: User, svc: Service, idempotency_key: IdempotencyKey) -> StreamingResponse:
    events = svc.chat(user, body.session, body.message, idempotency_key)
    try:
        first = await anext(events)  # конфликты и недоступность domain - обычным HTTP-кодом, до потока
    except store.Conflict as e:
        raise HTTPException(409, CONFLICTS[e.reason])
    except DomainError as e:
        code = 403 if e.status in (401, 403) else 503
        raise HTTPException(code, f"NimbusDesk: {e.detail}")
    return StreamingResponse(sse_stream(first, events), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Request-Id": first.data["request_id"]})


@app.post("/proposals/{proposal_id}/confirm")
async def confirm(proposal_id: UUID, body: ConfirmRequest, user: User, svc: Service,
                  idempotency_key: IdempotencyKey, response: Response) -> dict:
    """201 - обращение создано, 200 - уже было создано (повтор), 409 - предложение заменено или
    изменено, 503 - ответ NimbusDesk потерян: повтор с тем же proposal_id безопасен."""
    try:
        result = await svc.confirm(user, body.session, proposal_id, idempotency_key)
    except ProposalNotFound:
        raise HTTPException(404, "предложение не найдено")
    except store.Conflict as e:
        raise HTTPException(409, CONFLICTS[e.reason])
    response.status_code = CONFIRM_CODES[result.status]
    return asdict(result)


@app.get("/requests/{request_id}")
async def get_request(request_id: UUID, user: User) -> dict:
    """Состояние запроса и трасса. Чужой запрос и несуществующий - одинаковый 404."""
    row = await store.get_request(pool, request_id)
    if row is None or row["user_id"] != user:
        raise HTTPException(404, "запрос не найден")
    return {"request": row, "trace": await store.get_trace(pool, request_id)}


@app.get("/memory")
async def list_memory(user: User, svc: Service) -> list[Fact]:
    """Свои актуальные факты (удалённые не показываются)."""
    return await svc.memory.list(user)


@app.put("/memory/{key}")
async def remember(key: MemoryKey, body: MemoryValue, user: User, svc: Service) -> dict:
    """Сохранить или изменить факт. indexed=false - индекс недоступен: факт сохранён, но в поиск
    попадёт после повтора команды или make rebuild-memory."""
    fact, indexed = await svc.memory.remember(user, key, body.value)
    return fact.model_dump() | {"indexed": indexed}


@app.delete("/memory/{key}")
async def forget(key: MemoryKey, user: User, svc: Service) -> dict:
    fact = await svc.memory.forget(user, key)
    if fact is None:
        raise HTTPException(404, "факт не найден")
    return {"key": key, "version": fact.version, "deleted": True}
