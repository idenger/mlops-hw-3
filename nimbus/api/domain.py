"""HTTP API NimbusDesk: тариф и статус своей организации, обращения.

Вызывается только агентом. Агент передаёт служебный токен (X-Service-Token) и
пользователя из проверенного Bearer-токена (X-User-Id). Организацию и роль сервер
определяет сам по domain.identities, поэтому аргументы модели на них не влияют.
"""
import hashlib
import json
import secrets
from contextlib import asynccontextmanager
from typing import Annotated, LiteralString

from fastapi import Depends, FastAPI, Header, HTTPException, Path, Response
from fastapi.responses import StreamingResponse

from nimbus.config import load_config
from nimbus.schemas import ID_PATTERN, Account, Identity, ServiceStatus, Ticket, TicketCreate
from nimbus.storage.db import apply_schema, make_pool

cfg = load_config()
pool = make_pool(cfg.infra.database_url)

LOST_WRITE_FAULT = "lost_write_response_once"


@asynccontextmanager
async def lifespan(_app: FastAPI):
    apply_schema(cfg.infra.database_url)  # идемпотентно
    await pool.open()
    yield
    await pool.close()


app = FastAPI(title="NimbusDesk domain API", lifespan=lifespan)


# ---------- помощники ----------

async def fetch_one(sql: LiteralString, *params) -> dict | None:
    async with pool.connection() as conn:
        return await (await conn.execute(sql, params)).fetchone()


async def caller(
    x_service_token: Annotated[str | None, Header()] = None,
    x_user_id: Annotated[str | None, Header()] = None,
) -> Identity:
    """Проверяет служебный токен и находит пользователя. Организация и роль - из БД."""
    if not x_service_token or not secrets.compare_digest(
        x_service_token.encode(), cfg.infra.service_secret.encode()
    ):
        raise HTTPException(401, "invalid service token")
    row = await fetch_one(
        "SELECT user_id, tenant_id, role FROM domain.identities WHERE user_id = %s", x_user_id
    )
    if row is None:
        raise HTTPException(403, "unknown user")
    return Identity(**row)


Caller = Annotated[Identity, Depends(caller)]


async def take_fault(conn, name: str) -> bool:
    """Списывает одно срабатывание сбоя, если он включён (строка в domain.faults)."""
    row = await (await conn.execute(
        "UPDATE domain.faults SET remaining = remaining - 1"
        " WHERE name = %s AND remaining > 0 RETURNING name",
        (name,),
    )).fetchone()
    return row is not None


async def lost_response():
    """Тело, которое обрывается: клиент получает заголовки, но не результат."""
    raise ConnectionAbortedError(LOST_WRITE_FAULT)
    yield b""  # недостижимо: нужно только чтобы функция стала генератором


# ---------- ручки ----------

@app.get("/health")
async def health() -> dict:
    await fetch_one("SELECT 1")
    return {"status": "ok"}


@app.get("/me")
async def me(user: Caller) -> Identity:
    return user


@app.get("/account")
async def account(user: Caller) -> Account:
    """Тариф и параметры организации вызывающего."""
    row = await fetch_one("SELECT * FROM domain.accounts WHERE tenant_id = %s", user.tenant_id)
    if row is None:
        raise HTTPException(404, "account not found")
    return Account(**row)


@app.get("/services/{service_id}/status")
async def service_status(
    user: Caller, service_id: Annotated[str, Path(pattern=ID_PATTERN)]
) -> ServiceStatus:
    """Текущий статус сервиса в регионе организации вызывающего."""
    row = await fetch_one(
        "SELECT s.* FROM domain.service_statuses s"
        " JOIN domain.accounts a ON a.region = s.region"
        " WHERE a.tenant_id = %s AND s.service_id = %s",
        user.tenant_id, service_id,
    )
    if row is None:
        raise HTTPException(404, f"unknown service: {service_id}")
    return ServiceStatus(**row)


@app.get("/tickets/{ticket_id}")
async def get_ticket(user: Caller, ticket_id: Annotated[str, Path(pattern=ID_PATTERN)]) -> Ticket:
    """Обращение: user видит только свои, operator - все обращения своей организации."""
    row = await fetch_one("SELECT * FROM domain.tickets WHERE ticket_id = %s", ticket_id)
    allowed = row is not None and row["tenant_id"] == user.tenant_id and (
        user.role == "operator" or row["user_id"] == user.user_id
    )
    if row is None or not allowed:
        # одинаковый ответ для "нет такого" и "чужое": существование не раскрываем
        raise HTTPException(404, "ticket not found or access denied")
    return Ticket(**row)


@app.post("/tickets", status_code=201, response_model=Ticket)
async def create_ticket(
    user: Caller,
    body: TicketCreate,
    response: Response,
    idempotency_key: Annotated[str, Header(min_length=8, max_length=100)],
):
    """Создаёт обращение. Повтор с тем же Idempotency-Key возвращает то же обращение (200)."""
    request_hash = hashlib.sha256(
        json.dumps([user.user_id, body.model_dump()], sort_keys=True).encode()
    ).hexdigest()

    async with pool.connection() as conn:  # одна транзакция, commit при выходе из блока
        if body.service_id is not None:
            known = await (await conn.execute(
                "SELECT 1 FROM domain.service_statuses WHERE service_id = %s LIMIT 1",
                (body.service_id,),
            )).fetchone()
            if known is None:
                raise HTTPException(422, f"unknown service: {body.service_id}")

        row = await (await conn.execute(
            "INSERT INTO domain.tickets (user_id, tenant_id, service_id, subject, description,"
            " priority, idempotency_key, request_hash) VALUES (%s, %s, %s, %s, %s, %s, %s, %s)"
            " ON CONFLICT (idempotency_key) DO NOTHING RETURNING *",
            (user.user_id, user.tenant_id, body.service_id, body.subject, body.description,
             body.priority, idempotency_key, request_hash),
        )).fetchone()
        created = row is not None
        if row is None:  # ключ уже был: это повтор
            row = await (await conn.execute(
                "SELECT * FROM domain.tickets WHERE idempotency_key = %s", (idempotency_key,)
            )).fetchone()
            if row is None or row["request_hash"] != request_hash:
                raise HTTPException(409, "idempotency key reused with different content")
        fault = created and await take_fault(conn, LOST_WRITE_FAULT)

    # здесь запись уже зафиксирована в БД
    if fault:
        return StreamingResponse(lost_response(), media_type="application/json")
    if not created:
        response.status_code = 200
    return Ticket(**row)
