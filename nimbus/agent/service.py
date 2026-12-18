"""
Жизненный цикл запроса к агенту: диалог, запись запроса, история, запуск цикла,
общий таймаут, остановка при уходе клиента, замеры времени, сохранение итога и трассы.
Здесь же повтор ответа по Idempotency-Key и подтверждение предложения обращения.

Цикл агента работает в отдельной задаче и передаёт события через очередь. Если клиент
ушёл, задача отменяется (status=cancelled), а итог всё равно записывается в БД.
"""

import asyncio
import logging
import time
from collections.abc import AsyncIterator
from dataclasses import asdict, dataclass
from uuid import UUID

from omegaconf import DictConfig

from nimbus.agent import proposals, store
from nimbus.agent.domain_client import DomainClient, DomainError
from nimbus.agent.engine import Agent, Event, Outcome, cited_sources, ms_since
from nimbus.agent.llm import OpenAILLM
from nimbus.agent.memory import Memory
from nimbus.agent.tools import Toolbox, ToolContext
from nimbus.agent.trace import Tracer
from nimbus.agent.vectors import get_embedder, get_qdrant
from nimbus.config import config_version
from nimbus.schemas import TicketCreate
from nimbus.storage.db import DictPool


log = logging.getLogger(__name__)


class ProposalNotFound(LookupError):
    """Нет такого предложения, оно чужое или из другого диалога (ответ одинаковый)."""


@dataclass
class ConfirmResult:
    status: str              # created | already_created | rejected | unavailable
    proposal_id: str
    request_id: str
    ticket_id: str | None = None
    message: str = ""


class AgentService:
    def __init__(self, cfg: DictConfig, pool: DictPool, domain: DomainClient, agent: Agent, memory: Memory):
        self.cfg = cfg
        self.pool = pool
        self.domain = domain
        self.agent = agent
        self.memory = memory
        self.version = config_version(cfg)
        self.slots = asyncio.Semaphore(cfg.agent.max_concurrent_requests)  # параллельно в LLM
        self.tasks: set[asyncio.Task] = set()  # ссылки на задачи, иначе их может собрать GC

    @classmethod
    def create(cls, cfg: DictConfig, pool: DictPool) -> "AgentService":
        """Сервис с настоящими зависимостями: domain, Qdrant, FastEmbed, vLLM."""
        domain = DomainClient(cfg.infra.domain_url, cfg.infra.service_secret, cfg.agent.tool_timeout_s)
        qdrant, embedder = get_qdrant(cfg), get_embedder(cfg)
        toolbox = Toolbox(cfg, domain, pool, qdrant, embedder)
        return cls(cfg, pool, domain, Agent(cfg, OpenAILLM(cfg), toolbox), Memory(cfg, pool, qdrant, embedder))

    async def close(self) -> None:
        await self.domain.close()

    # ---------- сообщение ----------

    async def chat(self, user_id: str, session: str, message: str, idempotency_key: str) -> AsyncIterator[Event]:
        """События запроса: start, затем text/tool/proposal, последним finish.
        До start возможны store.Conflict (диалог занят, ключ занят) и DomainError (нет domain).
        Повтор ключа с тем же сообщением отдаёт сохранённый результат, агент не запускается."""
        me = await self.domain.me(user_id)  # организация и роль - из NimbusDesk, не от клиента
        dialog_id = await store.get_dialog(self.pool, user_id, session)
        try:
            request_id = await store.start_request(
                self.pool, kind="chat", dialog_id=dialog_id, user_id=user_id, idempotency_key=idempotency_key,
                message=message, preset=self.cfg.app.preset, config_version=self.version,
            )
        except store.Conflict as e:
            if e.reason != "duplicate_key":
                raise
            async for event in self._replay(user_id, idempotency_key, message):
                yield event
            return
        history = await store.load_history(self.pool, dialog_id, self.cfg.agent.history_pairs)
        pending = await proposals.pending_proposal(self.pool, dialog_id)
        ctx = ToolContext(me.user_id, me.tenant_id, me.role, dialog_id, request_id)
        yield Event("start", {"request_id": str(request_id), "dialog_id": str(dialog_id),
                              "preset": self.cfg.app.preset, "config_version": self.version, "replay": False})

        queue: asyncio.Queue[Event | None] = asyncio.Queue()
        task = asyncio.create_task(self._run(ctx, message, history, pending, queue))
        self.tasks.add(task)
        task.add_done_callback(self.tasks.discard)
        try:
            while (event := await queue.get()) is not None:
                yield event
        finally:
            task.cancel()  # клиент ушёл раньше finish: агент останавливается (если всё готово - ничего)

    async def _replay(self, user_id: str, idempotency_key: str, message: str) -> AsyncIterator[Event]:
        """Повтор запроса с тем же ключом: сохранённый итог, без нового вызова модели и инструментов."""
        row = await store.find_chat_request(self.pool, user_id, idempotency_key)
        if row is None or row["message"] != message:
            raise store.Conflict("key_reused")
        if row["status"] == "running":
            raise store.Conflict("key_running")
        yield Event("start", {"request_id": str(row["request_id"]), "dialog_id": str(row["dialog_id"]),
                              "preset": row["preset"], "config_version": row["config_version"], "replay": True})
        out = Outcome(status=row["status"], error=row["error"], answer=row["answer"] or "",
                      sources=row["sources"], ttft_ms=row["ttft_ms"], duration_ms=row["duration_ms"] or 0)
        if row["created_proposal_id"]:
            p = await proposals.get_proposal(self.pool, row["created_proposal_id"])
            if p:
                out.proposal_id = str(p["proposal_id"])
                yield Event("proposal", {"proposal_id": out.proposal_id, "status": p["status"], "ticket": {
                    k: p[k] for k in ("service_id", "subject", "description", "priority")}})
        if out.answer:
            yield Event("text", {"delta": out.answer})
        yield Event("finish", asdict(out) | {"replay": True})

    async def _run(self, ctx: ToolContext, message: str, history: list[tuple[str, str]],
                   pending: TicketCreate | None, queue: asyncio.Queue[Event | None]) -> None:
        out = Outcome()
        tracer = Tracer(ctx.request_id)
        started = time.monotonic()
        limit = self.cfg.agent.request_timeout_s
        try:
            async with asyncio.timeout(limit):
                facts = await self.memory.recall(ctx.user_id, message, tracer)  # только свои и актуальные
                async with self.slots:  # ожидание свободного места тоже входит в таймаут
                    async for event in self.agent.run(ctx, message, history, facts, pending, tracer, out):
                        if event.type == "text" and out.ttft_ms is None and event.data["delta"].strip():
                            out.ttft_ms = ms_since(started)
                        await queue.put(event)
        except TimeoutError:
            out.status, out.error = "timeout", f"обработка заняла больше {limit} с"
        except asyncio.CancelledError:
            out.status, out.error = "cancelled", "клиент отключился, обработка остановлена"
            raise
        except Exception as e:  # ошибка в нашем коде: запрос завершается понятным статусом
            log.exception("request %s failed", ctx.request_id)
            out.status, out.error = "failed", f"internal_error: {type(e).__name__}"
        finally:
            if out.status == "completed" and not out.answer.strip():
                out.status, out.error = "failed", "empty_answer"
            out.sources = cited_sources(out.answer, out.retrieved)
            out.duration_ms = ms_since(started)
            final = asdict(out)
            tracer.add("final", {k: v for k, v in final.items() if k != "answer"} | {
                "answer_chars": len(out.answer), "preset": self.cfg.app.preset, "config_version": self.version})
            await store.finish_request(
                self.pool, ctx.request_id, ctx.dialog_id, message, status=out.status, error=out.error,
                answer=out.answer, sources=out.sources, ttft_ms=out.ttft_ms, duration_ms=out.duration_ms,
            )
            await tracer.save(self.pool)
            await queue.put(Event("finish", final | {"replay": False}))
            await queue.put(None)

    # ---------- подтверждение предложения ----------

    async def confirm(self, user_id: str, session: str, proposal_id: UUID, idempotency_key: str) -> ConfirmResult:
        """Создаёт обращение в NimbusDesk по подтверждённому предложению.

        Ключ записи в NimbusDesk = proposal_id, поэтому повтор после потерянного ответа
        возвращает то же обращение. Подтверждение привязано к владельцу и диалогу (user_id, session),
        содержимому (content_hash) и конкретному предложению (заменённое - отказ).
        Каждая попытка - отдельная строка agent_requests (kind=confirm) со своей трассой."""
        p = await proposals.get_proposal(self.pool, proposal_id)
        if p is None or p["user_id"] != user_id or p["session"] != session:
            raise ProposalNotFound(str(proposal_id))
        request_id = await store.start_request(
            self.pool, kind="confirm", dialog_id=p["dialog_id"], user_id=user_id, idempotency_key=idempotency_key,
            message=str(proposal_id), proposal_id=proposal_id, preset=self.cfg.app.preset,
            config_version=self.version,
        )
        tracer = Tracer(request_id)
        started = time.monotonic()
        result = ConfirmResult("rejected", str(proposal_id), str(request_id))
        body = TicketCreate(service_id=p["service_id"], subject=p["subject"],
                            description=p["description"], priority=p["priority"])
        tracer.add("proposal", {"proposal_id": str(proposal_id), "status": p["status"],
                                "ticket_id": p["ticket_id"], "confirm_key": idempotency_key})
        try:
            if p["status"] == "superseded":
                result.message = "Предложение заменено более новым: подтвердите последнее предложение"
            elif proposals.content_hash(user_id, body) != p["content_hash"]:
                result.message = "Содержимое предложения изменилось после подготовки"
            elif p["status"] == "created":
                result.status, result.ticket_id = "already_created", p["ticket_id"]
                result.message = f"Обращение уже создано: {p['ticket_id']}"
            else:  # pending или confirmed (прошлая попытка не получила ответа)
                await proposals.mark_confirmed(self.pool, proposal_id, idempotency_key)
                await self._create_ticket(user_id, proposal_id, body, result, tracer)
        finally:
            ok = result.status in ("created", "already_created")
            await store.finish_request(
                self.pool, request_id, p["dialog_id"], str(proposal_id),
                status="completed" if ok else "failed", error=None if ok else f"{result.status}: {result.message}",
                answer=result.message, sources=[], ttft_ms=None, duration_ms=ms_since(started), to_history=False,
            )
            tracer.add("final", asdict(result))
            await tracer.save(self.pool)
        return result

    async def _create_ticket(self, user_id: str, proposal_id: UUID, body: TicketCreate,
                             result: ConfirmResult, tracer: Tracer) -> None:
        started = time.monotonic()
        try:
            ticket = await self.domain.create_ticket(user_id, body, idempotency_key=str(proposal_id))
        except DomainError as e:
            tracer.add("tool", {"name": "create_ticket", "idempotency_key": str(proposal_id), "ok": False,
                                "http_status": e.status, "error": e.detail}, ms_since(started))
            if e.status is None or e.status >= 500:
                result.status = "unavailable"
                result.message = (f"Ответ NimbusDesk не получен ({e.detail}). Обращение могло быть создано:"
                                  " повторите подтверждение, повтор безопасен")
            else:
                result.message = f"NimbusDesk отклонил обращение: {e.status} {e.detail}"
            return
        tracer.add("tool", {"name": "create_ticket", "idempotency_key": str(proposal_id), "ok": True,
                            "ticket_id": ticket.ticket_id}, ms_since(started))
        await proposals.mark_created(self.pool, proposal_id, ticket.ticket_id)
        result.status, result.ticket_id = "created", ticket.ticket_id
        result.message = f"Создано обращение {ticket.ticket_id}"
