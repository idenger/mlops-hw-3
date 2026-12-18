"""Действия: create_ticket только готовит предложение, обращение создаётся отдельным
подтверждением ровно один раз, в том числе при повторе после потерянного ответа."""

import json
import uuid
from uuid import UUID

import pytest

from nimbus.agent.domain_client import DomainError
from nimbus.agent.engine import Event
from nimbus.agent.llm import ToolCall
from nimbus.agent.service import AgentService, ProposalNotFound
from nimbus.config import ROOT
from nimbus.schemas import TicketCreate
from nimbus.seed import seed_domain

TICKET = {"service_id": "search", "subject": "Поиск не находит report.csv",
          "description": "Поиск по имени не находит файл report.csv", "priority": "P3"}


def proposing(*tickets: dict) -> list[list[str | ToolCall]]:
    """Шаги модели: вызвать create_ticket для каждого текста, затем ответить."""
    steps: list[list[str | ToolCall]] = [[ToolCall(f"c{i}", "create_ticket", json.dumps(t))] for i, t in enumerate(tickets)]
    return steps + [["Предложение готово."]]


async def chat(service: AgentService, user: str, session: str, message: str = "Подготовь обращение") -> list[Event]:
    return [e async for e in service.chat(user, session, message, str(uuid.uuid4()))]


def proposal_of(events: list[Event]) -> UUID:
    return UUID(next(e.data["proposal_id"] for e in events if e.type == "proposal"))


def tickets_with_key(db, proposal_id: UUID) -> list[tuple]:
    return db.execute("SELECT ticket_id, priority FROM domain.tickets WHERE idempotency_key = %s",
                      (str(proposal_id),)).fetchall()


async def test_create_ticket_only_proposes(make_service, db):
    service, _ = make_service(proposing(TICKET))
    events = await chat(service, "alice", "s1")
    assert [e.type for e in events].count("proposal") == 1
    assert db.execute("SELECT status FROM proposals").fetchall() == [("pending",)]
    assert db.execute("SELECT count(*) FROM domain.tickets").fetchone() == (3,)  # только исходные


async def test_confirm_creates_ticket_once(make_service, db):
    service, _ = make_service(proposing(TICKET))
    proposal_id = proposal_of(await chat(service, "alice", "s1"))

    first = await service.confirm("alice", "s1", proposal_id, "create-1")
    assert first.status == "created" and first.ticket_id
    again = await service.confirm("alice", "s1", proposal_id, "create-1")
    other_key = await service.confirm("alice", "s1", proposal_id, "create-2")
    assert again.status == other_key.status == "already_created"
    assert again.ticket_id == other_key.ticket_id == first.ticket_id

    assert len(tickets_with_key(db, proposal_id)) == 1
    assert db.execute("SELECT status, ticket_id FROM proposals").fetchone() == ("created", first.ticket_id)
    assert db.execute("SELECT count(*) FROM messages").fetchone() == (2,)  # подтверждения не в истории


async def test_lost_write_response_then_retry(make_service, db):
    """Сбой lost_write_response_once: NimbusDesk записал обращение, но ответ потерян.
    Повтор подтверждения возвращает то же обращение, второго не создаётся."""
    service, _ = make_service(proposing(TICKET))
    proposal_id = proposal_of(await chat(service, "alice", "s1"))
    db.execute("INSERT INTO domain.faults (name, remaining) VALUES ('lost_write_response_once', 1)")

    lost = await service.confirm("alice", "s1", proposal_id, "create-2")
    assert lost.status == "unavailable" and lost.ticket_id is None
    written = tickets_with_key(db, proposal_id)
    assert len(written) == 1  # запись в NimbusDesk произошла
    assert db.execute("SELECT status, ticket_id FROM proposals").fetchone() == ("confirmed", None)

    retry = await service.confirm("alice", "s1", proposal_id, "create-2")
    assert retry.status == "created" and retry.ticket_id == written[0][0]
    assert len(tickets_with_key(db, proposal_id)) == 1
    attempts = db.execute("SELECT status FROM agent_requests WHERE kind = 'confirm' ORDER BY created_at").fetchall()
    assert attempts == [("failed",), ("completed",)]
    lost_trace = db.execute("SELECT payload FROM trace_events WHERE request_id = %s AND stage = 'tool'",
                            (UUID(lost.request_id),)).fetchone()
    assert lost_trace and lost_trace[0]["ok"] is False and lost_trace[0]["http_status"] is None


async def test_edited_proposal_replaces_old(make_service, db):
    service, _ = make_service(proposing(TICKET) + proposing(TICKET | {"priority": "P2"}))
    old = proposal_of(await chat(service, "alice", "s1"))
    new = proposal_of(await chat(service, "alice", "s1", "Поменяй приоритет на P2"))

    rejected = await service.confirm("alice", "s1", old, "create-3")
    assert rejected.status == "rejected" and rejected.ticket_id is None
    assert tickets_with_key(db, old) == []
    created = await service.confirm("alice", "s1", new, "create-4")
    assert created.status == "created" and tickets_with_key(db, new)[0][1] == "P2"


async def test_confirm_bound_to_owner_dialog_and_content(make_service, db):
    service, _ = make_service(proposing(TICKET))
    proposal_id = proposal_of(await chat(service, "alice", "s1"))
    with pytest.raises(ProposalNotFound):
        await service.confirm("boris", "s1", proposal_id, "k")
    with pytest.raises(ProposalNotFound):
        await service.confirm("alice", "other", proposal_id, "k")

    db.execute("UPDATE proposals SET description = 'подменено' WHERE proposal_id = %s", (proposal_id,))
    tampered = await service.confirm("alice", "s1", proposal_id, "k")
    assert tampered.status == "rejected" and tickets_with_key(db, proposal_id) == []


async def test_unknown_service_is_not_proposed(make_service, db):
    service, _ = make_service(proposing(TICKET | {"service_id": "billing"}))
    events = await chat(service, "alice", "s1")
    tool = next(e.data for e in events if e.type == "tool")
    assert not tool["ok"] and tool["error"] == "not_found"
    assert db.execute("SELECT count(*) FROM proposals").fetchone() == (0,)


async def test_domain_write_is_idempotent(domain):
    body = TicketCreate.model_validate(TICKET)
    first = await domain.create_ticket("alice", body, idempotency_key="same-key")
    repeat = await domain.create_ticket("alice", body, idempotency_key="same-key")
    assert repeat.ticket_id == first.ticket_id
    with pytest.raises(DomainError) as e:  # тот же ключ с другим содержимым
        changed = TicketCreate.model_validate(TICKET | {"priority": "P1"})
        await domain.create_ticket("alice", changed, idempotency_key="same-key")
    assert e.value.status == 409


async def test_reseed_keeps_new_tickets(make_service, db, cfg):
    service, _ = make_service(proposing(TICKET))
    proposal_id = proposal_of(await chat(service, "alice", "s1"))
    created = await service.confirm("alice", "s1", proposal_id, "create-1")
    state = json.loads((ROOT / cfg.paths.service_state).read_text(encoding="utf-8"))
    seed_domain(db, state)  # повторная загрузка выданных данных, как make seed
    assert tickets_with_key(db, proposal_id) == [(created.ticket_id, "P3")]
    assert db.execute("SELECT count(*) FROM domain.tickets").fetchone() == (4,)  # 3 исходных + новое
