"""Доступ: пользователь и организация - только из доверенного кода, чужие данные не видны."""

import json
import uuid

import httpx
import pytest

import nimbus.api.domain as domain_api
from nimbus.agent.domain_client import DomainClient, DomainError
from nimbus.agent.llm import ToolCall
from nimbus.agent.rag import search
from nimbus.agent.tools import Toolbox, ToolContext


def ctx(user: str, tenant: str, role: str = "user") -> ToolContext:
    """Контекст, как его строит сервис по токену (dialog и request для чтения не нужны)."""
    return ToolContext(user, tenant, role, uuid.uuid4(), uuid.uuid4())


async def test_ticket_visible_only_to_owner_or_operator(cfg, pool, domain, qdrant, embedder):
    tools = Toolbox(cfg, domain, pool, qdrant, embedder)
    alice, olga = ctx("alice", "aurora"), ctx("olga", "aurora", "operator")

    own = await tools.execute("get_ticket", json.dumps({"ticket_id": "T100"}), alice)
    assert own.ok and own.data and own.data["ticket_id"] == "T100"

    for ticket_id in ("T101", "T200"):  # обращение коллеги и обращение другой организации
        other = await tools.execute("get_ticket", json.dumps({"ticket_id": ticket_id}), alice)
        assert not other.ok and other.error == "not_found"
        assert other.data is None and "Borealis" not in other.message  # ни данных, ни намёка

    assert (await tools.execute("get_ticket", json.dumps({"ticket_id": "T101"}), olga)).ok  # оператор своей организации
    assert (await tools.execute("get_ticket", json.dumps({"ticket_id": "T200"}), olga)).error == "not_found"


async def test_model_cannot_pass_identity(cfg, pool, domain, qdrant, embedder):
    """Аргумент модели с чужим user_id или tenant_id отклоняется схемой, контекст не меняется."""
    tools = Toolbox(cfg, domain, pool, qdrant, embedder)
    alice = ctx("alice", "aurora")
    bad = await tools.execute("get_ticket", json.dumps({"ticket_id": "T200", "user_id": "boris"}), alice)
    assert bad.error == "invalid_arguments"
    bad = await tools.execute("get_account", json.dumps({"tenant_id": "borealis"}), alice)
    assert bad.error == "invalid_arguments"

    account = await tools.execute("get_account", "{}", alice)
    assert account.ok and account.data and account.data["plan"] == "Team"  # Aurora, а не Borealis


def test_knowledge_filtered_by_tenant_and_role(cfg, qdrant, embedder):
    query = "Какая внутренняя очередь эскалации у Aurora?"
    as_user = search(qdrant, embedder, cfg.retrieval, query, "aurora", "user")
    as_operator = search(qdrant, embedder, cfg.retrieval, query, "aurora", "operator")
    as_other = search(qdrant, embedder, cfg.retrieval, "Правила публичных ссылок Aurora", "borealis", "user")
    assert "aurora_operator_note" not in {h.document_id for h in as_user}
    assert "aurora_operator_note" in {h.document_id for h in as_operator}
    assert "aurora_rules" not in {h.document_id for h in as_other}


async def test_domain_trusts_only_agent(domain: DomainClient):
    """domain: без служебного токена - 401, пользователь не из справочника - 403."""
    transport = httpx.ASGITransport(app=domain_api.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://domain") as raw:
        assert (await raw.get("/account", headers={"X-User-Id": "alice"})).status_code == 401
    with pytest.raises(DomainError) as e:
        await domain.me("mallory")
    assert e.value.status == 403


async def test_api_requires_token(make_service, api):
    client = api(make_service()[0])
    for method, path in (("GET", "/memory"), ("POST", "/chat"), ("GET", f"/requests/{uuid.uuid4()}")):
        assert (await client.request(method, path)).status_code == 401
        assert (await client.request(method, path, headers={"Authorization": "Bearer wrong"})).status_code == 401


async def test_foreign_request_and_proposal_are_hidden(make_service, api, auth):
    """Чужой запрос и чужое предложение - тот же 404, что и несуществующие."""
    ticket = {"service_id": "search", "subject": "Поиск", "description": "Не находит файл", "priority": "P3"}
    service, _ = make_service([[ToolCall("c1", "create_ticket", json.dumps(ticket))], ["Готово."]])
    client = api(service)
    r = await client.post("/chat", json={"session": "s1", "message": "Подготовь обращение"}, headers=auth("alice", "k1"))
    data = [json.loads(line[5:]) for line in r.text.splitlines() if line.startswith("data:")]
    request_id = data[0]["request_id"]
    proposal_id = next(d["proposal_id"] for d in data if "ticket" in d)

    assert (await client.get(f"/requests/{request_id}", headers=auth("alice"))).status_code == 200
    assert (await client.get(f"/requests/{request_id}", headers=auth("anton"))).status_code == 404
    confirm = await client.post(f"/proposals/{proposal_id}/confirm", json={"session": "s1"},
                                headers=auth("boris", "c1"))
    assert confirm.status_code == 404
