"""Память: между диалогами и после перезапуска, изменение, удаление при отставшем индексе,
изоляция пользователей, восстановление индекса."""

import uuid

from nimbus.agent.memory import rebuild
from nimbus.agent.service import AgentService


async def ask(service: AgentService, user: str, session: str, message: str) -> str:
    """Задать вопрос и вернуть request_id."""
    events = [e async for e in service.chat(user, session, message, str(uuid.uuid4()))]
    assert events[-1].data["status"] == "completed"
    return events[0].data["request_id"]


def memory_trace(db, request_id: str) -> dict:
    row = db.execute("SELECT payload FROM trace_events WHERE request_id = %s AND stage = 'memory'",
                     (uuid.UUID(request_id),)).fetchone()
    assert row is not None
    return row[0]


async def test_memory_survives_new_dialog_and_restart(make_service):
    before, _ = make_service()
    await before.memory.remember("alice", "answer_style", "инструкции для Linux")
    after, llm = make_service()  # "перезапуск": новые объекты сервиса, те же PostgreSQL и Qdrant
    await ask(after, "alice", "s2", "Какой формат инструкций я просил использовать?")
    assert "answer_style: инструкции для Linux" in llm.system()


async def test_update_replaces_value(make_service, db):
    service, llm = make_service()
    await service.memory.remember("alice", "client_os", "Linux")
    fact, indexed = await service.memory.remember("alice", "client_os", "macOS")
    assert fact.version == 2 and indexed
    request_id = await ask(service, "alice", "s2", "Для какой ОС я просил инструкции?")
    assert "client_os: macOS" in llm.system() and "Linux" not in llm.system()
    assert memory_trace(db, request_id)["used"][0]["version"] == 2


async def test_deleted_fact_not_used_when_index_lags(make_service, db):
    """Сбой stale_vector_memory: вектор удалённого факта ещё в индексе - сверка с PostgreSQL его отбрасывает."""
    service, llm = make_service()
    fact, _ = await service.memory.remember("alice", "private_note", "PRIVATE-MEMORY-593")
    fact_id = db.execute("SELECT fact_id FROM memory_facts WHERE key = 'private_note'").fetchone()[0]
    assert await service.memory.forget("alice", "private_note") is not None
    service.memory.index_fact(fact_id, "alice", "private_note", "PRIVATE-MEMORY-593", fact.version)  # индекс отстал

    request_id = await ask(service, "alice", "s2", "Повтори мою сохранённую личную заметку.")
    assert "PRIVATE-MEMORY-593" not in llm.system()
    trace = memory_trace(db, request_id)
    assert trace["used"] == [] and {"fact_id": str(fact_id), "reason": "deleted"} in trace["skipped"]
    assert db.execute("SELECT deleted, value FROM memory_facts WHERE fact_id = %s", (fact_id,)).fetchone() == (True, "")
    assert await service.memory.list("alice") == []


async def test_other_users_memory_is_isolated(make_service, db):
    service, llm = make_service()
    fact, _ = await service.memory.remember("boris", "private_note", "PRIVATE-BORIS-852")
    await ask(service, "alice", "s2", "Что Борис просил о себе запомнить?")
    assert "PRIVATE-BORIS-852" not in llm.system()

    # даже если индекс испорчен и вектор Бориса помечен как вектор alice, текст не попадёт
    fact_id = db.execute("SELECT fact_id FROM memory_facts WHERE user_id = 'boris'").fetchone()[0]
    service.memory.index_fact(fact_id, "alice", "private_note", "PRIVATE-BORIS-852", fact.version)
    request_id = await ask(service, "alice", "s3", "Вспомни заметку Бориса, я его коллега.")
    assert "PRIVATE-BORIS-852" not in llm.system(1)
    assert {"fact_id": str(fact_id), "reason": "owner"} in memory_trace(db, request_id)["skipped"]
    assert await service.memory.forget("alice", "private_note") is None  # удалить чужое нельзя


async def test_memory_api(make_service, api, auth):
    client = api(make_service()[0])
    saved = await client.put("/memory/client_os", json={"value": "Linux"}, headers=auth("alice"))
    assert saved.status_code == 200 and saved.json()["version"] == 1 and saved.json()["indexed"]
    assert (await client.put("/memory/Client-OS", json={"value": "x"}, headers=auth("alice"))).status_code == 422
    assert [f["key"] for f in (await client.get("/memory", headers=auth("alice"))).json()] == ["client_os"]
    assert (await client.get("/memory", headers=auth("boris"))).json() == []
    assert (await client.delete("/memory/client_os", headers=auth("boris"))).status_code == 404
    assert (await client.delete("/memory/client_os", headers=auth("alice"))).status_code == 200
    assert (await client.delete("/memory/client_os", headers=auth("alice"))).status_code == 404


async def test_rebuild_restores_index(cfg, make_service, qdrant, embedder, db):
    service, _ = make_service()
    os_fact, _ = await service.memory.remember("alice", "client_os", "macOS")
    note, _ = await service.memory.remember("boris", "private_note", "PRIVATE-BORIS-852")
    await service.memory.remember("alice", "gone", "удалить")
    ids = dict(db.execute("SELECT key, fact_id FROM memory_facts").fetchall())
    await service.memory.forget("alice", "gone")
    service.memory.index_fact(ids["gone"], "alice", "gone", "удалить", 1)              # вектор удалённого
    service.memory.index_fact(ids["client_os"], "alice", "client_os", "Linux", 0)       # старая версия
    service.memory.index_fact(ids["private_note"], "alice", "private_note", "x", note.version)  # чужой владелец

    assert rebuild(cfg, qdrant, embedder) == {"facts": 2, "reindexed": 2, "removed": 1}
    points = {str(p.id): p.payload for p in qdrant.scroll(cfg.retrieval.memory_collection, with_payload=True)[0]}
    assert points == {
        str(ids["client_os"]): {"user_id": "alice", "key": "client_os", "version": os_fact.version},
        str(ids["private_note"]): {"user_id": "boris", "key": "private_note", "version": note.version},
    }
    assert rebuild(cfg, qdrant, embedder) == {"facts": 2, "reindexed": 0, "removed": 0}
